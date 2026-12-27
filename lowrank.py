"""Everything about the low-rank (SVD) factorization lives here. Same method as FedHM.

A 3x3 conv weight W of shape (out, in, 3, 3) is reshaped into a matrix M and factored as

    M  ~=  V @ U        V: (rows, r)    U: (r, cols)    r = rank

How W is reshaped into M is picked with --factor_shape:

  kernel_split (FedHM default): M is (out*3, in*3); rows = (out channel, kernel row), cols = (in channel, kernel col)
                -> U is a 1x3 conv (in -> r), V is a 3x1 conv (r -> out)
  kernel_full : M is (out, in*9); rows = out channel, cols = (in channel, 3x3 kernel)
                -> U is a 3x3 conv (in -> r), V is a 1x1 conv (r -> out)

Rank:  r = round(ratio * out channels)   (FedHM names: resnet18_5 = ratio 0.2, resnet18_1.25 = ratio 0.8)
       capped at the most components M can have: min(rows, cols). So with kernel_full, ratio 1.0 keeps everything
       (M is out x in*9, at most `out` components); with kernel_split, M is out*3 x in*3, so ratio 1.0 still drops
       components and only ratio 3.0 (1.5 in the first conv of a stage, where in = out/2) keeps everything.

Init ("spectral init", FedHM): draw a normal full 3x3 weight (kaiming), take its SVD  M = P S Q^T,
keep the top r singular values:  V = P sqrt(S),  U = sqrt(S) Q^T.

Binarization of the two factors is picked with --lowrank_bin:
  separate: sign(V) and sign(U) separately, run as two binary convs (what we ran most in FedHM)
  product : sign(V @ U), run as one binary 3x3 conv

Discarded components (--keep_residual): normally the components the SVD drops are gone for good, so a refresh
(SVD of V @ U) can only re-pick the same r. With --keep_residual each layer also stores what was dropped,
R = W - V @ U (a frozen buffer, not trained, not used in the forward pass). A refresh then takes the SVD of
V @ U + R, so a dropped component that is now stronger than a kept one swaps back in; whatever is dropped goes
back into R. V @ U + R is always the same total weight, the refresh only moves components between the two.

Between the two convs (see LowRankConv.between), nothing by default. Two options:
  --lowrank_mid binary : BatchNorm + sign on the r middle channels (binary weights+activations, separate mode only).
                         Without it the V conv gets integers of ~10 bits from the U conv, so it is not a true
                         binary (XNOR) operation and costs ~10x more compute. With it both convs are binary.
                         The layer is then no longer exactly one 3x3 conv split in two.
  --rank_scale         : one learned number per rank component, weight = sign(V) diag(scale) sign(U), so the
                         components can differ in strength. With --rank_l1 the unimportant ones are pushed to 0.

Binary-aware init (--fit_binary_init, fit_binary_factors below): the SVD gives the best real U, V, but a binary
layer uses sign(U), sign(V). So before training, adjust U, V until sign(V) @ sign(U) is as close as it can get to
the weight they came from.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from binary import binarize, binarize_weight


def to_matrix(w, factor_shape):
    """(out, in, 3, 3) conv weight -> matrix M."""
    out_ch, in_ch = w.shape[:2]
    if factor_shape == "kernel_split":
        return w.permute(0, 2, 1, 3).reshape(out_ch * 3, in_ch * 3)  # rows (out, kh), cols (in, kw)
    return w.reshape(out_ch, in_ch * 9)


def to_kernel(m, out_ch, in_ch, factor_shape):
    """Matrix M -> (out, in, 3, 3) conv weight (inverse of to_matrix)."""
    if factor_shape == "kernel_split":
        return m.reshape(out_ch, 3, in_ch, 3).permute(0, 2, 1, 3)
    return m.reshape(out_ch, in_ch, 3, 3)


def svd_init(w, rank, factor_shape):
    """Spectral init: best rank-r factors of the full weight w, split evenly as V = P sqrt(S), U = sqrt(S) Q^T."""
    P, S, Qt = torch.linalg.svd(to_matrix(w, factor_shape), full_matrices=False)
    sqrt_s = S[:rank].sqrt()
    V = P[:, :rank] * sqrt_s           # (rows, r)
    U = sqrt_s[:, None] * Qt[:rank]    # (r, cols)
    return U, V


class LowRankConv(nn.Module):
    """Drop-in replacement for a 3x3 conv (padding 1), stored as two factors U and V."""

    def __init__(self, in_ch, out_ch, stride, ratio, factor_shape="kernel_split",
                 binary="none", style="plus_minus_one", lowrank_bin="separate", weight_scale="none",
                 keep_residual=False, mid="none", rank_scale=False):
        super().__init__()
        self.weight_scale = weight_scale  # 'channel': one mean|w| scale per rank component (see binary.py)
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride
        max_rank = min(out_ch * 3, in_ch * 3) if factor_shape == "kernel_split" else min(out_ch, in_ch * 9)
        self.rank = min(max(1, round(ratio * out_ch)), max_rank)
        self.factor_shape, self.binary, self.style, self.lowrank_bin = factor_shape, binary, style, lowrank_bin

        full = torch.empty(out_ch, in_ch, 3, 3)
        nn.init.kaiming_normal_(full, mode="fan_out", nonlinearity="relu")  # same init as the full-rank convs
        U, V = svd_init(full, self.rank, factor_shape)
        self.U = nn.Parameter(U)
        self.V = nn.Parameter(V)
        # between the two convs (see top of file); None = nothing
        binary_separate = binary == "wa" and lowrank_bin == "separate"
        self.mid_bn = nn.BatchNorm2d(self.rank) if (mid == "binary" and binary_separate) else None
        self.scale = nn.Parameter(torch.ones(self.rank)) if rank_scale else None
        # --keep_residual: the dropped components R = W - V @ U (see top of file); None = not kept
        self.register_buffer("residual", full - self.product() if keep_residual else None)

    def product(self):
        """V @ U as a (out, in, 3, 3) conv weight."""
        return to_kernel(self.V @ self.U, self.out_ch, self.in_ch, self.factor_shape)

    @torch.no_grad()
    def set_full(self, full):
        """Split a full (out, in, 3, 3) weight: top r components into U, V; the rest into the residual if kept."""
        U, V = svd_init(full, self.rank, self.factor_shape)
        self.U.copy_(U)
        self.V.copy_(V)
        if self.residual is not None:
            self.residual.copy_(full - self.product())

    def forward(self, x):
        U, V = self.U, self.V
        if self.binary != "none":
            if self.binary == "wa":
                x = binarize(x, self.style)
            if self.lowrank_bin == "product":
                w = to_kernel(V @ U, self.out_ch, self.in_ch, self.factor_shape)
                w = binarize_weight(w, self.style, self.weight_scale, keep_dim=0)  # per output channel
                return F.conv2d(x, w, stride=self.stride, padding=1)
            U = binarize_weight(U, self.style, self.weight_scale, keep_dim=0)  # U: (r, cols), one scale per row
            V = binarize_weight(V, self.style, self.weight_scale, keep_dim=1)  # V: (rows, r), one scale per column
        return self.factored_conv(x, U, V)

    def factored_conv(self, x, U, V):
        """Run the conv as two smaller convs: first U, then V (between them: see between(), nothing by default)."""
        r, s = self.rank, self.stride
        if self.factor_shape == "kernel_split":
            u = U.reshape(r, self.in_ch, 1, 3)                                   # 1x3 conv, in -> r
            v = V.reshape(self.out_ch, 3, r).permute(0, 2, 1).reshape(self.out_ch, r, 3, 1)  # 3x1 conv, r -> out
            x = self.between(F.conv2d(x, u, stride=(1, s), padding=(0, 1)))
            return F.conv2d(x, v, stride=(s, 1), padding=(1, 0))
        u = U.reshape(r, self.in_ch, 3, 3)                                       # 3x3 conv, in -> r
        v = V.reshape(self.out_ch, r, 1, 1)                                      # 1x1 conv, r -> out
        x = self.between(F.conv2d(x, u, stride=s, padding=1))
        return F.conv2d(x, v)

    def between(self, x):
        """What is done to the r middle channels between the U conv and the V conv (nothing by default)."""
        if self.mid_bn is not None:
            x = self.mid_bn(x)
            if self.style == "zero_one":
                x = F.relu(x)  # so that sign gives {0, 1}, like the other activations of this style
            x = binarize(x, self.style)
        if self.scale is not None:
            x = x * self.scale.view(1, -1, 1, 1)  # after the BatchNorm, which would cancel it otherwise
        return x

    def binary_weights(self):
        """Latent weights that go through sign() directly (for clip_latent_weights in binary.py)."""
        if self.binary != "none" and self.lowrank_bin == "separate":
            return [self.U, self.V]
        return []  # full precision, or product mode where sign() is applied to V @ U, not to U and V


@torch.no_grad()
def svd_refresh(model):
    """Re-split every LowRankConv: SVD of the current V @ U (+ the residual, if kept), keep the top r, and put back
    V = P sqrt(S), U = sqrt(S) Q^T.

    Without a residual, V @ U already has rank <= r, so in full precision the weight does not change; only the split
    between U and V does (orthogonal, balanced, sorted by importance; see factor_stats). In binary 'separate' mode
    sign(U), sign(V) do change. With a residual (--keep_residual), dropped components can swap back in, so the weight
    itself changes.
    Returns the refreshed parameters (so the caller can reset their optimizer state) and what the refresh changed,
    averaged over the layers:
      binary_change: how much sign(V) @ sign(U) changed, ||new - old|| / ||old|| (what a binary 'separate' layer
                     sees). Not the fraction of flipped signs of U, V: the SVD may return a component with both its
                     u and v negated (about half of them), which flips their signs but not sign(v) sign(u).
      kept   : how much of the old input directions (row space of U) the new U still spans, 1 = same r directions;
               below 1 only with --keep_residual, when dropped components swapped back in
    """
    refreshed, binary_change, kept = [], [], []
    for m in model.modules():
        if isinstance(m, LowRankConv):
            old_binary = m.V.sign() @ m.U.sign()
            old_dirs = torch.linalg.qr(m.U.T.float()).Q  # (cols, r), orthonormal basis of U's rows
            full = m.product() if m.residual is None else m.product() + m.residual
            m.set_full(full)
            new_dirs = torch.linalg.qr(m.U.T.float()).Q
            new_binary = m.V.sign() @ m.U.sign()
            binary_change.append(((new_binary - old_binary).norm() / old_binary.norm().clamp_min(1e-12)).item())
            kept.append((old_dirs.T @ new_dirs).norm().item() ** 2 / m.rank)
            refreshed += [m.U, m.V]
    return refreshed, {"binary_change": mean(binary_change), "kept": mean(kept)}


@torch.no_grad()
def balance_refresh(model):
    """Balance-only refresh (--refresh balance_and_adam / balance_only): rescale each rank component k by a positive
    number, v_k <- d_k v_k, u_k <- u_k / d_k with d_k = sqrt(|u_k| / |v_k|), so that |v_k| = |u_k|.

    Unlike svd_refresh this does not rotate or mix components. Since d_k > 0 it keeps V @ U, sign(V @ U) and
    sign(V) @ sign(U) all exactly the same (lowrank refresh proof, Theorem 2), so the binary network is unchanged in
    both modes. It undoes the drift in 'balance' (per component) but not in orthogonality.
    Returns the same (params, changed) as svd_refresh.
    """
    refreshed, binary_change, kept = [], [], []
    for m in model.modules():
        if isinstance(m, LowRankConv):
            old_binary = m.V.sign() @ m.U.sign()
            nv, nu = m.V.norm(dim=0), m.U.norm(dim=1)                 # (r,) column norms of V, row norms of U
            d = (nu / nv.clamp_min(1e-12)).sqrt().clamp(1e-6, 1e6)    # positive, so no sign changes
            m.V.mul_(d[None, :])
            m.U.div_(d[:, None])
            new_binary = m.V.sign() @ m.U.sign()
            binary_change.append(((new_binary - old_binary).norm() / old_binary.norm().clamp_min(1e-12)).item())
            kept.append(1.0)
            refreshed += [m.U, m.V]
    return refreshed, {"binary_change": mean(binary_change), "kept": mean(kept)}


@torch.no_grad()
def ortho_refresh(model):
    """Orthogonalize-only refresh (--refresh ortho_and_adam): SVD of V @ U (float64, so no rounding sign flips),
    then V = P (orthonormal columns), U = S Q^T. V @ U is unchanged and the components are orthogonal, like
    svd_refresh, but they are NOT balanced: all the scale sits on U. Separates "orthogonal" from "balanced".
    Returns the same (params, changed) as svd_refresh.
    """
    refreshed, binary_change, kept = [], [], []
    for m in model.modules():
        if isinstance(m, LowRankConv):
            old_binary = m.V.sign() @ m.U.sign()
            r = m.rank
            P, S, Qt = torch.linalg.svd((m.V.double() @ m.U.double()), full_matrices=False)
            m.V.copy_(P[:, :r].to(m.V.dtype))
            m.U.copy_((S[:r, None] * Qt[:r]).to(m.U.dtype))
            new_binary = m.V.sign() @ m.U.sign()
            binary_change.append(((new_binary - old_binary).norm() / old_binary.norm().clamp_min(1e-12)).item())
            kept.append(1.0)
            refreshed += [m.U, m.V]
    return refreshed, {"binary_change": mean(binary_change), "kept": mean(kept)}


@torch.no_grad()
def rbnn_refresh(model, iters=10):
    """--refresh rbnn_and_adam (idea from RBNN, Lin et al. 2020, who rotate weights towards their signs): first the
    normal svd_refresh, then turn both factors by the same r x r rotation A:  V <- V A,  U <- A^T U.

    A rotation keeps V @ U exactly and keeps V^T V = U U^T (still balanced). Out of all rotations it picks the one
    where V and U are closest to their own signs, i.e. the largest sum|V A| + sum|A^T U| (for a fixed size, a larger
    sum of |entries| means sign(.) times one scale fits better). So separate mode gets a split chosen for the binary
    network instead of the plain SVD split.
    Found by alternating `iters` times:  B = signs at the current A,  then A = best rotation for those B
    (maximise trace(A^T M) with M = V^T sign(V A) + U sign(A^T U)^T, answer A = P Q^T from svd(M) = P S Q^T).
    Returns the same (params, changed) as svd_refresh, with binary_change measured after the rotation.
    """
    old = {m: m.V.sign() @ m.U.sign() for m in model.modules() if isinstance(m, LowRankConv)}
    params, changed = svd_refresh(model)
    binary_change = []
    for m, old_binary in old.items():
        V, U = m.V.double(), m.U.double()
        A = torch.eye(m.rank, dtype=V.dtype, device=V.device)
        for _ in range(iters):
            P, _, Qt = torch.linalg.svd(V.T @ (V @ A).sign() + U @ (A.T @ U).sign().T)
            A = P @ Qt
        m.V.copy_((V @ A).to(m.V.dtype))
        m.U.copy_((A.T @ U).to(m.U.dtype))
        new_binary = m.V.sign() @ m.U.sign()
        binary_change.append(((new_binary - old_binary).norm() / old_binary.norm().clamp_min(1e-12)).item())
    changed["binary_change"] = mean(binary_change)
    return params, changed


def orth_penalty(model):
    """--orth_penalty: mean over low-rank layers of the squared cosine between different components,
    for U's rows and V's columns (0 = orthogonal). Scale-free, so it does not push U, V to be small or balanced.
    Pushes training to keep the components orthogonal gradually, instead of a refresh rotating them at once.
    """
    terms = []
    for m in model.modules():
        if isinstance(m, LowRankConv) and m.rank > 1:
            for A in (m.U.float(), m.V.float().T):              # rows = components
                A = A / A.norm(dim=1, keepdim=True).clamp_min(1e-8)
                G = A @ A.T
                off = G - torch.diag(torch.diagonal(G))
                terms.append((off ** 2).sum() / (m.rank * (m.rank - 1)))
    return torch.stack(terms).mean() if terms else torch.zeros(())


@torch.no_grad()
def riemannian_grads(model):
    """--riemannian (Riemannian preconditioned LoRA, Zhang & Pilanci 2024): before the optimizer step, scale
    grad_V <- grad_V (U U^T)^-1 and grad_U <- (V^T V)^-1 grad_U (r x r matrices, tiny). With plain gradient steps the
    change of V @ U then no longer depends on how V @ U is split between V and U, so there is less split drift to
    undo with a refresh. (With Adam this holds only roughly, Adam rescales every entry after this.)
    """
    for m in model.modules():
        if isinstance(m, LowRankConv) and m.U.grad is not None:
            eye = torch.eye(m.rank, device=m.U.device)
            gram_u, gram_v = m.U @ m.U.T, m.V.T @ m.V                  # (r, r) each
            gram_u += 1e-4 * gram_u.diagonal().mean() * eye             # small damping so the inverse is safe
            gram_v += 1e-4 * gram_v.diagonal().mean() * eye
            m.V.grad.copy_(m.V.grad @ torch.linalg.inv(gram_u))
            m.U.grad.copy_(torch.linalg.inv(gram_v) @ m.U.grad)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def not_orthogonal(gram):
    """0 if the r vectors behind this (r, r) Gram matrix are orthogonal; their root-mean-square cosine otherwise.

    This is || I - A A^T || for A = the vectors scaled to length 1 (only the off-diagonal, the diagonal of I - A A^T
    is 0 by construction), divided by sqrt(r(r-1)) so it is an average cosine between two different vectors.
    Not || I - U U^T || on U itself: after the SVD split U U^T = S (the singular values), not I.
    """
    r = gram.shape[0]
    if r < 2:
        return 0.0
    d = gram.diagonal().clamp_min(1e-12).rsqrt()
    cos = gram * d[:, None] * d[None, :]
    return ((cos - torch.eye(r, device=cos.device)).norm() / (r * (r - 1)) ** 0.5).item()


@torch.no_grad()
def factor_stats(model):
    """How far U, V have drifted from an SVD split (all three are 0 right after svd_init, set_full or a refresh),
    averaged over the LowRankConv layers. Empty dict if the model has none.

      orth_U : the r rows of U    (input directions)  are no longer orthogonal: not_orthogonal(U U^T)
      orth_V : the r columns of V (output directions) are no longer orthogonal: not_orthogonal(V^T V)
      balance: U and V no longer carry the same share of each component: ||V^T V - U U^T|| / ||V^T V + U U^T||
               (the SVD split puts sqrt(S) on each side, so V^T V = U U^T = S)
    For scale: r random directions in d dimensions already have orth ~ 1/sqrt(d), e.g. ~0.04 for d = 768.
    """
    orth_u, orth_v, balance = [], [], []
    for m in model.modules():
        if isinstance(m, LowRankConv):
            gu, gv = (m.U @ m.U.T).float(), (m.V.T @ m.V).float()  # both (r, r)
            orth_u.append(not_orthogonal(gu))
            orth_v.append(not_orthogonal(gv))
            balance.append(((gv - gu).norm() / (gv + gu).norm().clamp_min(1e-12)).item())
    if not orth_u:
        return {}
    return {"orth_U": mean(orth_u), "orth_V": mean(orth_v), "balance": mean(balance),
            "orth_max": max(orth_u + orth_v)}


def rank_scales(model):
    """The --rank_scale parameters of all layers (empty list if the flag is off)."""
    return [m.scale for m in model.modules() if isinstance(m, LowRankConv) and m.scale is not None]


def fit_binary_factors(model, steps=200, lr=0.01):
    """Binary-aware init. For every binary 'separate' LowRankConv, start from its current real U, V and adjust
    them so that a * sign(V) @ sign(U) is as close as possible to the real V @ U they started as.

    a is the best single scale (recomputed every step, thrown away at the end: BatchNorm absorbs it).
    Each factor's step size is lr times its own average size, because only the signs matter here.
    sign() makes the error jump around from step to step, so the best U, V seen are kept (never worse than
    the start). Returns the average relative error before and after, so the caller can print the gain.
    """
    before, after = [], []
    for m in model.modules():
        if not isinstance(m, LowRankConv) or m.binary == "none" or m.lowrank_bin != "separate":
            continue
        target = (m.V @ m.U).detach()
        U, V = m.U.detach().clone().requires_grad_(), m.V.detach().clone().requires_grad_()
        optimizer = torch.optim.Adam([{"params": [U], "lr": lr * U.abs().mean().item()},
                                      {"params": [V], "lr": lr * V.abs().mean().item()}])
        best = None
        for step in range(steps + 1):
            B = binarize(V, m.style) @ binarize(U, m.style)
            a = ((B * target).sum() / (B * B).sum()).detach()
            error = ((a * B - target) ** 2).sum() / (target ** 2).sum()
            if step == 0:
                before.append(error.item())
            if best is None or error.item() < best[0]:
                best = (error.item(), U.detach().clone(), V.detach().clone())
            if step == steps:
                break
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
        after.append(best[0])
        with torch.no_grad():
            m.U.copy_(best[1])
            m.V.copy_(best[2])
    return sum(before) / len(before), sum(after) / len(after)


def lowrank_params(model):
    """All U and V parameters (used to reset their optimizer state without an SVD: --refresh adam_only)."""
    return [p for m in model.modules() if isinstance(m, LowRankConv) for p in (m.U, m.V)]


@torch.no_grad()
def recalibrate_bn(model, batches):
    """Recompute every BatchNorm's running mean/var from scratch on a few training batches (no weight updates).

    Used after an SVD refresh (--recal_bn): in binary 'separate' mode the refresh changes sign(U), sign(V), so the
    running stats collected for the old weights no longer fit, and evaluating with them is unfair to the refresh.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # None = plain average over all batches seen
    model.train()
    for x in batches:
        model(x)
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum


@torch.no_grad()
def init_from_checkpoint(model, state):
    """Start a model from a saved state_dict (from train.py --save). Works for two kinds of checkpoint:

      - full-rank checkpoint (--ratio 1.0): every LowRankConv gets the top-r SVD factors of the trained
        3x3 weight at the same place in the network
      - low-rank checkpoint (same --factor_shape): U and V are copied directly if the rank matches,
        otherwise V @ U is re-split by SVD at the new rank (e.g. 0.8x checkpoint -> 0.4x model)

    Everything else (stem, full-rank blocks, shortcuts, BatchNorm, fc) is copied as is.
    With --keep_residual the residual is what the split dropped (from the full weight, or the checkpoint's own
    residual if it kept one).
    Returns the names of parameters/buffers the checkpoint did not have (they keep their random init).
    """
    loaded = set()
    for name, m in model.named_modules():
        if not isinstance(m, LowRankConv):
            continue
        if name + ".weight" in state:                      # full-rank checkpoint
            m.set_full(state[name + ".weight"])
        elif name + ".U" in state:                         # low-rank checkpoint
            U, V = state[name + ".U"], state[name + ".V"]
            old_residual = state.get(name + ".residual")
            if U.shape == m.U.shape:                       # same rank: copy exactly
                m.U.copy_(U)
                m.V.copy_(V)
                if m.residual is not None:
                    m.residual.copy_(old_residual if old_residual is not None else torch.zeros_like(m.residual))
            else:                                          # different rank: re-split the (total) weight
                full = to_kernel(V @ U, m.out_ch, m.in_ch, m.factor_shape)
                m.set_full(full if old_residual is None else full + old_residual)
        else:
            continue
        loaded |= {name + ".U", name + ".V", name + ".residual"}

    for name, m in model.named_modules():
        if hasattr(m, "paths") and name + ".weight" in state:  # normal fc or conv -> LittleBit (littlebit.py)
            error = m.set_full(state[name + ".weight"])
            print(f"{name}: LittleBit init, relative error of the weight {error:.3f}")
            loaded |= {f"{name}.{k}" for k in m.state_dict() if k != "bias"}

    own = model.state_dict()
    rest = {k: v for k, v in state.items() if k in own and k not in loaded}
    model.load_state_dict(rest, strict=False)
    return [k for k in own if k not in loaded and k not in rest]
