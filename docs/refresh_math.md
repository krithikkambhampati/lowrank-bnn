# SVD factorization and refresh for convolutions: why it is exact

Notation: a 3x3 conv with weight W in R^{out x in x 3 x 3}, no bias, stride s, zero padding 1:

    y[o,h,w] = sum_{i,a,b} W[o,i,a,b] * x[i, s*h+a-1, s*w+b-1]          (a, b in {0,1,2})

## 1. A convolution is a matrix multiplication on patches

At every output position (h,w), collect the input patch into a vector p_{h,w} in R^{in*9}:
p_{h,w}[(i,a,b)] = x[i, s*h+a-1, s*w+b-1]. Reshape W into a matrix M in R^{out x (in*9)}: M[o,(i,a,b)] = W[o,i,a,b].
Then

    y[:,h,w] = M p_{h,w}        for every position (h,w)

So the conv is the same matrix M applied to every patch. Any statement about the matrix M (rank, SVD, error)
holds at every position of the image.

## 2. Factoring M gives two convolutions, exactly

Write M = V U with V in R^{out x r}, U in R^{r x (in*9)}. Then y[:,h,w] = V (U p_{h,w}):

- z[k,h,w] = sum_{i,a,b} U[k,(i,a,b)] x[i, s*h+a-1, s*w+b-1]   = a 3x3 conv, in -> r channels, same stride/padding
- y[o,h,w] = sum_k V[o,k] z[k,h,w]                                = a 1x1 conv, r -> out channels

This is an identity (no approximation) for any V, U: the two convs compute exactly the conv with weight M = V U.
("kernel_full" in our code.)

Second way to reshape ("kernel_split", FedHM default, the 1x3 + 3x1 split of Jaderberg et al. 2014):
M' in R^{(out*3) x (in*3)}, M'[(o,a),(i,b)] = W[o,i,a,b], factored as M' = V U with V in R^{(out*3) x r},
U in R^{r x (in*3)}, i.e. W[o,i,a,b] = sum_k V[(o,a),k] U[k,(i,b)]. Substituting:

    y[o,h,w] = sum_a sum_k V[(o,a),k] * z[k, s*h+a-1, w],    z[k,h',w] = sum_{i,b} U[k,(i,b)] x[i, h', s*w+b-1]

- z = a 1x3 (horizontal) conv, in -> r channels, stride (1,s), padding (0,1)
- y = a 3x1 (vertical) conv on z, r -> out channels, stride (s,1), padding (1,0)

Also exact. The zero padding matches because the conv has no bias: rows of z outside the image are 0, as the rows
of x there are.

Both identities are checked numerically in our code (check.py test 1: factored conv vs the normal conv with weight
V U, both reshapes, stride 1 and 2).

## 3. The SVD: which rank-r weight is kept, and what that does to the outputs

SVD: M = P S Q^T, singular values s_1 >= s_2 >= ... Keep the top r:

    M_r = P_r S_r Q_r^T,   V = P_r S_r^{1/2},   U = S_r^{1/2} Q_r^T

- Eckart-Young: M_r is the closest rank-r matrix to M, with ||M - M_r||_F^2 = sum_{j>r} s_j^2. Reshaping only
  reorders the entries of W, so this is also the error on the conv weight: ||W - W_r||_F = ||M - M_r||_F.
- Effect on the conv output: at each position ||(M - M_r) p_{h,w}|| <= s_{r+1} ||p_{h,w}||. Summed over the
  image (stride 1, each input pixel is in at most 9 patches):

      ||y - y_r||^2 <= s_{r+1}^2 * sum_{h,w} ||p_{h,w}||^2 <= 9 s_{r+1}^2 ||x||^2

  So the dropped singular values directly bound the error of the conv output, for any input.
  The same bound holds for kernel_split with the singular values of M': each output sums 3 rows
  (a = 0,1,2) of t = M' q over horizontal patches q, Cauchy-Schwarz gives a factor 3, and each input pixel is in at
  most 3 horizontal patches, so again ||y - y_r||^2 <= 9 s'_{r+1}^2 ||x||^2.

What it does not do: the SVD treats all input directions as equally used. It minimizes the weight error, not the
output error on real data (data-aware variants exist), and the singular values of M are not those of the conv as a
linear map on the whole image (Sedghi et al. 2019). The truncation is the best one for the weights, and the bound
above gives a guarantee for the outputs. It does not give the best possible outputs for our data.

## 4. Refresh (re-split by SVD during training)

During training V, U change freely. Refresh = SVD of the current V U (+ R) and re-split as in section 3.

a) Without the dropped part: V U has rank <= r, so its SVD truncated at r loses nothing: V' U' = V U exactly.
   The conv weight, and so the output, is unchanged in full precision. Only the split changes: V U = (V A)(A^{-1} U)
   for any invertible r x r matrix A, and the SVD picks the A for which U's rows and V's columns are orthogonal and
   balanced (V'^T V' = U' U'^T = S_r). check.py test 2 verifies the output does not change.

b) With the dropped part kept (R = W_start - V U, frozen): SVD of V U + R, keep the top r, new R' = (V U + R) - V' U'.
   Invariant: V' U' + R' = V U + R, so a dropped component that became stronger than a kept one swaps back in.
   check.py test 6 verifies the invariant.

c) Binary networks: separate mode uses sign(V) sign(U). Since sign(V A) sign(A^{-1} U) != sign(V) sign(U) in
   general, a refresh changes the binary weight even when V U is unchanged. Product mode uses sign(V U), which a
   refresh without R does not change.

## 5. Orthogonality (what we measure)

Right after the SVD split, U U^T = V^T V = S_r (diagonal, not I: the singular values are on the diagonal). So we
normalize each component to length 1 and measure the off-diagonal: drift = RMS cosine between the r components
(0 = orthogonal). For scale, r random directions in d dimensions give about 1/sqrt(d).
