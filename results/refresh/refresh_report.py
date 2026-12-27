import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)) + "/"
rows = {json.loads(l)["name"]: json.loads(l) for l in open(D + "results_every.jsonl")}
FP = 78.44
EVERY = [("_never", "never", 0), ("25ep", "25 epochs", 9775), ("5ep", "5 epochs", 1955), ("1ep", "1 epoch", 391),
         ("200s", "200 steps", 200), ("50s", "50 steps", 50)]
KINDS = [("fp_r0.2_init", "FP"), ("wa_r0.2_init_kd", "BNN separate"), ("wa_r0.2_product_init_kd", "BNN product")]
def r(kind, tag): return rows[f"{kind}_every{tag}"]
def train_acc(kind, tag):  # train accuracy of the last epoch, from the run's log
    last = [l for l in open(D + f"{kind}_every{tag}.log") if l.startswith("epoch ")][-1]
    return float(last.split("| train ")[1].split()[0])
def refreshes(x): return sum(1 for e in x["drift"] if "kept" in e)
def maxcos(x): return sum((e["orth_U"] + e["orth_V"]) / 2 for e in x["drift"]) / len(x["drift"])  # average drift
def binchange(x):
    p = [e["binary_change"] for e in x["drift"] if "binary_change" in e]
    return sum(p) / len(p) if p else None

out = []
out.append("### SVD refresh every k steps (0.2x): FP vs BNN separate vs BNN product")
out.append("Experiment (* = fp_r0.2_init / wa_r0.2_init_kd / wa_r0.2_product_init_kd) | Refresh every | Refreshes in training | FP | FP vs FP | BNN separate | BNN separate vs FP | BNN product | BNN product vs FP")
for tag, label, steps in EVERY:
    accs = [r(k, tag)["final"] for k, _ in KINDS]
    every = label if steps == 0 else f"{label} ({steps} steps)" if "epoch" in label else label
    cells = " | ".join(f"{a:.2f} | {a - FP:+.2f}".replace("+", "") if a - FP < 0 else f"{a:.2f} | {a - FP:.2f}" for a in accs)
    out.append(f"*_every{tag} | {every} | {refreshes(r(KINDS[0][0], tag))} | {cells}")
out.append("")
out.append("### SVD refresh every k steps (0.2x): how far U, V drift from an SVD split")
out.append("Experiment (* as above) | Refresh every | FP avg drift | BNN separate avg drift | BNN product avg drift | BNN separate binary weight change per refresh")
for tag, label, steps in EVERY:
    xs = [r(k, tag) for k, _ in KINDS]
    bc = binchange(xs[1])
    out.append(f"*_every{tag} | {label} | " + " | ".join(f"{maxcos(x):.3f}" for x in xs) + f" | {'-' if bc is None else f'{bc:.2f}'}")
print("\n".join(out))

# accuracy vs refresh frequency
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
xt = [l for _, l, _ in EVERY]
for ax, (kind, name) in zip(axes, KINDS):
    final = [r(kind, t)["final"] for t, _, _ in EVERY]
    best = [r(kind, t)["best"] for t, _, _ in EVERY]
    train = [train_acc(kind, t) for t, _, _ in EVERY]
    xt_, final, best, train = xt[::-1], final[::-1], best[::-1], train[::-1]  # most often on the left
    ax.plot(xt_, train, "^-", color="tab:green", label="train (final)")
    ax.plot(xt_, final, "o-", color="tab:blue", label="test (final)")
    ax.plot(xt_, best, "s--", color="tab:orange", alpha=0.6, label="test (best)")
    ax.axhline(final[-1], color="grey", lw=0.8, ls=":")
    for i, v in enumerate(final):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    for i, v in enumerate(train):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8,
                    color="tab:green")
    ax.set_ylim(min(final) - 4, max(train) + 3)
    ax.set_title(f"{name} 0.2x: train / test accuracy")
    ax.set_xlabel("refresh every (left = most often, right = never)")
    ax.set_ylabel("accuracy (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(D + "refresh_accuracy.png", dpi=130)
print("saved", D + "refresh_accuracy.png", file=sys.stderr)
