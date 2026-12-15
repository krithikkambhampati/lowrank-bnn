"""Graph of the U, V drift (lowrank.factor_stats) over training, one line per run, from runs/results.jsonl.

    python plot_drift.py                         # the stage 21 runs (refresh every k steps), -> runs/drift.png
    python plot_drift.py --runs fp_r0.2_init_every50s wa_r0.2_init_kd_every_never --out my.png

Rows: FP, BNN separate, BNN product; columns: orth U, orth V, balance (0 = exactly an SVD split).
A refresh resets the drift to 0, so with refresh the curve is a saw-tooth; each point is measured just before a
refresh (or every --factor_stats_every steps), i.e. the drift built up since the last one.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVERY = ["_never", "25ep", "5ep", "1ep", "200s", "50s"]
DEFAULT = [f"{base}_every{tag}" for base in ["fp_r0.2_init", "wa_r0.2_init_kd", "wa_r0.2_product_init_kd"]
           for tag in EVERY]

p = argparse.ArgumentParser()
p.add_argument("--results", default="runs/results.jsonl")
p.add_argument("--runs", nargs="*", default=DEFAULT)
p.add_argument("--out", default="runs/drift.png")
args = p.parse_args()

rows = {}
with open(args.results) as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            rows[r["name"]] = r
names = [n for n in args.runs if n in rows and rows[n].get("drift")]
missing = [n for n in args.runs if n not in names]
if missing:
    print(f"not finished (or no drift logged), left out: {missing}")

groups = [("FP", [n for n in names if n.startswith("fp")]),
          ("BNN separate", [n for n in names if n.startswith("wa") and "product" not in n]),
          ("BNN product", [n for n in names if "product" in n])]
groups = [(g, ns) for g, ns in groups if ns]
keys = [("orth_U", "U rows: RMS cosine"), ("orth_V", "V columns: RMS cosine"), ("balance", "balance ||VtV - UUt||")]
fig, axes = plt.subplots(len(groups), 3, figsize=(16, 4.5 * len(groups)), squeeze=False)
for row, (group, ns) in zip(axes, groups):
    for ax, (key, title) in zip(row, keys):
        for n in ns:
            d = rows[n]["drift"]
            ax.plot([e["step"] for e in d], [e[key] for e in d], lw=0.8,
                    label=f"{n.split('_every')[-1].lstrip('_')}  ({rows[n]['final']:.2f}%)")
        ax.set_title(f"{group}: {title}")
        ax.set_xlabel("training step (391 = 1 epoch)")
        ax.grid(alpha=0.3)
    row[0].legend(title="refresh every (final test acc)", fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print(f"saved {args.out}")
