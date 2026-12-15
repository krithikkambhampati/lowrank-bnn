"""Early exits (--exits): stop easy images before the end of the network, to save compute at inference.

Two small classifiers are added, after layer2 and after layer3 (model.py builds them, like the fc: global
average pool, then a full-precision linear layer, 8-bit with --quant8 fc). They are trained together with the
network (train.py: final loss + --exit_weight x the exits' losses).

At inference, an image goes through the network and is checked at every exit: if the exit's highest softmax
probability is at least a threshold, the image stops there with that exit's answer. The final fc always
answers. One trained model gives a whole range of trade-offs: a low threshold stops more images early
(less compute, lower accuracy), threshold 1.0 is the normal network.

Average compute per image = sum over exits of (fraction of images that stop there) x (cost of the network up to
and including that exit). Costs come from compute.py (OPs).
"""
import torch

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def costs_up_to_exits(rows, ops_factor):
    """OPs of the network up to each exit: [after layer2, after layer3, end]. rows: from compute.cost().

    An image that reaches an exit has also paid for the exits before it.
    """
    parts = [("conv1", "layer1", "layer2", "exit2"), ("layer3", "exit3"), ("layer4", "fc")]
    costs, total = [], 0.0
    for part in parts:
        total += sum(macs * ops_factor(w, a) for name, macs, w, a in rows if name.split(".")[0] in part)
        costs.append(total)
    return costs


def early_exit_table(probs, labels, costs):
    """probs: softmax outputs of every exit, [after layer2, after layer3, final], each (N, classes); labels: (N,).

    Returns one row per threshold: threshold, accuracy (%), average OPs per image, % of images stopped at each exit.
    """
    rows = []
    for t in THRESHOLDS:
        pred = probs[-1].argmax(1)                      # default: the final output
        stop = torch.full_like(labels, len(probs) - 1)  # where each image stops
        undecided = torch.ones_like(labels, dtype=torch.bool)
        for k, p in enumerate(probs[:-1]):
            confidence, guess = p.max(1)
            take = undecided & (confidence >= t)
            pred[take], stop[take] = guess[take], k
            undecided &= ~take
        stopped = [100 * (stop == k).float().mean().item() for k in range(len(probs))]
        avg_ops = sum(frac / 100 * c for frac, c in zip(stopped, costs))
        rows.append(dict(threshold=t, acc=100 * (pred == labels).float().mean().item(), ops=avg_ops,
                         stopped=stopped))
    return rows
