"""Learning curves: python scripts/_ai_plot.py sync async ... -> .cache/curves.png"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", ".cache")


def smooth(xs, k=10):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for r in sys.argv[1:]:
    rs = [json.loads(line) for line in open(os.path.join(CACHE, f"metrics_{r}.jsonl"))]
    tr = [x for x in rs if x["type"] == "train"]
    ev = [x for x in rs if x["type"] == "eval"]
    steps = [x["step"] for x in tr]
    axes[0].plot([e["step"] for e in ev], [e["accuracy"] for e in ev], marker="o", ms=3, label=r)
    axes[1].plot(steps, smooth([x["reward"] for x in tr]), label=r)
    axes[2].plot(steps, smooth([x["logp_diff"] or 0 for x in tr]), label=r)
    axes[3].plot(steps, smooth([x.get("response_len", 0) for x in tr]), label=r)
titles = ["eval accuracy (greedy, 256 GSM8K test)", "train reward (10-step mean)",
          "logp_diff |trainer - vLLM| (10-step mean)", "response length (tokens, 10-step mean)"]
for ax, t in zip(axes, titles):
    ax.set_title(t, fontsize=10)
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
axes[0].legend()
fig.tight_layout()
out = os.path.join(CACHE, "curves.png")
fig.savefig(out, dpi=120)
print(out)
