"""One run's plots: a time series and a distribution per quantity, in
the shared style (_ai_plot_style.py).

  python scripts/_ai_plot_run.py mac [--window 10]
  -> assets/plots/diagnostics/<run>_timeseries.png, assets/plots/diagnostics/<run>_boxes.png

Input: .cache/metrics_<run>.jsonl (MetricsLogger). Distributions: one box per window of
`window` train steps (per step, or per sample for the response lengths), to see them move.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from _ai_plot_style import COLORS, INK, apply, gradient
from matplotlib.ticker import MaxNLocator

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LINE, LIGHT = COLORS[0], COLORS[1]  # one run: black, gray for the raw values
apply()


def load(run):
    with open(f"{D}/src/.cache/metrics_{run}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    train = [r for r in rows if r["type"] == "train"]
    return rows[0], train, [r for r in rows if r["type"] == "eval"]


def smooth(xs, k=5):
    return [np.mean(xs[max(0, i - k + 1) : i + 1]) for i in range(len(xs))]


def train_key(key):
    """(steps, values) of a train metric; skipped steps have no loss-side values."""
    def f(tr, ev):
        rows = [r for r in tr if r.get(key) is not None]
        return [r["step"] for r in rows], [r[key] for r in rows]
    return f


def eval_key(key):
    return lambda tr, ev: ([e["step"] for e in ev], [e[key] for e in ev])


def lengths(tr, ev):  # per sample
    return [r["step"] for r in tr for _ in r["lengths"]], [n for r in tr for n in r["lengths"]]


# title, y label (time series and boxes), (train, eval) -> (steps, values), smoothed,
# y scale, distribution (False: time series only, e.g. evals)
Q = [
    ("Eval accuracy (greedy)", "accuracy", eval_key("accuracy"), False, "linear", False),
    ("Eval format rate", "share of answers in the format", eval_key("format_rate"), False, "linear", False),
    ("Train reward", "reward (batch mean)", train_key("reward"), True, "linear", True),
    ("Groups with equal rewards", "share of groups (no gradient)", train_key("zero_std_frac"), True, "linear", True),
    ("Response length", "tokens", lengths, False, "linear", True),
    ("Responses cut at max_tokens", "share of responses", train_key("truncated"), True, "linear", True),
    ("Policy entropy", "nats / response token", train_key("entropy"), True, "linear", True),
    ("Gradient norm", "L2 norm, before clipping", train_key("grad_norm"), True, "linear", True),
    ("Trainer - sampler mismatch", "mean |Δ log-prob| (nats / token)", train_key("logp_diff"), True, "symlog", True),
    ("Largest token mismatch", "max |Δ log-prob| (nats)", train_key("logp_diff_max"), True, "symlog", True),
    ("Effective sample size", "normalized ESS", train_key("ess"), True, "linear", True),
    ("PPO clip", "share of clipped tokens", train_key("clip_frac"), True, "linear", True),
    ("Wait for rollouts", "seconds per step", train_key("wait_s"), True, "linear", True),
    ("Train", "seconds per step", train_key("train_s"), True, "linear", True),
    ("Weight sync", "seconds per step", train_key("sync_s"), True, "linear", True),
    ("Sampler throughput", "generated tokens / s", train_key("tok_per_s"), True, "linear", True),
]


def plot_timeseries(ax, q, tr, ev):
    title, ylabel, series, smoothed, scale, _ = q
    steps, values = series(tr, ev)
    if not values:
        ax.set_title(title, loc="left")  # not logged in this run: empty panel
        return
    if series is lengths:  # per sample: median and 10-90 % band per step
        by_step = [[n for s, n in zip(steps, values) if s == x] for x in sorted(set(steps))]
        lo, mid, hi = np.percentile([np.array(b) for b in by_step], [10, 50, 90], axis=1)
        ax.fill_between(sorted(set(steps)), lo, hi, color=LIGHT, alpha=0.3, lw=0, label="10-90 %")
        ax.plot(sorted(set(steps)), mid, color=LINE, label="median")
    elif smoothed:
        ax.plot(steps, values, color=LIGHT, lw=1, label="per step")
        ax.plot(steps, smooth(values), color=LINE, label="5-step mean")
    else:
        ax.plot(steps, values, color=LINE, marker="o", ms=4, label=ylabel.split(" (")[0])
    ax.set(xlabel="train step", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if scale == "symlog":  # >= 0, from 0 to the largest mismatches
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8)


def plot_box(ax, q, tr, ev, window):
    title, ylabel, series, _, scale, _ = q
    steps, values = series(tr, ev)
    n = max(tr[-1]["step"] // window + 1, 1)
    groups = [[v for s, v in zip(steps, values) if s // window == w] for w in range(n)]
    names = [f"{w * window}-{min((w + 1) * window, tr[-1]['step'] + 1) - 1}" for w in range(n)]
    colors = gradient(n)  # ordered windows
    b = ax.boxplot([g or [np.nan] for g in groups], positions=range(n), widths=0.6, patch_artist=True,
                   showfliers=False, medianprops={"color": INK})
    for patch, c in zip(b["boxes"], colors):
        patch.set(facecolor=c, alpha=0.7, edgecolor=INK)
    ax.set_xticks(range(n), names)
    ax.set(xlabel="train steps", ylabel=ylabel)
    if scale == "symlog":
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left")


def main(run, window):
    _, tr, ev = load(run)  # run settings go in the caption, not inside the figure
    for kind in ("timeseries", "boxes"):
        qs = Q if kind == "timeseries" else [q for q in Q if q[5]]
        rows = int(np.ceil(len(qs) / 4))
        fig, axes = plt.subplots(rows, 4, figsize=(20, 4 * rows))
        for ax, q in zip(axes.flat, qs):
            plot_timeseries(ax, q, tr, ev) if kind == "timeseries" else plot_box(ax, q, tr, ev, window)
        for ax in axes.flat[len(qs) :]:
            ax.axis("off")
        fig.tight_layout()
        out = f"{D}/assets/plots/diagnostics/{run}_{kind}.png"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, facecolor="white")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")  # .cache/metrics_<run>.jsonl
    parser.add_argument("--window", type=int, default=10)  # train steps per box
    args = parser.parse_args()
    main(args.run, args.window)
