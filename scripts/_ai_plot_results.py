"""AI-generated. Plot all experiment figures from committed CSVs in assets/metrics/.

Design notes:
- Shared palette across all figures:
    Black (#1A1A1A) for primary / baseline / optimized / train / decoupled / TIS / vLLM;
    Muted red (#B22222) for alert / wait / naive / collapse / unoptimized / PG / SFT;
    Dark grey (#555555) and mid grey (#8C8C8C) for secondary / intermediate / weight sync /
    reference lines. Subtle dashed light-grey gridlines (#D0D4D8) on the metric axis only.
- math500.{png,pdf}: 2-panel line chart (chosen over bars to show stability and plateau).
    Left: MATH500 accuracy vs. training step (lr sweep). Right: accuracy vs. prompts seen
    (batch size + 3x budget). Both seeds shown faintly for the 2-seed baseline.
- ablations.{png,pdf}: Horizontal dot plot from step-0 base (computed from baseline step-0
    rows in math500_evals.csv; SFT row read from ablation_summary.csv).
- async.{png,pdf}: 2-panel figure: horizontal stacked bars from zero for step-time phases
    (left) and line + seed dots across staleness bounds with x-offset at shared eta (right).
- engines.{png,pdf}: 2-panel horizontal bar chart from zero sharing the y-axis for
    MiniTorchServer vs. vLLM step time and rollout throughput.
- systems.{png,pdf}: 2-panel vertical bar chart from zero for chunked fp32 log-probs peak
    memory and padded vs. packed MATH trainer step time.
- tutorials.{png,pdf}: 3-panel line chart (one y-axis per panel) for Tutorial 1 pretraining
    loss, Tutorial 1 exact match, and Tutorial 2 RL exact match (TIS vs. PG).

Requires matplotlib (uv sync --locked --extra plots). Run from the repository root:
    python scripts/_ai_plot_results.py
"""
from collections import defaultdict
import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "assets" / "metrics"
PLOTS_DIR = ROOT / "assets" / "plots"
STYLE_PATH = ROOT.parent.parent / "team" / "skills" / "seng" / "aml.mplstyle"

# Unified black / muted-red / grey palette.
C_BLACK = "#1A1A1A"
C_RED = "#B22222"
C_DARK_GREY = "#555555"
C_MID_GREY = "#8C8C8C"
C_GRID = "#D0D4D8"


def apply_style():
    """Apply a local matplotlib style when present, falling back to the rcParams below."""
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    else:
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.formatter.use_mathtext": True,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
        })


def metric_grid(ax, axis: str = "y"):
    """Subtle dashed light-grey gridlines on the metric axis only."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.5, color=C_GRID, alpha=0.9)


def save_both(fig, stem: str):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def read_csv(name: str):
    with open(METRICS_DIR / name, newline="") as f:
        return list(csv.DictReader(f))


# ---- 1. MATH500 Learning Curves (LR & Batch-Size Scaling) ----

def plot_math500(rows):
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["run"]].append((int(r["step"]), int(r["prompts"]), float(r["accuracy"])))
    for v in by_run.values():
        v.sort()

    fig, (ax_lr, ax_bs) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)

    # Left: Learning-rate sweep vs. training step.
    s1 = by_run["set2_eta1"]
    s2 = by_run["set2_eta1_s2027"]
    steps = [x[0] for x in s1]
    y1 = [x[2] for x in s1]
    y2 = [x[2] for x in s2]
    y_mean = [(a + b) / 2 for a, b in zip(y1, y2)]

    lr_low = by_run["set2_eta1_lr1e-6"]
    ax_lr.plot([x[0] for x in lr_low], [x[2] for x in lr_low], "-o",
               color=C_MID_GREY, label=r"$\mathrm{lr}=1\times 10^{-6}$ (1 seed)")

    ax_lr.plot(steps, y1, "-", color=C_BLACK, alpha=0.28, linewidth=0.9)
    ax_lr.plot(steps, y2, "-", color=C_BLACK, alpha=0.28, linewidth=0.9)
    ax_lr.plot(steps, y_mean, "-s", color=C_BLACK,
               label=r"$\mathrm{lr}=3\times 10^{-6}$ (2 seeds)")

    lr_hi = by_run["set2_eta1_lr1e-5"]
    ax_lr.plot([x[0] for x in lr_hi], [x[2] for x in lr_hi], "-^",
               color=C_RED, label=r"$\mathrm{lr}=1\times 10^{-5}$ (1 seed)")

    metric_grid(ax_lr, "y")
    ax_lr.set_xlabel("Training step (32 prompts / step)")
    ax_lr.set_ylabel("MATH500 greedy accuracy")
    ax_lr.set_xlim(-3, 103)
    ax_lr.set_ylim(0.46, 0.74)
    ax_lr.legend(loc="lower left")
    ax_lr.set_title("MATH500 accuracy vs. training step (learning rate)", loc="left")

    # Right: Batch size & 3x budget vs. prompts seen.
    b32_p = [x[1] / 1000 for x in s1]
    ax_bs.plot(b32_p, y1, "-", color=C_BLACK, alpha=0.28, linewidth=0.9)
    ax_bs.plot(b32_p, y2, "-", color=C_BLACK, alpha=0.28, linewidth=0.9)
    ax_bs.plot(b32_p, y_mean, "-o", color=C_BLACK,
               label=r"$B=32$, $\mathrm{lr}=3\times 10^{-6}$ (2 seeds)")

    b64 = by_run["set3_eta1_b64"]
    ax_bs.plot([x[1] / 1000 for x in b64], [x[2] for x in b64], "-^",
               color=C_DARK_GREY, label=r"$B=64$, $\mathrm{lr}=3\times 10^{-6}$ (1 seed)")

    b128 = by_run["set3_eta1_b128"]
    ax_bs.plot([x[1] / 1000 for x in b128], [x[2] for x in b128], "-d",
               color=C_MID_GREY, label=r"$B=128$, $\mathrm{lr}=3\times 10^{-6}$ (1 seed)")

    b128_long = by_run["set3_eta1_b128_lr6e-6_long"]
    ax_bs.plot([x[1] / 1000 for x in b128_long], [x[2] for x in b128_long], "--s",
               color=C_DARK_GREY, markerfacecolor="white", markersize=3.8,
               label=r"$B=128$, $\mathrm{lr}=6\times 10^{-6}$ (3$\times$ budget)")

    metric_grid(ax_bs, "y")
    ax_bs.set_xlabel(r"Training prompts seen ($\times 10^3$)")
    ax_bs.set_xlim(-0.3, 10.0)
    ax_bs.legend(loc="lower right")
    ax_bs.set_title("MATH500 accuracy vs. prompts seen (batch size)", loc="left")

    save_both(fig, "math500")


# ---- 2. MATH500 Ablations Overview (All Runs at Once) ----

def plot_ablations(rows, eval_rows):
    grouped = defaultdict(list)
    order = []
    for r in rows:
        cond = r["condition"]
        if cond not in grouped:
            order.append((cond, r["category"]))
        grouped[cond].append(float(r["final_eval"]))

    base_step0_vals = [
        float(r["accuracy"])
        for r in eval_rows
        if r["run"] in ("set2_eta1", "set2_eta1_s2027") and int(r["step"]) == 0
    ]
    base_step0 = statistics.mean(base_step0_vals)

    items = []
    for cond, cat in order:
        vals = grouped[cond]
        mean_val = statistics.mean(vals)
        pts = vals if len(vals) > 1 else None
        col = C_BLACK if cat == "baseline" else C_RED if cat == "sft" else C_DARK_GREY
        items.append((cond, mean_val, col, pts))
    items.sort(key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(items))[::-1]

    ax.axvline(base_step0, color=C_MID_GREY, linestyle=":", linewidth=1.2,
               label=f"Step-0 base ({base_step0:.3f})")

    for yi, (_, val, col, pts) in zip(y, items):
        ax.hlines(yi, base_step0, val, color=col, linewidth=1.8, alpha=0.85, zorder=3)
        ax.scatter(val, yi, color=col, s=42, zorder=4)
        if pts:
            ax.scatter(pts, [yi] * len(pts), color=col, s=22, alpha=0.35, zorder=3)

    handles = [
        plt.Line2D([0], [0], marker="o", color=C_BLACK, linestyle="-", label="Baseline RL (2 seeds)"),
        plt.Line2D([0], [0], marker="o", color=C_DARK_GREY, linestyle="-", label="RL ablation (1 seed)"),
        plt.Line2D([0], [0], marker="o", color=C_RED, linestyle="-", label="SFT cold start (sampled)"),
        plt.Line2D([0], [0], color=C_MID_GREY, linestyle=":", label=f"Step-0 base ({base_step0:.3f})"),
    ]
    metric_grid(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_xlabel("MATH500 accuracy (Qwen3-1.7B-Base)")
    ax.set_xlim(0.48, 0.73)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.legend(handles=handles, loc="lower right")
    ax.set_title("MATH500 final accuracy across runs (Qwen3-1.7B-Base)", loc="left")

    save_both(fig, "ablations")


# ---- 3. Sync vs. Async & Staleness Sweep ----

def plot_async(rows):
    fig, (ax_t, ax_s) = plt.subplots(
        1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )

    groups = [
        (r"GSM8K, sync ($\eta=0$)", "GSM8K", 0),
        (r"GSM8K, async ($\eta=1$)", "GSM8K", 1),
        (r"MATH, sync ($\eta=0$)", "MATH", 0),
        (r"MATH, async ($\eta=1$)", "MATH", 1),
    ]
    y_pos = np.array([3.2, 2.25, 1.0, 0.05])
    bar_h = 0.55

    for y, (_, task, eta) in zip(y_pos, groups):
        subset = [r for r in rows if r["task"] == task and int(r["eta"]) == eta]
        train_s = statistics.mean(float(r["train_s"]) for r in subset)
        wait_s = statistics.mean(float(r["wait_s"]) for r in subset)
        sync_s = statistics.mean(float(r["sync_s"]) for r in subset)

        ax_t.barh(y, train_s, height=bar_h, color=C_BLACK, zorder=3)
        ax_t.barh(y, wait_s, left=train_s, height=bar_h, color=C_RED, zorder=3)
        ax_t.barh(y, sync_s, left=train_s + wait_s, height=bar_h, color=C_MID_GREY, zorder=3)

    handles = [
        Patch(facecolor=C_BLACK, label="Train"),
        Patch(facecolor=C_RED, label="Wait for rollouts"),
        Patch(facecolor=C_MID_GREY, label="Weight sync"),
    ]
    metric_grid(ax_t, "x")
    ax_t.set_yticks(y_pos)
    ax_t.set_yticklabels([g[0] for g in groups])
    ax_t.set_xlabel("Mean trainer time per step (s)")
    ax_t.set_xlim(0, 82)
    ax_t.set_ylim(-0.55, 3.85)
    ax_t.legend(handles=handles, loc="upper right")
    ax_t.set_title("Trainer step-time breakdown (sync vs. async)", loc="left")

    gsm = [r for r in rows if r["task"] == "GSM8K"]
    etas = [0, 1, 2, 4, 8]
    x_idx = np.arange(len(etas))

    sync_vals = [float(r["final_eval"]) for r in gsm if int(r["eta"]) == 0]
    sync_mean = statistics.mean(sync_vals)
    ax_s.axhline(sync_mean, color=C_MID_GREY, linestyle=":", linewidth=1.2,
                 label=f"Sync mean ({sync_mean:.3f})")

    dec_means = []
    dec_x = [0.0, 1.0, 2.0 - 0.08, 3.0 - 0.08, 4.0 - 0.08]
    for i, e in enumerate(etas):
        vals = [float(r["final_eval"]) for r in gsm if int(r["eta"]) == e and r["loss"] == "decoupled"]
        dec_means.append(statistics.mean(vals))
        if len(vals) > 1:
            ax_s.scatter([dec_x[i]] * len(vals), vals, color=C_BLACK, alpha=0.30, s=24, edgecolors="none", zorder=3)
    ax_s.plot(dec_x, dec_means, "-o", color=C_BLACK, label="Decoupled PPO", zorder=4)

    naive_idx = [2.0 + 0.08, 3.0 + 0.08, 4.0 + 0.08]
    naive_vals = [float(r["final_eval"]) for e in (2, 4, 8) for r in gsm if int(r["eta"]) == e and r["loss"] == "naive"]
    ax_s.plot(naive_idx, naive_vals, "--s", color=C_RED, label="Naive PPO", zorder=4)

    metric_grid(ax_s, "y")
    ax_s.set_xticks(x_idx)
    ax_s.set_xticklabels(["0\n(3 seeds)", "1\n(3 seeds)", "2\n(1 seed)", "4\n(1 seed)", "8\n(1 seed)"])
    ax_s.set_xlabel(r"Staleness bound $\eta$ (policy versions)")
    ax_s.set_ylabel("GSM8K greedy accuracy")
    ax_s.set_ylim(0.42, 0.59)
    ax_s.set_xlim(-0.35, 4.35)
    ax_s.legend(loc="lower left")
    ax_s.set_title("GSM8K accuracy vs. staleness bound (OLMo-2-1B)", loc="left")

    save_both(fig, "async")


# ---- 4. MiniTorchServer vs. vLLM Benchmark ----

def plot_engines(rows):
    y = np.arange(len(rows))[::-1]
    bar_h = 0.56

    fig, (ax_t, ax_tp) = plt.subplots(
        1, 2, figsize=(9.4, 3.5), sharey=True, gridspec_kw={"width_ratios": [1.1, 0.95]}
    )

    for yi, r in zip(y, rows):
        train = float(r["train_s"])
        wait = float(r["wait_s"])
        sync = float(r["sync_s"])
        tok_s = float(r["tok_s"]) / 1000.0
        is_vllm = r["engine"].startswith("vllm")

        ax_t.barh(yi, train, height=bar_h, color=C_BLACK, zorder=3)
        ax_t.barh(yi, wait, left=train, height=bar_h, color=C_RED, zorder=3)
        ax_t.barh(yi, sync, left=train + wait, height=bar_h, color=C_MID_GREY, zorder=3)

        ax_tp.barh(yi, tok_s, height=bar_h, color=C_BLACK if is_vllm else C_DARK_GREY, zorder=3)

    handles_t = [
        Patch(facecolor=C_BLACK, label="Train"),
        Patch(facecolor=C_RED, label="Wait for rollouts"),
        Patch(facecolor=C_MID_GREY, label="Weight sync"),
    ]
    metric_grid(ax_t, "x")
    ax_t.set_yticks(y)
    ax_t.set_yticklabels([r["label"] for r in rows])
    ax_t.set_xlabel("Mean step time (s)")
    ax_t.set_xlim(0, 11.2)
    ax_t.legend(handles=handles_t, loc="lower right")
    ax_t.set_title("Trainer step-time breakdown (Qwen2.5-0.5B, GSM8K)", loc="left")

    handles_tp = [
        Patch(facecolor=C_DARK_GREY, label="MiniTorchServer"),
        Patch(facecolor=C_BLACK, label="vLLM"),
    ]
    metric_grid(ax_tp, "x")
    ax_tp.set_xlabel(r"Rollout throughput ($\times 10^3$ tok/s)")
    ax_tp.set_xlim(0, 9.6)
    ax_tp.legend(handles=handles_tp, loc="upper right")
    ax_tp.set_title("Rollout throughput (Qwen2.5-0.5B, GSM8K)", loc="left")

    save_both(fig, "engines")


# ---- 5. Systems Optimizations (Chunked Log-Probs & Sequence Packing) ----

def plot_systems(rows):
    mem_rows = [r for r in rows if r["benchmark"] == "chunked_logprobs"]
    pack_rows = [r for r in rows if r["benchmark"] == "sequence_packing"]

    fig, (ax_m, ax_p) = plt.subplots(1, 2, figsize=(8.8, 3.3))

    mem_labels = [r["variant"].replace(" + ", "\n+ ").replace(" (", "\n(") for r in mem_rows]
    mem_gb = [float(r["peak_mem_gb"]) for r in mem_rows]
    mem_cols = [C_RED, C_MID_GREY, C_BLACK]
    x = np.arange(len(mem_labels))
    ax_m.bar(x, mem_gb, width=0.52, color=mem_cols, zorder=3)
    metric_grid(ax_m, "y")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(mem_labels)
    ax_m.set_ylabel("Peak A100 memory (GB)")
    ax_m.set_ylim(0, 31)
    ax_m.set_title("Peak A100 memory for fp32 log-probs (Qwen2.5-0.5B)", loc="left")

    pack_labels = [r["variant"].replace(" + ", "\n+ ") for r in pack_rows]
    pack_s = [float(r["step_time_s"]) for r in pack_rows]
    pack_cols = [C_RED, C_BLACK]
    xp = np.arange(len(pack_labels))
    ax_p.bar(xp, pack_s, width=0.45, color=pack_cols, zorder=3)
    metric_grid(ax_p, "y")
    ax_p.set_xticks(xp)
    ax_p.set_xticklabels(pack_labels)
    ax_p.set_ylabel("Trainer step time on MATH (s)")
    ax_p.set_ylim(0, 72)
    ax_p.set_title("MATH trainer step time (padded vs. packed)", loc="left")

    save_both(fig, "systems")


# ---- 6. Tutorial 1 & 2 Summary (from assets/metrics/tutorial_runs.csv) ----

def plot_tutorials(rows):
    pre = [r for r in rows if r["stage"] == "pretrain"]
    rl_tis = [r for r in rows if r["run"] == "t2_tis"]
    rl_pg = [r for r in rows if r["run"] == "t2_pg"]

    fig, (ax_loss, ax_pt, ax_r) = plt.subplots(
        1, 3, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.0, 0.9, 1.15]}
    )

    loss_pts = [(int(r["step"]), float(r["loss"])) for r in pre if r["loss"]]
    ax_loss.plot([p[0] for p in loss_pts], [p[1] for p in loss_pts], "-o",
                 color=C_BLACK, zorder=3)
    ax_loss.set_yscale("log")
    metric_grid(ax_loss, "y")
    ax_loss.set_xlabel("Pretraining step")
    ax_loss.set_ylabel("Cross-entropy loss (nats)")
    ax_loss.set_title("Tutorial 1: pretraining loss", loc="left")

    em_pts = [(int(r["step"]), float(r["em_all"])) for r in pre if r["em_all"]]
    em_21_40 = [(int(r["step"]), float(r["em_21_40"])) for r in pre if r["em_21_40"]]
    ax_pt.plot([p[0] for p in em_pts], [p[1] for p in em_pts], "-o",
               color=C_BLACK, label="All lengths", zorder=4)
    ax_pt.plot([p[0] for p in em_21_40], [p[1] for p in em_21_40], "--^",
               color=C_DARK_GREY, label="Lengths 21–40", zorder=3)
    metric_grid(ax_pt, "y")
    ax_pt.set_xlabel("Pretraining step")
    ax_pt.set_ylabel("Exact match")
    ax_pt.set_ylim(0.10, 0.96)
    ax_pt.legend(loc="lower right")
    ax_pt.set_title("Tutorial 1: eval exact match", loc="left")

    steps = [int(r["step"]) for r in rl_tis]
    ax_r.plot(steps, [float(r["em_all"]) for r in rl_tis], "-o",
              color=C_BLACK, label="Truncated IS (all)", zorder=4)
    ax_r.plot(steps, [float(r["em_all"]) for r in rl_pg], "-s",
              color=C_RED, label="Plain PG (all)", zorder=3)
    ax_r.plot(steps, [float(r["em_21_40"]) for r in rl_tis], "--^",
              color=C_BLACK, label="Truncated IS (21–40)", zorder=4)
    ax_r.plot(steps, [float(r["em_21_40"]) for r in rl_pg], "--d",
              color=C_RED, label="Plain PG (21–40)", zorder=3)
    metric_grid(ax_r, "y")
    ax_r.set_xlabel("RL step")
    ax_r.set_ylabel("Exact match")
    ax_r.set_ylim(0.50, 0.96)
    ax_r.legend(loc="lower right", fontsize=7.5)
    ax_r.set_title("Tutorial 2: RL exact match", loc="left")

    save_both(fig, "tutorials")


def main():
    apply_style()
    math500_rows = read_csv("math500_evals.csv")
    plot_math500(math500_rows)
    plot_ablations(read_csv("ablation_summary.csv"), math500_rows)
    plot_async(read_csv("async_runs.csv"))
    plot_engines(read_csv("engine_bench.csv"))
    plot_systems(read_csv("systems_bench.csv"))
    plot_tutorials(read_csv("tutorial_runs.csv"))
    print("Generated: math500, ablations, async, engines, systems, tutorials (PNG + PDF) in assets/plots/")


if __name__ == "__main__":
    main()
