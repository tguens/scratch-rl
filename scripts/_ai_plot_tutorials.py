"""AI-generated. Run tutorials 1 and 2 on CPU and plot a live summary figure.

Design notes:
- Message: Pretraining loss (sync vs. async) in Tutorial 1 and RL exact match (TIS vs. PG)
    in Tutorial 2 from fresh local CPU runs.
- Plot type: 2-panel line chart (chosen over endpoint bars to show training progression).
- Encoding: Left x = pretraining step, y = cross-entropy loss (nats), color/style = sync vs. async.
    Right x = RL step, y = exact match, color/style = loss (TIS vs. PG).
- Colors: Shared black / muted-red / grey palette.

Requires PyTorch and matplotlib (`uv sync --locked --extra plots`).
Writes assets/plots/tutorials_live.{png,pdf}. Run from the repository root:
    python scripts/_ai_plot_tutorials.py
"""
from pathlib import Path
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = ROOT / "assets" / "plots"
STYLE_PATH = ROOT.parent.parent / "team" / "skills" / "seng" / "aml.mplstyle"

C_BLACK = "#1A1A1A"
C_RED = "#B22222"
C_MID_GREY = "#8C8C8C"
C_GRID = "#D0D4D8"

# Matches Tutorial 1 stdout: "Ran 250 on (32, 55) - loss 0.1264 - ..."
PRETRAIN_LOSS_RE = re.compile(r"Ran\s+(\d+)\s+on\s+\([^)]+\)\s*-\s*loss\s+([0-9]*\.?[0-9]+)")
# Matches Tutorial 2 stdout: "eval 50 (exact match): all 0.879 [10,14] ..."
RL_EVAL_RE = re.compile(r"eval\s+(\d+)\s+\(exact match\):\s+all\s+([0-9]*\.?[0-9]+)")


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
            "figure.constrained_layout.use": True,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
        })


def run_tutorial(module: str, extra_args: list[str]) -> str:
    cmd = [sys.executable, "-m", module, "--device", "cpu", *extra_args]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return res.stdout + "\n" + res.stderr


def parse_series(text: str, pattern: re.Pattern[str], label: str) -> tuple[list[int], list[float]]:
    steps, vals = [], []
    for line in text.splitlines():
        m = pattern.search(line)
        if m:
            steps.append(int(m.group(1)))
            vals.append(float(m.group(2)))
    if not steps:
        raise RuntimeError(f"No {label} data parsed from tutorial output")
    return steps, vals


def main():
    apply_style()

    out_pre_async = run_tutorial("tutorials.1_sampler_trainer", [])
    out_pre_sync = run_tutorial("tutorials.1_sampler_trainer", ["--sync"])
    out_rl_tis = run_tutorial("tutorials.2_rl_loop", ["--loss", "tis"])
    out_rl_pg = run_tutorial("tutorials.2_rl_loop", ["--loss", "pg"])

    s_pa, l_pa = parse_series(out_pre_async, PRETRAIN_LOSS_RE, "Tutorial 1 async loss")
    s_ps, l_ps = parse_series(out_pre_sync, PRETRAIN_LOSS_RE, "Tutorial 1 sync loss")
    s_tis, e_tis = parse_series(out_rl_tis, RL_EVAL_RE, "Tutorial 2 TIS eval")
    s_pg, e_pg = parse_series(out_rl_pg, RL_EVAL_RE, "Tutorial 2 PG eval")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    ax1.plot(s_ps, l_ps, "--", color=C_MID_GREY, label="Sync")
    ax1.plot(s_pa, l_pa, "-", color=C_BLACK, label="Async")
    ax1.set_yscale("log")
    ax1.set_axisbelow(True)
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.5, color=C_GRID, alpha=0.9)
    ax1.set_xlabel("Pretraining step")
    ax1.set_ylabel("Cross-entropy loss (nats)")
    ax1.legend(loc="upper right")
    ax1.set_title("Tutorial 1: pretraining loss (sync vs. async)", loc="left")

    ax2.plot(s_tis, e_tis, "-o", color=C_BLACK, label="Truncated IS (tis)")
    ax2.plot(s_pg, e_pg, "--s", color=C_RED, label="Plain PG (pg)")
    ax2.set_axisbelow(True)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, color=C_GRID, alpha=0.9)
    ax2.set_xlabel("RL step")
    ax2.set_ylabel("Exact match")
    ax2.legend(loc="lower right")
    ax2.set_title("Tutorial 2: RL exact match (toy arithmetic)", loc="left")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS_DIR / f"tutorials_live.{ext}", dpi=300)
    plt.close(fig)
    print("Generated assets/plots/tutorials_live.{png,pdf}")


if __name__ == "__main__":
    main()
