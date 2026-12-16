"""Plot style for all figures: scientific, Times New Roman, simple colors.

  from _ai_plot_style import COLORS, gradient, apply
  apply()

Simple colors for single items (black, then gray, then a few plain colors); a viridis /
inferno / magma gradient only for ordered items (e.g. windows of steps, staleness).
"""

import matplotlib.pyplot as plt
import numpy as np

COLORS = ["black", "#7f7f7f", "#1f4e9c", "#b2182b", "#2a7d3c"]  # black, gray, blue, red, green
INK = "black"


def gradient(n, cmap="viridis"):
    """n colors from a continuous palette (viridis, inferno, magma), without the lightest end."""
    return plt.get_cmap(cmap)(np.linspace(0.1, 0.85, n))


def apply():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",  # Times-like math
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            # Ticks inside, on all four sides, with minor ticks
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "lines.linewidth": 1.5,
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
