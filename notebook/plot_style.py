"""PRISM-like matplotlib styling and the botanical colour palette used in the figures."""

from pathlib import Path

import matplotlib.pyplot as plt

INK = "#000000"
INK_GRAY_MEDIUM = "#666666"

BOTANICAL_FERN  = "#4a7c59"
BOTANICAL_TERRA = "#b7472a"
BOTANICAL_CREAM = "#f5f3ed"

ANIMAL_PALETTE_BOTANICAL = [
    "#4a7c59",
    "#b7472a",
    "#5a8a7a",
    "#8b7aab",
    "#f9a620",
    "#c9784d",
    "#7a8c54",
    "#a05d6b",
]


def apply_prism_style(font_size: int = 11) -> None:
    """Set PRISM-like rcParams; line widths, tick sizes and paddings scale with `font_size`."""
    plt.style.use("default")
    # sizes scale from an 18 pt design
    s = font_size / 18.0
    plt.rcParams.update({
        # TrueType fonts, editable in Illustrator
        "pdf.fonttype": 42,
        "ps.fonttype":  42,
        "font.family":  "Arial",
        "font.weight":  "bold",

        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.facecolor":    "none",
        "axes.labelweight":  "bold",
        "axes.titleweight":  "bold",
        "axes.grid":         False,

        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "xtick.minor.size":  0,
        "ytick.minor.size":  0,

        "figure.facecolor":  "none",
        "figure.dpi":        150,

        "legend.framealpha":   0,
        "legend.borderpad":    0.4,
        "legend.handlelength": 1.5,

        "scatter.edgecolors": "none",

        "savefig.facecolor":    "none",
        "savefig.edgecolor":    "none",
        "savefig.dpi":          300,
        "savefig.transparent":  True,

        "text.color":       INK,
        "axes.edgecolor":   INK,
        "axes.labelcolor":  INK,
        "xtick.color":      INK,
        "ytick.color":      INK,
        "font.size":             font_size,
        "axes.labelsize":        font_size,
        "axes.titlesize":        font_size + 1,
        "figure.titlesize":      font_size + 2,
        "xtick.labelsize":       font_size,
        "ytick.labelsize":       font_size,
        "legend.fontsize":       font_size - 1,
        "legend.title_fontsize": font_size - 1,
        "legend.frameon":        False,
        "legend.loc":            "upper right",
        "axes.linewidth":    max(round(1.64 * s, 2), 1.0),
        "xtick.major.width": max(round(1.64 * s, 2), 1.0),
        "ytick.major.width": max(round(1.64 * s, 2), 1.0),
        "xtick.major.size":  round(13.1 * s, 1),
        "ytick.major.size":  round(13.1 * s, 1),
        "xtick.major.pad":   round(4 * s, 1),
        "ytick.major.pad":   round(4 * s, 1),
        "axes.titlepad":     round(10 * s, 1),
        "axes.labelpad":     round(6 * s, 1),
        "lines.linewidth":   round(2.0 * s, 2),
        "lines.markersize":  round(6 * s, 1),
        "patch.linewidth":   round(0.5 * s, 2),
        "errorbar.capsize":  round(3 * s, 1),
    })


def save_figure(fig, path) -> None:
    """Save `fig` as `path`.pdf with a transparent background."""
    fig.savefig(Path(path).with_suffix(".pdf"), format="pdf", transparent=True, bbox_inches="tight",
                pad_inches=0.05, edgecolor="none", facecolor="none")


def format_axis_for_prism(ax, xlabel=None, ylabel=None) -> None:
    """Set bold axis labels and PRISM-style outward ticks; hide the top and right spines."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontweight="bold")
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontweight="bold")
    ax.tick_params(axis="both", which="major", direction="out",
                   length=plt.rcParams["xtick.major.size"],
                   width=plt.rcParams["xtick.major.width"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
