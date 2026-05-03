"""
style.py — NeurIPS rendering style for all paper figures.

Usage (at the top of every figure script):

    import matplotlib as mpl
    from src.style import NEURIPS_RCPARAMS, BG_COLOR, save_fig
    mpl.rcParams.update(NEURIPS_RCPARAMS)

The steel-blue background (BG_COLOR) is applied to individual axes via
_style_ax() / _style_heatmap_ax(); the figure background remains white for
journal submission.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Colour constants
# ─────────────────────────────────────────────────────────────────────────────

BG_COLOR   = (0.783, 0.838, 0.922)   # steel-blue grey — axes facecolor
GRID_COLOR = "white"

C_RED      = (1.0, 0.0, 0.0)
C_GREEN    = (0.0, 1.0, 0.0)
C_BLUE     = (0.0, 0.0, 1.0)
C_GREY     = (0.45, 0.45, 0.45)

DOT_PARALLEL = "#B8860B"   # dark goldenrod  — parallel / snap threshold line
DOT_ORTHO    = "#6A0DAD"   # purple          — orthogonal reference line
DOT_ANTI     = "#008B8B"   # dark cyan       — anti-aligned reference line
DOT_EVENT    = "#8B4513"   # saddle brown    — t* vertical event lines
DOT_ZERO     = "#2F4F4F"   # dark slate grey — zero-crossing
DOT_REF      = "#333333"   # near-black      — generic reference line

# ─────────────────────────────────────────────────────────────────────────────
# rcParams
# ─────────────────────────────────────────────────────────────────────────────

NEURIPS_RCPARAMS = {
    "font.family":         "serif",
    "font.serif":          ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.labelsize":      9,
    "axes.titlesize":      10,
    "xtick.labelsize":     8,
    "ytick.labelsize":     8,
    "legend.fontsize":     7,
    "figure.dpi":          150,
    "savefig.dpi":         300,
    "axes.linewidth":      0.8,
    "axes.spines.top":     True,
    "axes.spines.right":   True,
    "xtick.direction":     "out",
    "ytick.direction":     "out",
    "xtick.major.size":    3.5,
    "ytick.major.size":    3.5,
    "axes.grid":           True,
    "grid.alpha":          0.6,
    "grid.linewidth":      0.6,
    "grid.color":          "white",
    "figure.facecolor":    "white",
    "axes.facecolor":      BG_COLOR,
    "savefig.facecolor":   "white",
    "lines.linewidth":     1.5,
}

# Apply once at import time so that importing this module is sufficient.
mpl.rcParams.update(NEURIPS_RCPARAMS)


# ─────────────────────────────────────────────────────────────────────────────
# Axis styling helpers
# ─────────────────────────────────────────────────────────────────────────────

def _style_ax(ax: "plt.Axes") -> None:  # type: ignore[name-defined]
    """Apply NeurIPS axis style (with grid) to a standard line plot axis."""
    ax.set_facecolor(BG_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.6, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")


def _style_heatmap_ax(ax: "plt.Axes") -> None:  # type: ignore[name-defined]
    """Apply NeurIPS axis style (NO grid) to an imshow / heatmap axis."""
    ax.set_facecolor(BG_COLOR)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")


# ─────────────────────────────────────────────────────────────────────────────
# Save helper
# ─────────────────────────────────────────────────────────────────────────────

def save_fig(fig: "plt.Figure", stem: str, out_dir: Path) -> None:  # type: ignore[name-defined]
    """Save a figure as both PNG (300 dpi) and PDF (vector).

    Parameters
    ----------
    fig     : matplotlib Figure
    stem    : output file stem, e.g. "fig1_interference_heatmaps"
    out_dir : Path — directory to write files into (created if needed)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.patch.set_facecolor("white")

    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path,           bbox_inches="tight")
    print(f"[save_fig] {png_path}")
    print(f"[save_fig] {pdf_path}")
