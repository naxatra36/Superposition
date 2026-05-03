"""
render_fig9_theoretical.py — Paper Figure 9 (Theoretical Diagram).

3-row layout illustrating the geometry of representational collapse:
  Row 1: Baseline superposition — initial interference angle α
  Row 2: Forced collapse — feature B zeroed, feature A absorbs its load
  Row 3: Permanent geometric scar — residual displacement after retraining

This figure contains no checkpoint dependency; it is a pure geometric
illustration and can be rendered at any time independently.

Output stem: fig9_theoretical
Output files: figures_output/fig9_theoretical.png  (300 dpi)
              figures_output/fig9_theoretical.pdf  (vector)

Usage
-----
python figures/render_fig9_theoretical.py [--out_dir figures_output]
"""
import argparse
import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Wedge

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.style import save_fig


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Render Fig 9 (theoretical) — geometry of representational collapse."
    )
    p.add_argument("--out_dir", default="figures_output",
                   help="Directory to write PNG and PDF outputs into")
    return p.parse_args()


# ── Rendering helpers ─────────────────────────────────────────────────────────

def _wrap(text: str, width: int = 55) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def _format_ax(ax):
    ax.axis("off")


def _draw_base_circle(ax):
    _format_ax(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    circle = plt.Circle((0, 0), 1, color="lightgray",
                         fill=False, linestyle="-", linewidth=1.2)
    ax.add_patch(circle)
    ax.plot([-1.2, 1.2], [0, 0], color="lightgray", linewidth=0.8, linestyle="--")
    ax.plot([0, 0], [-1.2, 1.2], color="lightgray", linewidth=0.8, linestyle="--")
    ax.plot(0, 0, marker="o", color="black", markersize=2)


def _draw_vector(ax, angle: float, color: str, label: str,
                 linestyle: str = "-", alpha: float = 1.0,
                 label_offset: float = 0.25):
    rad    = np.radians(angle)
    dx, dy = np.cos(rad), np.sin(rad)
    arrow  = patches.FancyArrowPatch(
        (0, 0), (dx, dy),
        color=color,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=2,
        linestyle=linestyle,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            dx + label_offset * np.cos(rad),
            dy + label_offset * np.sin(rad),
            label,
            color=color, fontsize=15, ha="center", va="center",
            alpha=alpha, zorder=4,
        )


# ── Main render function ──────────────────────────────────────────────────────

def render(out_dir: Path) -> None:
    # ── rcParams ──────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "text.usetex":      False,
        "font.family":      "serif",
        "mathtext.fontset": "cm",
        "font.size":        15,
    })

    # ── Constants ─────────────────────────────────────────────────────────────
    angle_A   = 30
    angle_B   = 75
    mid_angle = np.radians((angle_A + angle_B) / 2)

    COLOR_A    = "#2B5B84"   # blue   — feature A vector
    COLOR_B    = "#A63628"   # red    — feature B vector
    COLOR_PULL = "#D97A26"   # orange — pull arrow
    COLOR_SCAR = "#6A3D9A"   # purple — scar wedge

    # ── Figure & grid ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(12, 9.5))
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        3, 2,
        width_ratios=[1.5, 1],
        hspace=0.16,
        wspace=0.05,
    )

    # ── Row 1: Baseline superposition ─────────────────────────────────────────
    ax_text1 = fig.add_subplot(gs[0, 0])
    _format_ax(ax_text1)
    ax_text1.text(
        0.05, 0.70,
        _wrap("Packs features into geometric superposition "
              "at an initial interference angle:"),
        fontsize=15, va="center", ha="left",
    )
    ax_text1.text(
        0.50, 0.35,
        r"$\cos\alpha = \mathbf{\hat{w}}_A^{(A)} \cdot \mathbf{\hat{w}}_B^{(A)}$",
        fontsize=18, va="center", ha="center",
    )

    ax_vis1 = fig.add_subplot(gs[0, 1])
    _draw_base_circle(ax_vis1)
    _draw_vector(ax_vis1, angle_A, COLOR_A, r"$\mathbf{\hat{w}}_A$")
    _draw_vector(ax_vis1, angle_B, COLOR_B, r"$\mathbf{\hat{w}}_B$")
    arc = Arc((0, 0), 0.5, 0.5, angle=0,
              theta1=angle_A, theta2=angle_B,
              color="black", linewidth=1)
    ax_vis1.add_patch(arc)
    ax_vis1.text(
        0.35 * np.cos(mid_angle), 0.35 * np.sin(mid_angle),
        r"$\alpha$", fontsize=13, ha="center", va="center",
    )

    # ── Row 2: Forced collapse ─────────────────────────────────────────────────
    ax_text2 = fig.add_subplot(gs[1, 0])
    _format_ax(ax_text2)
    ax_text2.text(
        0.05, 0.80,
        _wrap("Forces representational collapse by zeroing feature B, "
              "driving feature A to absorb its load:"),
        fontsize=15, va="center", ha="left",
    )
    ax_text2.text(
        0.50, 0.45,
        r"$\mathbf{w}_B \leftarrow \mathbf{0}$",
        fontsize=18, va="center", ha="center",
    )
    ax_text2.text(
        0.50, 0.20,
        r"$\mathbf{\hat{w}}_A \rightarrow \mathbf{\hat{w}}_B$",
        fontsize=18, va="center", ha="center", color=COLOR_PULL,
    )

    ax_vis2 = fig.add_subplot(gs[1, 1])
    _draw_base_circle(ax_vis2)
    _draw_vector(ax_vis2, angle_B, COLOR_B, "", linestyle="--", alpha=0.4)
    ax_vis2.text(
        -0.25, 1.20,
        r"$\mathbf{0} \leftarrow \mathbf{w}_B$",
        color=COLOR_B, fontsize=15, ha="center", va="center", alpha=0.4, zorder=4,
    )
    _draw_vector(ax_vis2, angle_A, COLOR_A, "", linestyle="--", alpha=0.3)
    _draw_vector(ax_vis2, angle_B, COLOR_A, r"$\mathbf{\hat{w}}_A^{(B)}$",
                 label_offset=0.2)
    arrow_pull = patches.FancyArrowPatch(
        (0.8 * np.cos(np.radians(angle_A + 5)),
         0.8 * np.sin(np.radians(angle_A + 5))),
        (0.8 * np.cos(np.radians(angle_B - 5)),
         0.8 * np.sin(np.radians(angle_B - 5))),
        connectionstyle="arc3,rad=.2",
        color=COLOR_PULL,
        arrowstyle="Simple, tail_width=1.5, head_width=6, head_length=8",
        zorder=4,
    )
    ax_vis2.add_patch(arrow_pull)

    # ── Row 3: Permanent scar ─────────────────────────────────────────────────
    ax_text3 = fig.add_subplot(gs[2, 0])
    _format_ax(ax_text3)
    ax_text3.text(
        0.05, 0.80,
        _wrap("Converges to a permanent geometric displacement after "
              "retraining due to the lack of a restoring force:"),
        fontsize=15, va="center", ha="left",
    )
    ax_text3.text(
        0.50, 0.45,
        r"$\mathrm{scar} = 1 - \mathbf{\hat{w}}_A^{(D)} \cdot \mathbf{\hat{w}}_A^{(A)}$",
        fontsize=18, va="center", ha="center",
    )
    ax_text3.text(
        0.53, 0.20,
        r"$= 1 - \cos\alpha$",
        fontsize=18, va="center", ha="center", color=COLOR_SCAR,
    )

    ax_vis3 = fig.add_subplot(gs[2, 1])
    _draw_base_circle(ax_vis3)
    _draw_vector(ax_vis3, angle_A, COLOR_A, r"$\mathbf{\hat{w}}_A^{(A)}$",
                 linestyle="--", alpha=0.3, label_offset=0.3)
    _draw_vector(ax_vis3, angle_B, COLOR_A, r"$\mathbf{\hat{w}}_A^{(D)}$",
                 label_offset=0.2)
    wedge = Wedge((0, 0), 0.9, angle_A, angle_B,
                  color=COLOR_SCAR, alpha=0.2, zorder=1)
    ax_vis3.add_patch(wedge)
    ax_vis3.text(
        0.55 * np.cos(mid_angle) + 0.06,
        0.55 * np.sin(mid_angle),
        "scar",
        color=COLOR_SCAR, fontsize=14, fontweight="bold",
        ha="center", va="center", zorder=5,
    )

    # ── Finalize ──────────────────────────────────────────────────────────────
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    save_fig(fig, "fig9_theoretical", out_dir)
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args    = parse_args()
    out_dir = Path(args.out_dir)
    print("[Fig 9 Theoretical] Rendering...")
    render(out_dir)
    print("[Fig 9 Theoretical] Done.")


if __name__ == "__main__":
    main()
