"""Shared figure style: a fixed, validated categorical palette and recessive axes.

Color follows the architecture, never its rank, so every figure in every experiment shows the same model in the
same color.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (validated palette).
ARCH_STYLE = {
    "GGGG": ("#257de0", "o", "pure GDN"),
    "AGGG": ("#f47230", "s", "attn @ layer 0"),
    "GAGG": ("#00b894", "^", "attn @ layer 1"),
    "GGAG": ("#f2a600", "D", "attn @ layer 2"),
    "GGGA": ("#ee7fac", "v", "attn @ layer 3"),
    "AAAA": ("#008a17", "P", "pure attention (reference)"),
}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(arch: str) -> tuple[str, str, str]:
    return ARCH_STYLE.get(arch, (MUTED, "x", arch))


def ordered(archs) -> list[str]:
    return [a for a in ARCH_STYLE if a in archs] + sorted(a for a in archs if a not in ARCH_STYLE)


def setup_axes(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
