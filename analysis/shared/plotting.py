"""
Plotting helpers: fixed-size axes in inches, png + pdf saving, scatter with a
least-squares line, and text formatting.
"""
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import palette

SCATTER_ALPHA = 0.4


def um(s: str) -> str:
    """Unicode minus for negative numbers in text."""
    return s.replace("-", "−")


class _ZeroFmt(mpl.ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return "0" if abs(x) < 1e-12 else super().__call__(x, pos)


def zero_fmt(ax, axis: str = "y"):
    """Default tick labels, with zero as '0'."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(_ZeroFmt())


def canvas(w: float, h: float):
    """Figure of w x h inches."""
    return plt.figure(figsize=(w, h))


def axes(fig, x: float, y: float, w: float, h: float):
    """Axes of w x h inches, x and y inches from the figure's bottom-left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def save(fig, fig_dir: str | Path, stem: str):
    """Save as png and pdf, then close."""
    for ext in ("png", "pdf"):
        fig.savefig(Path(fig_dir) / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def scatter_fit(ax, x, y, color) -> tuple[float, float]:
    """Gene scatter with a grey least-squares line; returns (slope, intercept)."""
    ax.scatter(x, y, facecolors=color, edgecolors="none", alpha=SCATTER_ALPHA, s=palette.MARKER, linewidths=0, zorder=2)
    slope, icpt = np.polyfit(x, y, 1)
    xr = np.array([np.min(x), np.max(x)])
    ax.plot(xr, slope * xr + icpt, color=palette.REF_GREY, linewidth=palette.LW, zorder=3)
    return slope, icpt


def text_clearance(ax, txt, x, y, slope: float, icpt: float, top: bool) -> float:
    """y-limit (top or bottom) that keeps a corner text clear of the points and fit line under it."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tb, inv = txt.get_window_extent(rend), ax.transData.inverted()
    x0, x1 = inv.transform((tb.x0, 0))[0], inv.transform((tb.x1, 0))[0]
    lo, hi = ax.get_ylim()
    hfr = tb.height / ax.get_window_extent(rend).height
    under = (x >= x0) & (x <= x1)
    if top:
        yt = max(slope * x0 + icpt, slope * x1 + icpt, float(y[under].max()) if under.any() else -np.inf)
        return lo + (yt + 0.04 * (hi - lo) - lo) / (0.97 - hfr)
    yb = min(slope * x0 + icpt, slope * x1 + icpt, float(y[under].min()) if under.any() else np.inf)
    f = 0.03 + hfr
    return (yb - 0.04 * (hi - lo) - f * hi) / (1 - f)
