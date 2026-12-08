"""PASTL plot colours and sizes. Text is 5-7 pt sans-serif, drawn at final print size.

  sizes     FS_LABEL, FS_TICK, FS_SMALL, LW, REF_LW, REF_GREY, MARKER
  models    PASTL, CENTRAL_BIN, ENFORMER
  features  FEATURE_ORDER, feature_colors()
  modes     MODE_COLORS, mode_label() (attention modes)
  tracks    TRACK_GREY (attention tracks)
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Sizes and colours
# ---------------------------------------------------------------------------
# Sizes are final (printed) points.
FS_LABEL = 5          # axis labels
FS_TICK  = 5          # tick labels, legend text
FS_SMALL = 5          # in-axes annotations
LW       = 0.4        # spines, ticks, fit lines
REF_LW   = 0.25       # reference lines (zero, y = x, chance)
REF_GREY = "#888888"  # reference lines
MARKER   = 2.8        # scatter marker area (pt^2) for dense gene clouds

# Model colours
PASTL       = "#3bbcad"   # teal
CENTRAL_BIN = "#8ea6f6"   # periwinkle (Central Bin Linear)
ENFORMER    = "#D1747D"   # rose (Enformer, Enformer Elastic Net)
MODEL_ALPHA = 0.6         # opacity of model colours on lines and bars

# Regulatory-feature colours: seaborn husl (l = 0.7) over FEATURE_ORDER
FEATURE_ORDER = ["CDS", "Intron", "PLS", "ELS", "5UTR", "3UTR", "CTCF"]


def feature_colors(order=FEATURE_ORDER):
    """Feature -> RGB colour (husl over len(order) features)."""
    import seaborn as sns
    return dict(zip(order, sns.husl_palette(len(order), l=0.7)))


# Attention-mode colours: CDS-focused, 3'UTR-focused, Promoter/5'UTR-avoiding
MODE_COLORS = ["#5F9D70", "#C68867", "#807FAD"]
MODE_DISPLAY = {"3'UTR-focused": "3UTR-focused", "Promoter/5'UTR-avoiding": "PLS/5UTR-avoiding"}


def mode_label(name):
    """Figure label of an attention mode."""
    return MODE_DISPLAY.get(name, name)


# Attention-track fill
TRACK_GREY = "#636566"


# ---------------------------------------------------------------------------
# Categorical palettes
# ---------------------------------------------------------------------------
# Fixed PASTL vs. Enformer colours
MODEL_FILL = {
    "pastl":   PASTL,
    "enformer": ENFORMER,
}
MODEL_INK = MODEL_FILL  # single-tone bars: fill and outline/ink are the same colour here

PALETTES = {
    "bold": {
        "cat1": PASTL,       # teal          - primary / PASTL
        "cat2": ENFORMER,    # rose          - secondary / Enformer
        "cat3": CENTRAL_BIN, # periwinkle    - tertiary
        "cat4": "#7D3C98",   # purple        - quaternary
        "cat5": "#B9770E",   # amber/ochre   - fifth
        "other": "#5D6D7E",  # slate grey    - background / other
    },
    "muted": {
        "cat1": "#5A8585",   # muted teal
        "cat2": "#B5654A",   # brick
        "cat3": "#3B4E6E",   # navy
        "cat4": "#8C7A9B",   # mauve
        "cat5": "#C9A24B",   # gold
        "other": "#A8A8A8",  # grey
    },
}
PALETTE_ORDER = ["cat1", "cat2", "cat3", "cat4", "cat5", "other"]

# Continuous colormap for heatmaps (GWAS consequence-class, PWAS, etc.).
HEATMAP_HEX = [
    "#F8D76E",  # Pale Yellow/Gold
    "#ECA472",  # Peach/Orange
    "#CD6C9C",  # Pink
    "#984EA3",  # Magenta-Purple
    "#593895",  # Deep Purple
]

# Active palette (default: bold). Call set_palette() to switch.
_active = "bold"
FILL = dict(PALETTES[_active])
FILL["pastl"] = MODEL_FILL["pastl"]
FILL["enformer"] = MODEL_FILL["enformer"]
GROUP_FILLS = [FILL[k] for k in PALETTE_ORDER]


def set_palette(name):
    """Switch the active palette ('bold' or 'muted'). Reassigns palette.FILL and palette.GROUP_FILLS,
    so read them through the module, not a `from palette import FILL` copy."""
    global _active, FILL, GROUP_FILLS
    assert name in PALETTES, f"Unknown palette '{name}', choose from {list(PALETTES)}"
    _active = name
    FILL = dict(PALETTES[_active])
    FILL["pastl"] = MODEL_FILL["pastl"]
    FILL["enformer"] = MODEL_FILL["enformer"]
    GROUP_FILLS = [FILL[k] for k in PALETTE_ORDER]


def get_heatmap_cmap(reverse=False):
    """Build the continuous colormap from HEATMAP_HEX (gold -> deep purple)."""
    from matplotlib.colors import LinearSegmentedColormap
    hexes = list(reversed(HEATMAP_HEX)) if reverse else HEATMAP_HEX
    return LinearSegmentedColormap.from_list("pastl_heatmap", hexes)


BAR_WIDTH = 0.10  # default bar width / height


def bar_limits(n):
    """Axis limits for n bars at integer positions, edge padding half the gap between bars."""
    return (-0.5, n - 0.5)


def grouped_bar_positions(n_groups, n_bars_per_group, bar_width=BAR_WIDTH, gap=0.03):
    """(offsets, bar_width) for grouped bars; add offsets to np.arange(n_groups)."""
    import numpy as np
    total_width = n_bars_per_group * bar_width + (n_bars_per_group - 1) * gap
    start = -total_width / 2 + bar_width / 2
    offsets = [start + i * (bar_width + gap) for i in range(n_bars_per_group)]
    return offsets, bar_width


def square_legend(ax, labels, colors, **kwargs):
    """Legend with square colour swatches (bar handles otherwise keep the bars' aspect ratio)."""
    import matplotlib.patches as mpatches
    handles = [mpatches.Rectangle((0, 0), 1, 1, facecolor=c) for c in colors]
    kwargs.setdefault("handlelength", 1.0)
    kwargs.setdefault("handleheight", 1.0)
    return ax.legend(handles, labels, **kwargs)


def use_style():
    """Apply the PASTL matplotlib style sheet (spines, ticks, fonts, sizes; no colours)."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    plt.style.use(Path(__file__).parent / "pastl.mplstyle")
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=GROUP_FILLS)
