r"""
Measure which genomic features PASTL attention favours and group genes into attention modes.

For each gene, computes Cohen's d of attention for feature vs non-feature bins
(CDS, intron, PLS, ELS, 5'UTR, 3'UTR, CTCF), distance-matched within strata of
distance to the TSS, then Ward-clusters genes on the matched d into attention
modes and ranks example genes per mode.

Usage:
  python analysis/attention/attention.py \
      --weights out/analysis/attention/tables/spatial_weights.pkl \
      --annotation out/analysis/attention/tables/feature_annotation.tsv \
      --sequences_bed data/sequences_protein.bed \
      --output_dir out/analysis/attention

  Add --plot_only to redraw the figures from the saved tables.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.transforms as mtransforms
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.legend_handler import HandlerPatch
from matplotlib.textpath import TextPath
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import plotting as pl
from analysis.shared import stats

# Enformer output geometry (weights are oriented 5'->3', so bin 448 is the TSS)
NUM_BINS      = 896
BIN_SIZE      = 128
TSS_BIN       = NUM_BINS // 2
OUTPUT_RADIUS = (NUM_BINS * BIN_SIZE) // 2   # 57,344 bp
SEQ_HALF      = 196_608 // 2                  # 98,304 bp, half the input window
CROP_BP       = 40_960                        # input bp cropped from each side before the output bins

STRATUM_BINS     = 8      # distance-to-TSS stratum width for matched d (~1 kb)
MIN_FEATURE_BINS = 3      # fewer feature bins -> matched d is missing (0 for clustering only)
PLS_CENTRAL_BINS = 8      # PLS within ~1 kb of the TSS
PLS_DISTAL_BINS  = 40     # PLS more than ~5 kb from the TSS
K_RANGE          = range(3, 7)
N_ARI_BOOT       = 100    # gene resamples for cluster stability (ARI)
N_PROFILE_BOOT   = 200    # gene resamples for profile CIs
SMOOTH_GENES     = 15     # rolling mean over genes within each mode
PROFILE_SIGMA    = 1      # Gaussian smoothing of the mode means (bins, display only)
TSS_WINDOW       = 20     # +-bins around the TSS
ZOOM_KB          = 10.0   # +-kb for the per-mode profiles
SEED = 0

FEATURE_ORDER    = palette.FEATURE_ORDER
CLUSTER_FEATURES = ["CDS", "PLS", "ELS", "5UTR", "3UTR", "CTCF"]   # intron shown, not clustered
FEATURE_MAP = {
    "CDS":    ("CDSStarts",  "CDSEnds"),
    "Intron": ("IntronStarts", "IntronEnds"),
    "PLS":    ("PLS_Starts", "PLS_Ends"),
    "ELS":    ("ELS_Starts", "ELS_Ends"),
    "5UTR":   ("5UTRStarts", "5UTREnds"),
    "3UTR":   ("3UTRStarts", "3UTREnds"),
    "CTCF":   ("CTCF_Starts", "CTCF_Ends"),
}
FEATURE_ZORDER = {"Intron": 2, "CDS": 3, "5UTR": 4, "3UTR": 4, "PLS": 5, "ELS": 5, "CTCF": 6}

# Strata for the sensitivity analysis
STRATA = {
    "s8":     np.arange(NUM_BINS) // 8,
    "s4":     np.arange(NUM_BINS) // 4,
    "s8tss":  (np.arange(NUM_BINS) + 4) // 8,   # 8-bin strata with the TSS bin mid-stratum
}
STRATA_LABELS = {"s8": "8-bin strata", "s4": "4-bin strata", "s8tss": "8-bin strata, TSS centred"}
PLS_GROUPS = {"central": "≤1 kb", "distal": ">5 kb",
              "distal_up": ">5 kb\nupstream", "distal_down": ">5 kb\ndownstream"}

# Attention modes (named from their median matched d, see name_modes)
MODES = ["CDS-focused", "3'UTR-focused", "Promoter/5'UTR-avoiding"]
MODE_COLORS = dict(zip(MODES, palette.MODE_COLORS))

# Example genes for the tracks; the top N_EXAMPLES per mode are also drawn
EXAMPLE_GENES  = ["COL1A2", "ELN", "EEF1B2"]
N_EXAMPLES   = 5
SCORE_WEIGHTS = {"matched_d": 1.0, "enrichment": 1.0, "centroid": 0.5, "snr": 1.5}
MIN_PEAK_FOLD      = 4.0     # peak weight x 896 (drops near-flat genes)
MIN_PEAK_DIST_BINS = 16      # CDS/3'UTR modes: peak at least ~2 kb from the TSS
MIN_UTR3_DIST_BINS = 16      # 3'UTR mode: nearest 3'UTR bin at least ~2 kb from the TSS
MIN_FLANK_FOLD     = 2.0     # promoter-avoiding mode: attention just outside PLS/5'UTR
FLANK_BINS         = 8
MIN_BACKGROUND_BINS = 20
DEDUP_BP           = 10_000  # examples within this distance (same chromosome) count as one locus

# Figure styling
NA_GREY      = "#cccccc"                       # features absent from the window
DIVERGING    = plt.get_cmap("RdBu_r")
GENE_LEN_CAP = OUTPUT_RADIUS / 1000            # kb; longer gene bodies extend past the window
GENE_LEN_CMAP = LinearSegmentedColormap.from_list("gene_length", ["#d9d6d7", "#c85f7a"])
STRATA_GREYS = ["#4D4D4D", "#999999", "#D3D3D3"]
AXIS_OFFSET  = 1.5                             # pt, detached track axes

# Panel sizes (inches)
HEAT_W, HEAT_H = 1.68, 2.92                    # heatmaps
STRIP_H        = 0.43                          # strips above them
BAR_W          = 0.086                         # mode and gene-length bars
CBAR_W, CBAR_H = 0.79, 0.05
TRACK_W        = 2.42                          # 115 kb output window
TRACK_SIG_H, TRACK_GAP, TRACK_STRIP_H, TRACK_PITCH = 0.60, 0.026, 0.137, 0.979


# ---------------------------------------------------------------------------
# Inputs and masks
# ---------------------------------------------------------------------------
def load_inputs(weights_path, annotation_path, sequences_bed):
    """Attention weights {gene: (896,)}, annotation and bed indexed by gene; introns added to the annotation."""
    weights = pd.read_pickle(weights_path)
    ann = pd.read_csv(annotation_path, sep="\t").set_index("Symbol")
    bed = pd.read_csv(sequences_bed, sep="\t").set_index("symbol")
    return weights, add_introns(ann, bed), bed


def add_introns(ann: pd.DataFrame, bed: pd.DataFrame) -> pd.DataFrame:
    """Intron intervals = gaps between consecutive exons of the target transcript (NaN if none)."""
    starts, ends = {}, {}
    for sym in ann.index:
        if sym not in bed.index:
            starts[sym] = ends[sym] = np.nan
            continue
        st = [int(x) for x in str(bed.loc[sym, "exonstarts"]).split(",") if x != ""]
        en = [int(x) for x in str(bed.loc[sym, "exonends"]).split(",") if x != ""]
        ex = sorted(zip(st, en))
        gaps = [(ex[i][1], ex[i + 1][0]) for i in range(len(ex) - 1) if ex[i + 1][0] - ex[i][1] > 0]
        starts[sym] = ",".join(str(g[0]) for g in gaps) if gaps else np.nan
        ends[sym] = ",".join(str(g[1]) for g in gaps) if gaps else np.nan
    ann = ann.copy()
    ann["IntronStarts"] = pd.Series(starts)
    ann["IntronEnds"] = pd.Series(ends)
    return ann


def parse_coords(starts, ends) -> list[tuple[int, int]]:
    """Comma-separated interval columns -> [(start, end)]."""
    if pd.isna(starts) or pd.isna(ends):
        return []
    return list(zip([int(x) for x in str(starts).split(",")], [int(x) for x in str(ends).split(",")]))


def binary_mask(row, start_col: str, end_col: str) -> np.ndarray:
    """896-bin mask of a feature (any overlapping base), oriented 5'->3'."""
    mask = np.zeros(NUM_BINS)
    window_start = row["TSS"] - OUTPUT_RADIUS
    for s, e in parse_coords(row[start_col], row[end_col]):
        bin_s = max(0, int(np.floor((s - window_start) / BIN_SIZE)))
        bin_e = min(NUM_BINS - 1, int(np.ceil((e - window_start) / BIN_SIZE)))
        if bin_s <= bin_e:
            mask[bin_s:bin_e + 1] = 1
    return mask[::-1] if row["Strand"] == "-" else mask


def feature_mask(row, feat: str) -> np.ndarray:
    """Feature mask; intron bins that overlap 5'UTR, CDS or 3'UTR are dropped."""
    mask = binary_mask(row, *FEATURE_MAP[feat])
    if feat == "Intron":
        exon = sum(binary_mask(row, *FEATURE_MAP[f]) for f in ("5UTR", "CDS", "3UTR"))
        mask[exon > 0] = 0
    return mask


def gene_body_mask(bed_row) -> np.ndarray:
    """896-bin mask from the first exon start to the last exon end, oriented 5'->3' (as in the dataset)."""
    mask = np.zeros(NUM_BINS)
    starts = [int(x) for x in str(bed_row["exonstarts"]).split(",") if x]
    ends = [int(x) for x in str(bed_row["exonends"]).split(",") if x]
    if not starts or not ends:
        mask += 1.0
    else:
        seq_start = int(bed_row["start"])
        bin_s = max(0, int(np.floor((min(starts) - seq_start - CROP_BP) / BIN_SIZE)))
        bin_e = min(NUM_BINS - 1, int(np.floor((max(ends) - seq_start - CROP_BP) / BIN_SIZE)))
        if bin_s <= bin_e and bin_e >= 0 and bin_s < NUM_BINS:
            mask[bin_s:bin_e + 1] = 1.0
    return mask[::-1] if bed_row["strand"] == "-" else mask


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------
def cohens_d(g1: np.ndarray, g2: np.ndarray) -> float:
    """Cohen's d with pooled SD; NaN if either group has < 2 values, 0 if the pooled SD is 0."""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    pooled = ((n1 - 1) * np.var(g1, ddof=1) + (n2 - 1) * np.var(g2, ddof=1)) / (n1 + n2 - 2)
    return 0.0 if pooled == 0 else (np.mean(g1) - np.mean(g2)) / np.sqrt(pooled)


def matched_d(logw: np.ndarray, mask: np.ndarray, stratum: np.ndarray) -> float:
    """Distance-matched d: Cohen's d (feature vs background) within each stratum,
    averaged over strata with >= 2 bins of each, weighted by feature bins. NaN if none qualify."""
    ns = int(stratum.max()) + 1
    f, b = mask == 1, mask == 0
    nf = np.bincount(stratum[f], minlength=ns).astype(float)
    nb = np.bincount(stratum[b], minlength=ns).astype(float)
    v = (nf >= 2) & (nb >= 2)
    if not v.any():
        return np.nan
    mf = np.bincount(stratum[f], weights=logw[f], minlength=ns) / np.maximum(nf, 1)
    mb = np.bincount(stratum[b], weights=logw[b], minlength=ns) / np.maximum(nb, 1)
    ssf = np.bincount(stratum[f], weights=(logw[f] - mf[stratum[f]]) ** 2, minlength=ns)
    ssb = np.bincount(stratum[b], weights=(logw[b] - mb[stratum[b]]) ** 2, minlength=ns)
    nf, nb, mf, mb, ssf, ssb = nf[v], nb[v], mf[v], mb[v], ssf[v], ssb[v]
    pooled = (ssf + ssb) / (nf + nb - 2)
    d = np.where(pooled > 0, (mf - mb) / np.sqrt(np.where(pooled > 0, pooled, 1.0)), 0.0)
    return float(np.sum(d * nf) / np.sum(nf))


def effect_sizes(weights: dict, ann: pd.DataFrame, bed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-gene raw and matched d by feature (and gene-body bins), plus the sensitivity d.

    Genes need cached weights (not all zero), a CDS annotation and a bed row.
    """
    dist = np.arange(NUM_BINS) - TSS_BIN
    main, sens = [], []
    for sym, row in ann.iterrows():
        if sym not in weights or pd.isna(row["CDSStarts"]) or sym not in bed.index:
            continue
        w = weights[sym].astype(float)
        if np.all(w == 0):
            continue
        logw = np.log(np.maximum(w, 1e-12))   # softmax weights are > 0
        rec = {"gene": sym, "split": bed.loc[sym, "split"]}
        srec = {"gene": sym}
        for feat in FEATURE_ORDER:
            m = feature_mask(row, feat)
            rec[f"raw_d_{feat}"] = cohens_d(w[m == 1], w[m == 0])
            ok = int(m.sum()) >= MIN_FEATURE_BINS
            rec[f"matched_d_{feat}"] = matched_d(logw, m, STRATA["s8"]) if ok else np.nan
            for name in ("s4", "s8tss"):
                srec[f"{name}_{feat}"] = matched_d(logw, m, STRATA[name]) if ok else np.nan
        pls = feature_mask(row, "PLS")
        groups = {"central": pls * (np.abs(dist) <= PLS_CENTRAL_BINS),
                  "distal": pls * (np.abs(dist) > PLS_DISTAL_BINS)}
        groups["distal_up"] = groups["distal"] * (dist < 0)
        groups["distal_down"] = groups["distal"] * (dist > 0)
        for key, mm in groups.items():
            srec[f"pls_{key}"] = (matched_d(logw, mm, STRATA["s8"])
                                  if int(mm.sum()) >= MIN_FEATURE_BINS else np.nan)
        rec["gene_body_bins"] = int(gene_body_mask(bed.loc[sym]).sum())
        main.append(rec)
        sens.append(srec)
    return pd.DataFrame(main), pd.DataFrame(sens)


def feature_tests(d: pd.DataFrame) -> pd.DataFrame:
    """Median raw and matched d per feature, Wilcoxon of matched d vs 0 (BH), and paired tests vs intron."""
    rows = []
    for feat in FEATURE_ORDER:
        md = d[f"matched_d_{feat}"].dropna().to_numpy()
        rows.append(dict(test=f"{feat} vs 0", n_genes=len(md),
                         median_raw_d=float(d[f"raw_d_{feat}"].median()),
                         median_matched_d=float(np.median(md)),
                         p=wilcoxon(md).pvalue))
    tab = pd.DataFrame(rows)
    tab["p_bh"] = stats.bh(tab["p"].fillna(1.0))
    paired = []
    for a in ("CDS", "3UTR"):
        sub = d[[f"matched_d_{a}", "matched_d_Intron"]].dropna()
        diff = (sub[f"matched_d_{a}"] - sub["matched_d_Intron"]).to_numpy()
        paired.append(dict(test=f"{a} vs Intron (paired)", n_genes=len(diff),
                           median_diff=float(np.median(diff)), p=wilcoxon(diff).pvalue))
    return pd.concat([tab, pd.DataFrame(paired)], ignore_index=True)


def sensitivity_summary(d: pd.DataFrame, sens: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median matched d per feature under each stratum setting; PLS d by distance from the TSS (Wilcoxon vs 0)."""
    cols = {"s8": "matched_d_{}", "s4": "s4_{}", "s8tss": "s8tss_{}"}
    src = {"s8": d, "s4": sens, "s8tss": sens}
    strata = []
    for feat in FEATURE_ORDER:
        rec = {"feature": feat}
        for name, pat in cols.items():
            v = src[name][pat.format(feat)].dropna()
            rec[f"median_{name}"], rec[f"n_{name}"] = float(v.median()), len(v)
        strata.append(rec)
    pls = []
    for key in PLS_GROUPS:
        v = sens[f"pls_{key}"].dropna().to_numpy()
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        pls.append(dict(group=key, n=len(v), median=q50, q25=q25, q75=q75, p=wilcoxon(v).pvalue))
    return pd.DataFrame(strata), pd.DataFrame(pls)


# ---------------------------------------------------------------------------
# Attention profiles
# ---------------------------------------------------------------------------
def boot_band(A: np.ndarray, rng, n_boot: int = N_PROFILE_BOOT):
    """Mean over rows (genes) with a 95% bootstrap CI."""
    n = A.shape[0]
    boots = np.empty((n_boot, A.shape[1]))
    for b in range(n_boot):
        boots[b] = A[rng.integers(0, n, n)].mean(axis=0)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return A.mean(axis=0), lo, hi


def weight_matrix(weights: dict, genes) -> np.ndarray:
    """Genes x 896 attention weights."""
    return np.vstack([weights[g].astype(float) for g in genes])


def tss_profile(weights: dict, genes, rng) -> pd.DataFrame:
    """Mean fold-over-uniform attention (weight x 896) within +-TSS_WINDOW bins of the TSS."""
    win = np.arange(TSS_BIN - TSS_WINDOW, TSS_BIN + TSS_WINDOW + 1)
    m, lo, hi = boot_band(weight_matrix(weights, genes)[:, win] * NUM_BINS, rng)
    return pd.DataFrame({"bin": win - TSS_BIN, "mean_fold": m, "ci_lo": lo, "ci_hi": hi})


def relative_log2(W: np.ndarray) -> np.ndarray:
    """log2(weight / the gene's median weight)."""
    return np.log2(W / np.median(W, axis=1, keepdims=True))


def mode_profiles(weights: dict, modes: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per mode: mean relative attention (log2) over the window and fold-over-uniform within +-ZOOM_KB (bootstrap CI)."""
    x_kb = (np.arange(NUM_BINS) - TSS_BIN) * BIN_SIZE / 1000
    zoom = np.abs(x_kb) <= ZOOM_KB
    log2_rows, fold_rows = [], []
    for name in mode_order(modes):
        W = weight_matrix(weights, modes.loc[modes["mode_name"] == name, "gene"])
        log2_rows.append(pd.DataFrame({"mode_name": name, "position_kb": x_kb,
                                       "mean_log2": relative_log2(W).mean(axis=0)}))
        m, lo, hi = boot_band(W[:, zoom] * NUM_BINS, rng)
        fold_rows.append(pd.DataFrame({"mode_name": name, "position_kb": x_kb[zoom],
                                       "mean_fold": m, "ci_lo": lo, "ci_hi": hi}))
    return pd.concat(log2_rows, ignore_index=True), pd.concat(fold_rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Attention modes
# ---------------------------------------------------------------------------
def name_modes(M: pd.DataFrame, labels: np.ndarray) -> dict:
    """Cluster -> mode name: most negative median PLS + 5'UTR d is promoter/5'UTR-avoiding;
    of the rest, higher median 3'UTR d is 3'UTR-focused, the other CDS-focused."""
    med = {c: M[labels == c].median() for c in np.unique(labels)}
    avoider = min(med, key=lambda c: med[c]["PLS"] + med[c]["5UTR"])
    utr3 = max((c for c in med if c != avoider), key=lambda c: med[c]["3UTR"])
    return {c: MODES[2] if c == avoider else MODES[1] if c == utr3 else MODES[0] for c in med}


def cluster_modes(d: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ward clustering of matched d (missing -> 0) with k by maximum silhouette over K_RANGE.

    Returns the per-gene mode table (in figure row order: modes by median CDS d, genes by
    gene-body length), the silhouette/ARI table and per-mode median matched d.
    """
    M = d.set_index("gene")[[f"matched_d_{f}" for f in FEATURE_ORDER]]
    M.columns = FEATURE_ORDER
    X = M[CLUSTER_FEATURES].fillna(0.0).to_numpy()
    Z = linkage(X, method="ward", metric="euclidean")
    sils = {k: float(silhouette_score(X, fcluster(Z, k, criterion="maxclust"))) for k in K_RANGE}
    best_k = max(sils, key=sils.get)
    labels = fcluster(Z, best_k, criterion="maxclust")

    aris = []
    for _ in range(N_ARI_BOOT):
        idx = rng.integers(0, len(X), len(X))
        lb = fcluster(linkage(X[idx], method="ward", metric="euclidean"), best_k, criterion="maxclust")
        aris.append(adjusted_rand_score(labels[idx], lb))
    clustering = pd.DataFrame({"k": list(sils), "silhouette": list(sils.values())})
    clustering["chosen"] = clustering["k"] == best_k
    clustering.loc[clustering["chosen"], ["ari_mean", "ari_sd"]] = [np.mean(aris), np.std(aris)]

    names = name_modes(M, labels)
    centroid = {c: X[labels == c].mean(axis=0) for c in names}
    modes = pd.DataFrame({
        "gene": M.index, "split": d["split"].to_numpy(), "mode": labels,
        "mode_name": [names[c] for c in labels],
        "dist_to_centroid": [float(np.linalg.norm(x - centroid[c])) for x, c in zip(X, labels)],
        "gene_body_bins": d["gene_body_bins"].to_numpy(),
    })
    summary = M.groupby(modes["mode_name"].to_numpy()).median()
    summary.insert(0, "n_genes", modes["mode_name"].value_counts())
    summary = summary.sort_values("CDS", ascending=False).rename_axis("mode_name").reset_index()
    order = {name: i for i, name in enumerate(summary["mode_name"])}
    modes = modes.assign(_o=modes["mode_name"].map(order)).sort_values(
        ["_o", "gene_body_bins", "gene"]).drop(columns="_o").reset_index(drop=True)
    modes.insert(4, "leaf_order", np.arange(len(modes)))
    return modes, clustering, summary


def mode_order(modes: pd.DataFrame) -> list[str]:
    """Mode names in figure (row) order."""
    return list(dict.fromkeys(modes.sort_values("leaf_order")["mode_name"]))


# ---------------------------------------------------------------------------
# Example genes
# ---------------------------------------------------------------------------
def example_metrics(weights: dict, ann: pd.DataFrame, modes: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Per-gene ranking metrics on attention normalised to sum 1: feature enrichment, PLS/5'UTR notch,
    signal-to-background ratio and the attention peak."""
    d_idx = d.set_index("gene")
    recs = []
    for _, mrow in modes.sort_values("leaf_order").iterrows():
        g = mrow["gene"]
        row = ann.loc[g]
        w = weights[g].astype(float)
        w = w / w.sum()
        masks = {F: feature_mask(row, F) for F in FEATURE_ORDER}
        rec = dict(gene=g, split=mrow["split"], mode_name=mrow["mode_name"],
                   dist_to_centroid=float(mrow["dist_to_centroid"]), chrom=row["Chrom"], tss=int(row["TSS"]))
        for F in ("CDS", "3UTR"):
            n = int(masks[F].sum())
            rec[f"n_bins_{F}"] = n
            rec[f"enrich_{F}"] = float(w[masks[F] == 1].sum() / (n / NUM_BINS)) if n >= MIN_FEATURE_BINS else np.nan
        # notch: mean attention on PLS + 5'UTR over the mean of up to 8 bins beyond each edge
        p5 = (masks["PLS"] + masks["5UTR"]) > 0
        flank = np.zeros(NUM_BINS, bool)
        idx = np.where(p5)[0]
        if len(idx):
            lo, hi = int(idx.min()), int(idx.max())
            flank[max(0, lo - FLANK_BINS):lo] = True
            flank[hi + 1:min(NUM_BINS, hi + FLANK_BINS + 1)] = True
        fmean = float(w[flank].mean()) if flank.any() else np.nan
        rec["flank_fold"] = fmean * NUM_BINS
        rec["notch"] = float(w[p5].mean() / fmean) if fmean > 0 else np.nan
        i3 = np.where(masks["3UTR"] == 1)[0]
        rec["nearest_3utr_dist_bins"] = int(np.abs(i3 - TSS_BIN).min()) if len(i3) else np.nan
        # signal-to-background: target mean over the median of bins outside all features
        bg = ~np.any([masks[F] == 1 for F in FEATURE_ORDER], axis=0)
        target = {MODES[0]: masks["CDS"] == 1, MODES[1]: masks["3UTR"] == 1}.get(mrow["mode_name"], flank)
        bg_med = float(np.median(w[bg])) if int(bg.sum()) >= MIN_BACKGROUND_BINS else np.nan
        rec["snr"] = float(w[target].mean()) / bg_med if (target.any() and bg_med > 0) else np.nan
        pk = int(np.argmax(w))
        rec["peak_dist_tss"] = abs(pk - TSS_BIN)
        rec["peak_bp"] = (pk - TSS_BIN) * BIN_SIZE
        rec["peak_fold"] = float(w.max() * NUM_BINS)
        rec["peak_feats"] = ",".join(F for F in FEATURE_ORDER if masks[F][pk] == 1)
        for F in ("CDS", "3UTR", "PLS", "5UTR"):
            rec[f"matched_d_{F}"] = float(d_idx.loc[g, f"matched_d_{F}"])
        recs.append(rec)
    return pd.DataFrame(recs)


def _dedup_take(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """First n rows at distinct loci (TSS >= DEDUP_BP apart on the same chromosome)."""
    picked, seen = [], []
    for _, r in df.iterrows():
        if any(r["chrom"] == c and abs(r["tss"] - t) < DEDUP_BP for c, t in seen):
            continue
        picked.append(r)
        seen.append((r["chrom"], r["tss"]))
        if len(picked) == n:
            break
    return pd.DataFrame(picked)


def rank_examples(G: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-mode score (weighted mean of percentile ranks: target-feature d, enrichment or notch,
    closeness to the centroid, signal-to-background); top N_EXAMPLES distinct loci passing the peak filters."""
    ranked, chosen = [], []
    for name in MODES:
        sub = G[G["mode_name"] == name].copy()
        has_peak = lambda F: sub["peak_feats"].str.split(",").apply(lambda fs: F in fs)
        if name == MODES[0]:
            elig = (sub["n_bins_CDS"] >= MIN_FEATURE_BINS) & sub["matched_d_CDS"].notna()
            sub["passes_filters"] = ((sub["peak_fold"] >= MIN_PEAK_FOLD) & has_peak("CDS")
                                     & (sub["peak_dist_tss"] >= MIN_PEAK_DIST_BINS))
            md, en, asc = sub["matched_d_CDS"], sub["enrich_CDS"], True
        elif name == MODES[1]:
            elig = (sub["n_bins_3UTR"] >= MIN_FEATURE_BINS) & sub["matched_d_3UTR"].notna()
            sub["passes_filters"] = ((sub["peak_fold"] >= MIN_PEAK_FOLD) & has_peak("3UTR")
                                     & (sub["peak_dist_tss"] >= MIN_PEAK_DIST_BINS)
                                     & (sub["nearest_3utr_dist_bins"] >= MIN_UTR3_DIST_BINS))
            md, en, asc = sub["matched_d_3UTR"], sub["enrich_3UTR"], True
        else:
            elig = sub["matched_d_PLS"].notna() & sub["matched_d_5UTR"].notna()
            sub["matched_d_P5mean"] = (sub["matched_d_PLS"] + sub["matched_d_5UTR"]) / 2
            sub["passes_filters"] = (sub["peak_fold"] >= MIN_PEAK_FOLD) & (sub["flank_fold"] >= MIN_FLANK_FOLD)
            md, en, asc = sub["matched_d_P5mean"], sub["notch"], False
        sub, md, en = sub[elig].copy(), md[elig], en[elig]
        sw = SCORE_WEIGHTS
        sub["score"] = (sw["matched_d"] * md.rank(pct=True, ascending=asc)
                        + sw["enrichment"] * en.rank(pct=True, ascending=asc)
                        + sw["centroid"] * sub["dist_to_centroid"].rank(pct=True, ascending=False)
                        + sw["snr"] * sub["snr"].rank(pct=True)) / sum(sw.values())
        sub = sub.sort_values("score", ascending=False).reset_index(drop=True)
        sub["mode_rank"] = np.arange(1, len(sub) + 1)
        ranked.append(sub)
        passed = sub[sub["passes_filters"]]
        top = _dedup_take(passed, N_EXAMPLES) if len(passed) >= N_EXAMPLES else pd.DataFrame()
        if len(top) < N_EXAMPLES:
            print(f"  [WARN] {name}: fewer than {N_EXAMPLES} filtered loci; using the unfiltered ranking")
            top = _dedup_take(sub, N_EXAMPLES)
        chosen.append(top[["mode_name", "mode_rank", "gene", "score"]])
    return pd.concat(ranked, ignore_index=True), pd.concat(chosen, ignore_index=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _box(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("black")
        sp.set_linewidth(palette.LW)


def _open(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.minorticks_off()


def _feature_box(ax, long: pd.DataFrame, ycol: str):
    """Per-feature boxes (no outliers) with a dashed d = 0 line."""
    sns.boxplot(data=long, x="feature", y=ycol, hue="feature", order=FEATURE_ORDER, hue_order=FEATURE_ORDER,
                palette=palette.feature_colors(), legend=False, width=0.6, linewidth=palette.LW,
                showfliers=False, ax=ax)
    ax.axhline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.set_xlabel("")


def _long(d: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Per-gene d columns -> long table (feature, d)."""
    cols = {f"{prefix}{f}": f for f in FEATURE_ORDER}
    return d[list(cols)].rename(columns=cols).melt(var_name="feature", value_name="d").dropna()


def _hcbar(fig, x, y, norm, cmap, title):
    cax = pl.axes(fig, x, y, CBAR_W, CBAR_H)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(palette.LW)
    cax.tick_params(length=2, width=palette.LW, pad=1)
    cax.set_title(title, pad=2)
    return cax, cb


def _d_norm(M: np.ndarray) -> Normalize:
    vmax = np.nanpercentile(np.abs(M), 98) or 1.0
    return Normalize(-vmax, vmax)


def _mode_bounds(modes: pd.DataFrame) -> list[int]:
    """Row index where each mode after the first starts."""
    names = modes.sort_values("leaf_order")["mode_name"].to_numpy()
    return list(np.where(names[1:] != names[:-1])[0] + 1)


def _mode_bar(ax, modes: pd.DataFrame, names: bool):
    """Mode colour per row; optionally the short mode names along each segment."""
    rows = modes.sort_values("leaf_order")
    ax.imshow(np.array([to_rgb(MODE_COLORS[m]) for m in rows["mode_name"]]).reshape(-1, 1, 3),
              aspect="auto", origin="upper", interpolation="nearest", rasterized=True)
    for b in _mode_bounds(modes):
        ax.axhline(b - 0.5, color="white", linewidth=0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    _box(ax)
    if not names:
        return
    fig, n = ax.figure, len(rows)
    for name in mode_order(modes):
        idx = np.where(rows["mode_name"].to_numpy() == name)[0]
        bottom = idx.max() + 0.5
        seg_pt = len(idx) / n * ax.get_position().height * fig.get_size_inches()[1] * 72
        label = palette.mode_label(name)
        if TextPath((0, 0), label, size=palette.FS_SMALL).get_extents().width > seg_pt - 2 * AXIS_OFFSET:
            print(f"  [WARN] mode label '{label}' is longer than its bar segment")
        ax.text(0.5, bottom, label, rotation=90, ha="left", va="center", rotation_mode="anchor",
                fontsize=palette.FS_SMALL, zorder=5, clip_on=False,
                transform=mtransforms.offset_copy(
                    mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
                    fig=fig, y=AXIS_OFFSET, units="points"))


def _bar_label(ax, text):
    ax.text(0.5, -0.006, text, transform=ax.transAxes, rotation=90, ha="center", va="top")


def plot_matched_d(d: pd.DataFrame, fig_dir):
    """Distance-matched d by feature (strip above the heatmap)."""
    fig = pl.canvas(HEAT_W + 0.6, STRIP_H + 0.1)
    ax = pl.axes(fig, 0.5, 0.05, HEAT_W, STRIP_H)
    _feature_box(ax, _long(d, "matched_d_"), "d")
    ax.set_xlim(-0.5, len(FEATURE_ORDER) - 0.5)   # column centres of the heatmap
    ax.set_xticks([])
    ax.set_ylim(-6, 6)
    ax.set_yticks([-5, 0, 5])
    ax.set_ylabel("Distance-\nmatched $\\mathit{d}$", labelpad=0.5)
    ax.tick_params(axis="y", pad=1.5)
    _box(ax)
    pl.save(fig, fig_dir, "matched_d")


def plot_mode_profiles(profile_log2: pd.DataFrame, modes: pd.DataFrame, fig_dir):
    """Mean relative attention (log2) per mode over the window (strip above the heatmap)."""
    fig = pl.canvas(HEAT_W + 0.6, STRIP_H + 0.1)
    ax = pl.axes(fig, 0.5, 0.05, HEAT_W, STRIP_H)
    for name in mode_order(modes):
        p = profile_log2[profile_log2["mode_name"] == name]
        ax.plot(p["position_kb"], gaussian_filter1d(p["mean_log2"].to_numpy(), PROFILE_SIGMA, mode="nearest"),
                color=MODE_COLORS[name], linewidth=0.5, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    ax.axvline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.axhline(0, color="#AAAAAA", linewidth=palette.REF_LW, zorder=1)
    ax.set_xlim(p["position_kb"].min(), p["position_kb"].max())
    ax.set_xticks([])
    ax.set_ylim(-2.1, 2.1)
    ax.set_yticks([-2, 0, 2])
    ax.set_ylabel("Mean relative\nattention (log$_2$)", labelpad=0.5)
    ax.tick_params(axis="y", pad=1.5)
    _box(ax)
    pl.save(fig, fig_dir, "mode_profiles")


def plot_attention_modes(d: pd.DataFrame, modes: pd.DataFrame, fig_dir):
    """Mode and gene-length bars and the matched-d heatmap, rows in mode order."""
    rows = modes.sort_values("leaf_order")
    M = d.set_index("gene").loc[rows["gene"], [f"matched_d_{f}" for f in FEATURE_ORDER]].to_numpy()
    norm = _d_norm(d[[f"matched_d_{f}" for f in FEATURE_ORDER]].to_numpy())
    cmap = DIVERGING.copy()
    cmap.set_bad(NA_GREY)
    gl_cmap = GENE_LEN_CMAP.copy()
    gl_cmap.set_bad(NA_GREY)
    gl_norm = Normalize(0.0, GENE_LEN_CAP)

    x0, y0 = 0.30, 0.65                                 # heatmap bottom-left (room for bars and colorbars)
    fig = pl.canvas(x0 + HEAT_W + 0.85, y0 + HEAT_H + 0.05)
    ax_mode = pl.axes(fig, x0 - 0.249, y0, BAR_W, HEAT_H)
    _mode_bar(ax_mode, modes, names=True)
    _bar_label(ax_mode, "mode")
    ax_gene = pl.axes(fig, x0 - 0.137, y0, BAR_W, HEAT_H)
    ax_gene.imshow(np.ma.masked_invalid(rows["gene_body_bins"].to_numpy() * BIN_SIZE / 1000).reshape(-1, 1),
                   aspect="auto", cmap=gl_cmap, norm=gl_norm, origin="upper", rasterized=True)
    ax_gene.set_xticks([])
    ax_gene.set_yticks([])
    _box(ax_gene)
    _bar_label(ax_gene, "gene length")

    ax = pl.axes(fig, x0, y0, HEAT_W, HEAT_H)
    ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, norm=norm, origin="upper", rasterized=True)
    for b in _mode_bounds(modes):
        ax.axhline(b - 0.5, color="white", linewidth=0.3, zorder=4)
    ax.set_xticks(range(len(FEATURE_ORDER)))
    ax.set_xticklabels(FEATURE_ORDER, rotation=90)
    ax.tick_params(axis="x", length=2.5, width=palette.LW, pad=2)
    ax.set_yticks([])
    _box(ax)

    cbar_y = y0 - 0.575 - CBAR_H
    cax, _ = _hcbar(fig, x0, cbar_y, norm, cmap, "Attention preference\n(distance-matched $\\mathit{d}$)")
    for xa, ha, txt in [(0, "center", "less attended"), (1, "right", "more attended")]:
        cax.annotate(txt, xy=(xa, 0), xycoords="axes fraction", xytext=(0, -8), textcoords="offset points",
                     ha=ha, va="top", annotation_clip=False)
    cax, cb = _hcbar(fig, x0 + 0.927, cbar_y, gl_norm, gl_cmap, "Gene length (kb)")
    cb.set_ticks([0, 20, 40, GENE_LEN_CAP])
    cb.set_ticklabels(["0", "20", "40", "≥57"])
    cax.annotate("≥57 extends past window", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -8),
                 textcoords="offset points", ha="center", va="top", annotation_clip=False)
    pl.save(fig, fig_dir, "attention_modes")


def smooth_within_modes(V: np.ndarray, bounds: list[int], k: int = SMOOTH_GENES) -> np.ndarray:
    """Rolling mean over k adjacent rows, never across mode boundaries."""
    out, half = V.copy(), k // 2
    for lo_b, hi_b in zip([0] + bounds, bounds + [len(V)]):
        block = V[lo_b:hi_b]
        n = block.shape[0]
        if n <= 1:
            continue
        csum = np.cumsum(np.vstack([np.zeros((1, block.shape[1])), block]), axis=0)
        for i in range(n):
            a, b = max(0, i - half), min(n, i + half + 1)
            out[lo_b + i] = (csum[b] - csum[a]) / (b - a)
    return out


def _positional_heatmap(ax, V: np.ndarray, norm, bounds):
    half_kb = (NUM_BINS // 2) * BIN_SIZE / 1000
    x_min, x_max = -half_kb, (NUM_BINS // 2 - 1) * BIN_SIZE / 1000
    ax.imshow(V, aspect="auto", cmap=DIVERGING, norm=norm, origin="upper",
              extent=[x_min, x_max, len(V) - 0.5, -0.5], interpolation="nearest", rasterized=True)
    for b in bounds:
        ax.axhline(b - 0.5, color="white", linewidth=0.3, zorder=4)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(len(V) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xlabel("Position from TSS (kb)")
    ax.tick_params(axis="x", length=2.5, width=palette.LW, pad=2)
    _box(ax)


def plot_positional_attention(weights: dict, modes: pd.DataFrame, fig_dir):
    """Relative attention (log2) by position, smoothed over SMOOTH_GENES genes within each mode."""
    bounds = _mode_bounds(modes)
    V = smooth_within_modes(relative_log2(weight_matrix(weights, modes.sort_values("leaf_order")["gene"])), bounds)
    vmax = float(np.nanpercentile(np.abs(V), 99)) or 1.0
    norm = Normalize(-vmax, vmax)
    x0, y0 = 0.10, 0.65
    fig = pl.canvas(x0 + HEAT_W + 0.10, y0 + HEAT_H + 0.05)
    _positional_heatmap(pl.axes(fig, x0, y0, HEAT_W, HEAT_H), V, norm, bounds)
    cw = 1.115
    cax = pl.axes(fig, x0 + (HEAT_W - cw) / 2, y0 - 0.575 - CBAR_H, cw, CBAR_H)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(palette.LW)
    cax.tick_params(length=2, width=palette.LW, pad=1)
    cax.set_title("Attention relative to\ngene median (log$_2$)", pad=2)
    pl.save(fig, fig_dir, "positional_attention")


class _HandlerSquare(HandlerPatch):
    """Square legend swatches centred in the handle box."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        p = patches.Rectangle((xdescent + (width - height) / 2, -ydescent), height, height)
        self.update_prop(p, orig_handle, legend)
        p.set_transform(trans)
        return [p]


def _feature_legend(ax, columnspacing=0.35):
    ax.axis("off")
    colors = palette.feature_colors()
    ax.legend(handles=[patches.Patch(facecolor=colors[f], label=f) for f in FEATURE_ORDER],
              loc="center", ncol=len(FEATURE_ORDER), frameon=False, handler_map={patches.Patch: _HandlerSquare()},
              handlelength=0.8, handleheight=0.8, handletextpad=0.25, columnspacing=columnspacing)


def draw_track(ax_w, ax_f, row, w: np.ndarray, small: bool = False) -> None:
    """Attention as % of the gene's total (step fill) over the output window, features in the lane below.
    Tracks are in genomic orientation: weights are flipped back and the x-axis reversed for '-' genes."""
    tss, strand = row["TSS"], row["Strand"]
    if strand == "-":
        w = w[::-1]
    w_pct = w / w.sum() * 100
    bin_coords = np.linspace(tss - OUTPUT_RADIUS + BIN_SIZE // 2, tss + OUTPUT_RADIUS - BIN_SIZE // 2, NUM_BINS)
    ax_w.fill_between(bin_coords, 0, w_pct, step="mid", color=palette.TRACK_GREY, linewidth=0, zorder=3)
    ax_f.axhline(0.5, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    colors = palette.feature_colors()
    min_w = BIN_SIZE * 4
    for feat in FEATURE_ORDER:
        for s, e in parse_coords(*row[list(FEATURE_MAP[feat])]):
            if e < tss - SEQ_HALF or s > tss + SEQ_HALF:
                continue
            x0 = s if e - s >= min_w else (s + e) / 2 - min_w / 2
            ax_f.add_patch(patches.Rectangle((x0, 0.35), max(e - s, min_w), 0.30, facecolor=colors[feat],
                                             zorder=FEATURE_ZORDER[feat], linewidth=0))
    crop = (tss + OUTPUT_RADIUS, tss - OUTPUT_RADIUS) if strand == "-" else (tss - OUTPUT_RADIUS, tss + OUTPUT_RADIUS)
    ax_w.set_xlim(*crop)
    ax_f.set_xlim(*crop)
    y_top = round((np.floor((float(w_pct.max()) + 0.2) / 0.1 + 1e-9) + 1) * 0.1, 1)   # next 0.1 above peak + 0.2
    ax_w.set_ylim(0, y_top)
    ax_w.set_yticks([0, y_top])
    ax_w.set_yticklabels(["0", f"{y_top:.1f}"])
    ax_w.tick_params(axis="y", length=2 if small else 2.5, width=palette.LW, pad=1.5 if small else 2)
    ax_w.spines["bottom"].set_visible(False)
    ax_w.spines["left"].set_position(("outward", AXIS_OFFSET))
    ax_w.spines["left"].set_bounds(0, y_top)
    ax_f.set_ylim(0, 1)
    ax_f.set_yticks([])
    ax_f.spines["left"].set_visible(False)
    ax_f.spines["bottom"].set_position(("outward", AXIS_OFFSET))
    for ax in (ax_w, ax_f):
        ax.set_xticks([])
        _open(ax)
        for sp in ax.spines.values():
            sp.set_linewidth(palette.LW)


def plot_example_tracks(weights: dict, ann: pd.DataFrame, modes: pd.DataFrame, genes: list[str], fig_dir):
    """Attention tracks of one example gene per mode."""
    mode_of = modes.set_index("gene")["mode_name"]
    x0, y_legend = 0.32, 0.30
    y_top = y_legend + 0.35 + len(genes) * TRACK_PITCH
    fig = pl.canvas(x0 + TRACK_W + 0.05, y_top + 0.05)
    for i, g in enumerate(genes):
        row = ann.loc[g]
        sig_top = y_top - i * TRACK_PITCH
        ax_w = pl.axes(fig, x0, sig_top - TRACK_SIG_H, TRACK_W, TRACK_SIG_H)
        ax_f = pl.axes(fig, x0, sig_top - TRACK_SIG_H - TRACK_GAP - TRACK_STRIP_H, TRACK_W, TRACK_STRIP_H)
        draw_track(ax_w, ax_f, row, weights[g].astype(float))
        ax_w.set_ylabel("Attention (%)")
        dy = -(AXIS_OFFSET + 3)
        tss = row["TSS"]
        ax_f.annotate(f"{row['Chrom']}:{tss - OUTPUT_RADIUS:,}-{tss + OUTPUT_RADIUS:,} ({2 * OUTPUT_RADIUS / 1e3:,.0f} kb)",
                      xy=(0, 0), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                      ha="left", va="top", annotation_clip=False)
        ax_f.annotate(f"$\\mathit{{{g}}}$ ({row['Strand']}) - {palette.mode_label(mode_of.get(g, 'n/a'))}",
                      xy=(1, 0), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                      ha="right", va="top", annotation_clip=False)
    _feature_legend(pl.axes(fig, x0, y_legend - 0.13, TRACK_W, 0.26))
    pl.save(fig, fig_dir, "example_tracks")


def plot_raw_vs_matched_d(d: pd.DataFrame, fig_dir):
    """Raw (whole-window) vs distance-matched d by feature."""
    fig = pl.canvas(6.0, 1.95)
    for x, prefix, ylabel in [(0.45, "raw_d_", "Cohen's $\\mathit{d}$ (raw weights)"),
                              (3.45, "matched_d_", "Distance-matched $\\mathit{d}$")]:
        ax = pl.axes(fig, x, 0.42, 2.40, 1.40)
        _feature_box(ax, _long(d, prefix), "d")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=90)
        _open(ax)
    pl.save(fig, fig_dir, "raw_vs_matched_d")


def plot_matching_sensitivity(d: pd.DataFrame, sens: pd.DataFrame, fig_dir):
    """Matched d under other strata (left) and PLS d by distance from the TSS (right)."""
    strata = pd.concat([
        _long(d, "matched_d_").assign(setting=STRATA_LABELS["s8"]),
        _long(sens, "s4_").assign(setting=STRATA_LABELS["s4"]),
        _long(sens, "s8tss_").assign(setting=STRATA_LABELS["s8tss"]),
    ], ignore_index=True)
    pls = pd.concat([sens[f"pls_{k}"].dropna().to_frame("d").assign(group=lbl) for k, lbl in PLS_GROUPS.items()])

    fig = pl.canvas(6.0, 2.05)
    ax = pl.axes(fig, 0.45, 0.42, 3.35, 1.25)
    sns.boxplot(data=strata, x="feature", y="d", hue="setting", order=FEATURE_ORDER,
                hue_order=list(STRATA_LABELS.values()), palette=STRATA_GREYS, width=0.80, gap=0.2,
                linewidth=palette.LW, showfliers=False, ax=ax)
    ax.axhline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=0)
    ax.set_xlabel("")
    ax.set_ylabel("Distance-matched $\\mathit{d}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, handlelength=0.8,
              handleheight=0.8, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    _open(ax)
    ax = pl.axes(fig, 4.40, 0.42, 1.45, 1.25)
    sns.boxplot(data=pls, x="group", y="d", order=list(PLS_GROUPS.values()), color=palette.feature_colors()["PLS"],
                width=0.6, linewidth=palette.LW, showfliers=False, ax=ax)
    ax.axhline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=0)
    ax.set_xlabel("PLS distance from TSS")
    ax.set_ylabel("Distance-matched $\\mathit{d}$ (PLS)")
    _open(ax)
    pl.save(fig, fig_dir, "matching_sensitivity")


def plot_positional_unsmoothed(weights: dict, modes: pd.DataFrame, profile_fold: pd.DataFrame, fig_dir):
    """Unsmoothed positional attention (left) and per-mode fold over uniform, +-10 kb (right)."""
    bounds = _mode_bounds(modes)
    V = relative_log2(weight_matrix(weights, modes.sort_values("leaf_order")["gene"]))
    norm = _d_norm(V)
    fig = pl.canvas(6.0, 3.55)
    ax = pl.axes(fig, 0.12, 0.50, 0.10, 2.95)
    _mode_bar(ax, modes, names=False)
    ax.set_ylabel("Genes (mode order)", labelpad=1.5)
    _positional_heatmap(pl.axes(fig, 0.28, 0.50, 2.95, 2.95), V, norm, bounds)

    ax = pl.axes(fig, 3.95, 1.90, 1.95, 1.55)
    for name in mode_order(modes):
        p = profile_fold[profile_fold["mode_name"] == name]
        ax.fill_between(p["position_kb"], p["ci_lo"], p["ci_hi"], color=MODE_COLORS[name], alpha=0.25, linewidth=0)
        ax.plot(p["position_kb"], p["mean_fold"], color=MODE_COLORS[name], linewidth=0.5)
    ax.axhline(1.0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.axvline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.set_xlim(-ZOOM_KB, ZOOM_KB)
    ax.set_xlabel("Position from TSS (kb)")
    ax.set_ylabel("Mean attention\n(fold over uniform)")
    _open(ax)

    cax = pl.axes(fig, 4.27, 1.02, 1.30, 0.06)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(palette.LW)
    cax.tick_params(length=2, width=palette.LW, pad=1)
    cax.set_title("Attention relative to\ngene median (log$_2$)", pad=2)
    lg = pl.axes(fig, 3.95, 0.12, 1.95, 0.55)
    lg.axis("off")
    lg.legend(handles=[patches.Patch(facecolor=MODE_COLORS[m], label=palette.mode_label(m)) for m in mode_order(modes)],
              loc="center left", frameon=False, handlelength=0.8, handleheight=0.8, handletextpad=0.4, labelspacing=0.3)
    pl.save(fig, fig_dir, "positional_unsmoothed")


def plot_tss_dip(tss: pd.DataFrame, fig_dir):
    """Mean fold-over-uniform attention around the TSS (bootstrap 95% CI)."""
    fig = pl.canvas(6.0, 1.75)
    ax = pl.axes(fig, (6.0 - 2.30) / 2 + 0.20, 0.42, 2.30, 1.25)
    ax.fill_between(tss["bin"], tss["ci_lo"], tss["ci_hi"], color=palette.PASTL, alpha=0.25, linewidth=0)
    ax.plot(tss["bin"], tss["mean_fold"], color=palette.PASTL, linewidth=0.5)
    ax.axhline(1.0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.axvline(0, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.set_xlim(tss["bin"].min(), tss["bin"].max())
    ax.set_xlabel("Bins from TSS (128 bp)")
    ax.set_ylabel("Mean attention\n(fold over uniform)")
    _open(ax)
    pl.save(fig, fig_dir, "tss_dip")


def plot_mode_examples(weights: dict, ann: pd.DataFrame, examples: pd.DataFrame, fig_dir):
    """Tracks of the top-ranked genes, one column per mode."""
    col_x, track_w = [0.42, 2.42, 4.42], 1.48
    sig_h, gap, strip_h, pitch, top, leg_h = 0.32, 0.03, 0.10, 0.80, 0.24, 0.32
    H = top + N_EXAMPLES * pitch + leg_h
    fig = pl.canvas(6.0, H)
    for ci, name in enumerate(MODES):
        x0 = col_x[ci]
        fig.text((x0 + track_w / 2) / 6.0, (H - 0.06) / H, palette.mode_label(name), ha="center", va="top",
                 fontsize=palette.FS_LABEL)
        for ri, g in enumerate(examples.loc[examples["mode_name"] == name, "gene"]):
            row = ann.loc[g]
            sig_top = H - top - ri * pitch - 0.12
            ax_w = pl.axes(fig, x0, sig_top - sig_h, track_w, sig_h)
            ax_f = pl.axes(fig, x0, sig_top - sig_h - gap - strip_h, track_w, strip_h)
            draw_track(ax_w, ax_f, row, weights[g].astype(float), small=True)
            if ci == 0:
                ax_w.set_ylabel("Attention (%)", labelpad=1)
            ax_w.annotate(f"$\\mathit{{{g}}}$ ({row['Strand']})", xy=(0, 1), xycoords="axes fraction",
                          xytext=(0, 1), textcoords="offset points", ha="left", va="bottom", annotation_clip=False)
            ax_f.annotate(f"{row['Chrom']}:{row['TSS'] - OUTPUT_RADIUS:,}-{row['TSS'] + OUTPUT_RADIUS:,}",
                          xy=(0, 0), xycoords="axes fraction", xytext=(0, -(AXIS_OFFSET + 2)),
                          textcoords="offset points", ha="left", va="top", annotation_clip=False)
    _feature_legend(pl.axes(fig, col_x[0], 0.02, col_x[-1] + track_w - col_x[0], leg_h - 0.06), columnspacing=0.8)
    pl.save(fig, fig_dir, "mode_examples")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _print_table(title: str, df: pd.DataFrame):
    print(f"\n{title}")
    print("  " + df.to_string(index=False, float_format=lambda v: f"{v:.3g}").replace("\n", "\n  "))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="out/analysis/attention/tables/spatial_weights.pkl",
                        help="Attention weights from extract_attention.py (default: %(default)s)")
    parser.add_argument("--annotation", default="out/analysis/attention/tables/feature_annotation.tsv",
                        help="Feature annotation from extract_attention.py (default: %(default)s)")
    parser.add_argument("--sequences_bed", default="data/sequences_protein.bed",
                        help="Gene windows with exon coordinates and split (default: %(default)s)")
    parser.add_argument("--example_genes", nargs="+", default=EXAMPLE_GENES,
                        help="Genes for the example tracks (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/attention",
                        help="Output directory; tables/ and figures/ created inside (default: %(default)s)")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from the saved tables")
    args = parser.parse_args()

    palette.use_style()
    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    weights, ann, bed = load_inputs(args.weights, args.annotation, args.sequences_bed)
    print(f"Loaded {len(weights):,} weight vectors, {len(ann):,} annotated genes")

    def _write(df, name):
        df.to_csv(tab_dir / name, sep="\t", index=False)

    if not args.plot_only:
        rng = np.random.default_rng(SEED)
        d, sens = effect_sizes(weights, ann, bed)
        print(f"Effect sizes for {len(d):,} genes")
        tests = feature_tests(d)
        strata, pls = sensitivity_summary(d, sens)
        tss = tss_profile(weights, d["gene"], rng)
        modes, clustering, mode_summary = cluster_modes(d, rng)
        profile_log2, profile_fold = mode_profiles(weights, modes, rng)
        ranking, examples = rank_examples(example_metrics(weights, ann, modes, d))
        for df, name in [(d, "attention_feature_d.tsv"), (tests, "feature_tests.tsv"),
                         (sens, "sensitivity_d.tsv"), (strata, "sensitivity_strata.tsv"),
                         (pls, "sensitivity_pls.tsv"), (tss, "tss_profile.tsv"),
                         (modes, "attention_modes.tsv"), (clustering, "clustering.tsv"),
                         (mode_summary, "mode_summary.tsv"), (profile_log2, "mode_profile_log2.tsv"),
                         (profile_fold, "mode_profile_fold.tsv"), (ranking, "example_gene_ranking.tsv"),
                         (examples, "example_genes.tsv")]:
            _write(df, name)
        _print_table("Matched d by feature (Wilcoxon vs 0, BH) and paired vs intron:", tests)
        _print_table("Stratum sensitivity (median matched d):", strata)
        _print_table("PLS matched d by distance from the TSS:", pls)
        _print_table("Clustering (Ward; silhouette per k, bootstrap ARI for the chosen k):", clustering)
        _print_table("Attention modes (median matched d):", mode_summary)
        down, up = tss[tss["bin"] > 0], tss[tss["bin"] < 0]
        print(f"\nTSS profile: TSS bin {tss.loc[tss['bin'] == 0, 'mean_fold'].iloc[0]:.2f}-fold; "
              f"peak downstream {down['mean_fold'].max():.2f}-fold at +{down.loc[down['mean_fold'].idxmax(), 'bin']} bins, "
              f"upstream {up['mean_fold'].max():.2f}-fold at {up.loc[up['mean_fold'].idxmax(), 'bin']} bins")
        _print_table("Example genes (top 5 per mode):", examples)
        ranks = ranking[ranking["gene"].isin(args.example_genes)][["gene", "mode_name", "mode_rank", "passes_filters"]]
        _print_table("Example genes in the within-mode ranking:", ranks)

    read = lambda name: pd.read_csv(tab_dir / name, sep="\t")
    d, sens, modes = read("attention_feature_d.tsv"), read("sensitivity_d.tsv"), read("attention_modes.tsv")
    plot_matched_d(d, fig_dir)
    plot_mode_profiles(read("mode_profile_log2.tsv"), modes, fig_dir)
    plot_attention_modes(d, modes, fig_dir)
    plot_positional_attention(weights, modes, fig_dir)
    plot_example_tracks(weights, ann, modes, args.example_genes, fig_dir)
    plot_raw_vs_matched_d(d, fig_dir)
    plot_matching_sensitivity(d, sens, fig_dir)
    plot_positional_unsmoothed(weights, modes, read("mode_profile_fold.tsv"), fig_dir)
    plot_tss_dip(read("tss_profile.tsv"), fig_dir)
    plot_mode_examples(weights, ann, read("example_genes.tsv"), fig_dir)
    print(f"\nSaved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
