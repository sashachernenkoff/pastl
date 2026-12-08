r"""
Compare PASTL and base Enformer mutational sensitivity from the ISM scores.

Effects are |ALT - REF| in SDs of each model's reference predictions. Compares
the per-gene mean effect by region (TSS +-2 kb, 5'UTR, CDS, 3'UTR) and at
sense-strand 3'UTR motif sites (paired Wilcoxon, BH), and the share of dominant
positions that are PASTL-dominant (gene-bootstrap CIs), then checks the gains
against gene selection and target magnitude.

Usage:
  python analysis/ism/ism.py \
      --scores_dir out/analysis/ism/scores \
      --priority_genes out/analysis/ism/priority_genes.tsv \
      --motif_dir out/analysis/ism/motifs \
      --output_dir out/analysis/ism

  Add --plot_only to redraw the figures from the saved tables.
"""
import argparse
import sys
from pathlib import Path

import h5py
import logomaker
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import statsmodels.formula.api as smf
from scipy.stats import binomtest, gaussian_kde, kruskal, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import plotting as pl
from analysis.shared import stats

MODELS       = ["enf", "pastl"]
MODEL_LABEL  = {"pastl": "PASTL", "enf": "Enformer"}
MODEL_COLORS = {"pastl": palette.PASTL, "enf": palette.ENFORMER}

REGION_ORDER  = ["tss", "utr5", "cds", "utr3"]
REGION_LABEL  = {"tss": "TSS ±2 kb", "utr5": "5'UTR", "cds": "CDS", "utr3": "3'UTR"}
_FEATURE_COLORS = palette.feature_colors()   # TSS +-2 kb takes the PLS colour
REGION_COLORS = {"tss": _FEATURE_COLORS["PLS"], "utr5": _FEATURE_COLORS["5UTR"],
                 "cds": _FEATURE_COLORS["CDS"], "utr3": _FEATURE_COLORS["3UTR"]}
MOTIF_ORDER   = ["RBP_fimo", "miRNA_targetscan", "polyA_signal"]
MOTIF_GROUPS  = MOTIF_ORDER + ["none"]        # none: 3'UTR positions inside no motif
MOTIF_LABEL   = {"RBP_fimo": "RBP", "miRNA_targetscan": "miRNA", "polyA_signal": "PAS", "none": "No motif"}

MIN_REGION_POS = 30       # scored positions for a per-gene region statistic
MIN_SITE_POS   = 6        # bases inside the sites of a motif class for a per-gene site statistic
DIFF_TAIL      = 0.025    # |PASTL - Enformer effect| (SD of predictions) of a dominant substitution
N_BOOT         = 10_000   # gene resamples for the dominant-share CIs
SEED           = 0

# Example loci: gene -> (start, end) in bp from the TSS, 5'->3'
LOCUS_WINDOWS = {"LYPD3": (4570, 4820), "CELF1": (22550, 22800)}
# Locus callouts: gene -> [(motifs, label position)]; motifs are (label, start, end) in bp from the TSS,
# inclusive; the label is right-aligned at (bp, height in logo y-axis tops) and joined to the top of its box
LOCUS_CALLOUTS = {
    "LYPD3": [
        ([("miRNA miR-28-5p and miR-708-5p", 4723, 4729)],              (4716, 1.05)),
        ([("RBP HNRNPA1", 4734, 4743)],                                 (4729, 1.45)),
        ([("PolyA signal", 4793, 4798), ("RBP ELAVL1/4", 4800, 4811)],  (4788, 1.05)),
    ],
    "CELF1": [([("RBP SSB/La", 22726, 22734)], (22719, 1.15))],
}
BASE_COLORS = {"A": "#2ca02c", "C": "#1f77b4", "G": "#ff7f0e", "T": "#d62728"}
COMP        = {"A": "T", "C": "G", "G": "C", "T": "A"}
MOTIF_ALPHA = 0.4
OTHER_GREY  = "#C8C8C8"
DOT_S, DOT_LW = 1.2 ** 2, 0.2
AXIS_OFFSET = 1.5

# Panel sizes (inches)
SC_SIZE, SC_GAP = 0.80, 0.115                 # one square per group, 2 x 2
SC_BLOCK = 2 * SC_SIZE + SC_GAP
TRACK_W, TRACK_H = 6.29, 1.15                 # locus tracks

S9_SET_COLORS  = {"improved": "#7A7A7A", "control": "#D3D3D3"}
S9_SET_LABEL   = {"improved": "Improved genes", "control": "Control genes"}
S9_TERC_COLORS = {"low": "#EDEDED", "mid": "#B4B4B4", "high": "#6E6E6E"}
S9_TERC_LABEL  = {"low": "Low |target|", "mid": "Mid |target|", "high": "High |target|"}


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def _decode(arr) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in arr])


def _rel(position, tss, strand):
    """bp from the TSS, 5'->3'."""
    return (position - tss) if strand == "+" else (tss - position)


def load_scores(scores_dir) -> tuple[pd.DataFrame, dict]:
    """ISM scores (|delta|), one row per (position, alt, region), and per-gene metadata."""
    frames, gene_meta = [], {}
    for h5_path in sorted(Path(scores_dir).glob("*.h5")):
        with h5py.File(h5_path, "r") as f:
            symbol = str(f.attrs["symbol"])
            gene_meta[symbol] = {"tss": int(f.attrs["tss"]), "strand": str(f.attrs["strand"]),
                                 "chrom": str(f.attrs["chrom"]),
                                 "ref_pastl": float(f.attrs["ref_pastl"]), "ref_enf": float(f.attrs["ref_enformer"])}
            frames.append(pd.DataFrame({
                "symbol":   symbol,
                "position": f["position"][:].astype(np.int64),
                "ref":      _decode(f["ref_base"][:]),
                "alt":      _decode(f["alt_base"][:]),
                "region":   _decode(f["region_type"][:]),
                "pastl":    np.abs(f["pastl_delta"][:]).astype(np.float64),
                "enf":      np.abs(f["enformer_delta"][:]).astype(np.float64),
            }))
    ism = pd.concat(frames, ignore_index=True)
    return ism[ism["region"].isin(REGION_ORDER)].reset_index(drop=True), gene_meta


def scale_scores(ism: pd.DataFrame, gene_meta: dict) -> dict:
    """Divide each model's scores by the SD of its reference predictions; add s_diff = PASTL - Enformer."""
    pred_sd = {m: float(np.std([meta[f"ref_{m}"] for meta in gene_meta.values()], ddof=1)) for m in MODELS}
    for m in MODELS:
        ism[f"{m}_s"] = ism[m] / pred_sd[m]
    ism["s_diff"] = ism["pastl_s"] - ism["enf_s"]
    return pred_sd


# ---------------------------------------------------------------------------
# Effects by region and at motif sites
# ---------------------------------------------------------------------------
def regional_effects(ism: pd.DataFrame, pred_sd: dict, group_of: dict) -> pd.DataFrame:
    """Per-gene mean effect per substitution by region (genes with >= MIN_REGION_POS positions)."""
    reg_mean = ism.groupby(["symbol", "region"])[MODELS].mean().unstack("region")
    reg_n = ism.groupby(["symbol", "region"])["position"].nunique().unstack("region")
    rows = []
    for r in [r for r in REGION_ORDER if (ism["region"] == r).any()]:
        ok = reg_n[r] >= MIN_REGION_POS
        rows.append(pd.DataFrame({"symbol": reg_n.index[ok], "region": r,
                                  **{m: (reg_mean[(m, r)] / pred_sd[m])[ok].values for m in MODELS}}))
    eff = pd.concat(rows, ignore_index=True)
    eff["group"] = eff["symbol"].map(group_of)
    eff["log2_pastl_over_enf"] = np.log2(eff["pastl"] / eff["enf"])
    return eff


def motif_positions(ism: pd.DataFrame, motif_pos: pd.DataFrame, motif_sites: pd.DataFrame) -> pd.DataFrame:
    """Per scanned 3'UTR position: mean score of its substitutions, dominance, and whether it lies inside
    a sense-strand site of each motif class."""
    sites = motif_sites[motif_sites["orientation"] == "sense"]
    by_pos = (ism[ism["region"] == "utr3"].groupby(["symbol", "position"])
              .agg(pastl=("pastl", "mean"), enf=("enf", "mean"), d_max=("s_diff", "max"), d_min=("s_diff", "min")))
    pos = (motif_pos[motif_pos["region_type"] == "utr3"].join(by_pos, on=["symbol", "position"], how="inner")
           .sort_values(["symbol", "position"]).reset_index(drop=True))
    pos["pastl_dom"] = pos["d_max"] >= DIFF_TAIL
    pos["enf_dom"] = pos["d_min"] <= -DIFF_TAIL
    gene_pos = {g: (d.index[0], d["position"].to_numpy()) for g, d in pos.groupby("symbol")}
    for mt in MOTIF_ORDER:
        hit = np.zeros(len(pos), dtype=bool)
        for g, hs, he in sites.loc[sites["motif_type"] == mt, ["symbol", "start", "end"]].itertuples(index=False):
            if g in gene_pos:
                first, pos_g = gene_pos[g]
                lo, hi = np.searchsorted(pos_g, [hs, he])
                hit[first + lo:first + hi] = True
        pos[mt] = hit
    pos["none"] = ~pos[MOTIF_ORDER].any(axis=1)
    return pos


def motif_effects(pos: pd.DataFrame, pred_sd: dict, group_of: dict) -> pd.DataFrame:
    """Per-gene mean effect per substitution inside each motif class (genes with >= MIN_SITE_POS site bases)."""
    rows = []
    for mt in MOTIF_ORDER:
        g = pos[pos[mt]].groupby("symbol").agg(n_site_bp=("position", "size"), **{m: (m, "mean") for m in MODELS})
        g = g[g["n_site_bp"] >= MIN_SITE_POS]
        for m in MODELS:
            g[m] = g[m] / pred_sd[m]
        rows.append(g.reset_index().assign(motif_type=mt))
    eff = pd.concat(rows, ignore_index=True)
    eff["group"] = eff["symbol"].map(group_of)
    eff["log2_pastl_over_enf"] = np.log2(eff["pastl"] / eff["enf"])
    return eff


def paired_stats(wide: pd.DataFrame, key: str, order: list[str]) -> pd.DataFrame:
    """Per group: medians, fold, share of genes with PASTL > Enformer, paired Wilcoxon; improved vs control."""
    rows = []
    for r in order:
        w = wide[wide[key] == r]
        lr = w["log2_pastl_over_enf"]
        imp, ctl = lr[w["group"] == "improved"], lr[w["group"] == "control"]
        rows.append({
            key: r, "n_genes": len(w),
            "median_enformer": w["enf"].median(), "median_pastl": w["pastl"].median(),
            "median_fold_pastl_over_enf": 2 ** lr.median(),
            "frac_genes_pastl_higher": (lr > 0).mean(),
            "p_paired_wilcoxon": wilcoxon(w["pastl"], w["enf"]).pvalue,
            "n_improved": len(imp), "median_fold_improved": 2 ** imp.median(),
            "n_control": len(ctl), "median_fold_control": 2 ** ctl.median(),
            "p_improved_vs_control_mwu": mannwhitneyu(imp, ctl).pvalue,
        })
    return pd.DataFrame(rows)


def region_motif_bh(stats_reg: pd.DataFrame, stats_mot: pd.DataFrame) -> None:
    """BH across the paired Wilcoxon tests of the 4 regions and the 3 motif classes (in place)."""
    q = stats.bh(np.r_[stats_reg["p_paired_wilcoxon"], stats_mot["p_paired_wilcoxon"]])
    stats_reg["p_bh"], stats_mot["p_bh"] = q[:len(stats_reg)], q[len(stats_reg):]


# ---------------------------------------------------------------------------
# Dominant positions
# ---------------------------------------------------------------------------
def region_positions(ism: pd.DataFrame) -> pd.DataFrame:
    """Per position and region: whether any substitution is PASTL- or Enformer-dominant."""
    pos = (ism.groupby(["symbol", "region", "position"])
           .agg(d_max=("s_diff", "max"), d_min=("s_diff", "min")).reset_index())
    pos["pastl_dom"] = pos["d_max"] >= DIFF_TAIL
    pos["enf_dom"] = pos["d_min"] <= -DIFF_TAIL
    return pos


def dominant_share(pos: pd.DataFrame, masks: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of dominant positions that are PASTL-dominant per group, with gene-bootstrap CIs.

    A position dominant for both models (different substitutions) counts on both sides. Returns the
    table and the bootstrap shares (%) per group.
    """
    genes = sorted(pos["symbol"].unique())
    boot = np.random.default_rng(SEED).multinomial(len(genes), np.full(len(genes), 1 / len(genes)), size=N_BOOT)
    rows, boots = [], []
    for grp, mask in masks.items():
        by_gene = (pos[mask].groupby("symbol")
                   .agg(n=("position", "size"), pastl=("pastl_dom", "sum"), enf=("enf_dom", "sum"))
                   .reindex(genes, fill_value=0))
        n_b = boot @ by_gene["n"].to_numpy()
        more_pastl = int((by_gene["pastl"] > by_gene["enf"]).sum())
        more_enf = int((by_gene["enf"] > by_gene["pastl"]).sum())
        row = {"group": grp, "n_positions": int(by_gene["n"].sum()), "n_genes": int((by_gene["n"] > 0).sum()),
               "n_dominant": int((pos.loc[mask, "pastl_dom"] | pos.loc[mask, "enf_dom"]).sum())}
        for m in MODELS:
            frac_b = (boot @ by_gene[m].to_numpy()) / n_b
            row.update({f"n_{m}_dominant": int(by_gene[m].sum()),
                        f"frac_{m}_dominant": by_gene[m].sum() / by_gene["n"].sum(),
                        f"frac_{m}_ci_low": np.percentile(frac_b, 2.5), f"frac_{m}_ci_high": np.percentile(frac_b, 97.5)})
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_b = (boot @ by_gene["pastl"].to_numpy()) / (boot @ by_gene["enf"].to_numpy())
            share_b = ratio_b / (1 + ratio_b)
        share_b = np.where(np.isinf(ratio_b), 1.0, share_b)[~np.isnan(ratio_b)]
        boots.append(pd.DataFrame({"group": grp, "pastl_share_pct": 100 * share_b}))
        row.update({"pastl_to_enformer_ratio": by_gene["pastl"].sum() / by_gene["enf"].sum(),
                    "ratio_ci_low": np.percentile(ratio_b[np.isfinite(ratio_b)], 2.5),
                    "ratio_ci_high": np.percentile(ratio_b[np.isfinite(ratio_b)], 97.5),
                    "pastl_share_of_dominant": by_gene["pastl"].sum() / (by_gene["pastl"].sum() + by_gene["enf"].sum()),
                    "share_ci_low": np.percentile(share_b, 2.5), "share_ci_high": np.percentile(share_b, 97.5),
                    "genes_more_pastl": more_pastl, "genes_more_enformer": more_enf,
                    "p_sign_test": binomtest(more_pastl, more_pastl + more_enf).pvalue})
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(boots, ignore_index=True)


# ---------------------------------------------------------------------------
# Gene selection and target magnitude
# ---------------------------------------------------------------------------
def gain_table(eff: pd.DataFrame, priority: pd.DataFrame) -> pd.DataFrame:
    """Genes x (model_region effects), target magnitude and gene set."""
    w = eff.pivot(index="symbol", columns="region", values=MODELS)
    w.columns = [f"{m}_{r}" for m, r in w.columns]
    p = priority.set_index("symbol")
    w["abs_true"] = p["true_label"].abs()
    w["group"] = p["group"]
    return w


def gains(w: pd.DataFrame) -> dict:
    """log2 PASTL/Enformer gain per region, in prediction-SD units ('sd') and relative to the TSS window ('tss')."""
    regions = [r for r in REGION_ORDER if f"pastl_{r}" in w]
    g = {("sd", r): np.log2(w[f"pastl_{r}"] / w[f"enf_{r}"]) for r in regions}
    for r in regions:
        if r != "tss":
            g[("tss", r)] = g[("sd", r)] - g[("sd", "tss")]
    return g


def target_magnitude_checks(w: pd.DataFrame) -> pd.DataFrame:
    """3'UTR and CDS gains across target-magnitude terciles (Kruskal-Wallis), Spearman, and OLS (HC3)
    of gain on target magnitude with gene set as a covariate."""
    g, rows = gains(w), []
    for r in ("utr3", "cds"):
        for unit, key in (("prediction SD", "sd"), ("relative to TSS", "tss")):
            d = w.assign(gain=g[(key, r)]).dropna(subset=["gain", "abs_true"])
            d["tercile"] = pd.qcut(d["abs_true"], 3, labels=["low", "mid", "high"])
            terc = d.groupby("tercile", observed=True)["gain"]
            rho, p_sp = spearmanr(d["abs_true"], d["gain"])
            fit = smf.ols("gain ~ abs_true + C(group)", data=d).fit(cov_type="HC3")
            rows.append({"region": REGION_LABEL[r], "unit": unit, "n": len(d), "fold_all": 2 ** d["gain"].median(),
                         **{f"fold_{t}": 2 ** v.median() for t, v in terc},
                         **{f"n_{t}": len(v) for t, v in terc},
                         "p_kruskal": kruskal(*[v.values for _, v in terc]).pvalue,
                         "spearman_rho": rho, "p_spearman": p_sp,
                         "beta_abs_adj_group": fit.params["abs_true"], "p_abs_adj_group": fit.pvalues["abs_true"]})
    return pd.DataFrame(rows)


def report_gene_selection(eff: pd.DataFrame, mot: pd.DataFrame, w: pd.DataFrame):
    """Print the gene-selection checks: target magnitude by gene set, TSS-relative gains by gene set,
    and the region and motif tests in the control genes alone."""
    imp, ctl = (w.loc[w["group"] == g, "abs_true"].dropna() for g in ("improved", "control"))
    print(f"\nTarget magnitude by gene set: improved median {imp.median():.3f} (n = {len(imp)}), "
          f"control {ctl.median():.3f} (n = {len(ctl)}), Mann-Whitney P = {mannwhitneyu(imp, ctl).pvalue:.2g}")
    lr = eff.pivot(index="symbol", columns="region", values="log2_pastl_over_enf")
    grp = w["group"]
    vs_tss = [r for r in REGION_ORDER if r in lr and r != "tss"]
    print("PASTL/Enformer ratio relative to the gene's TSS ±2 kb ratio, improved vs control:")
    for r in vs_tss:
        rel = (lr[r] - lr["tss"]).dropna()
        a, b = (rel[grp.reindex(rel.index) == g] for g in ("improved", "control"))
        print(f"  {REGION_LABEL[r]:<9} improved {2 ** a.median():.2f} (n = {len(a)}) vs control "
              f"{2 ** b.median():.2f} (n = {len(b)}), Mann-Whitney P = {mannwhitneyu(a, b).pvalue:.2g}")
    print("Control genes alone (paired Wilcoxon, PASTL vs Enformer):")
    for wide, key, order, labels in ((eff, "region", REGION_ORDER, REGION_LABEL), (mot, "motif_type", MOTIF_ORDER, MOTIF_LABEL)):
        for r in order:
            c = wide[(wide[key] == r) & (wide["group"] == "control")]
            if len(c):
                print(f"  {labels[r]:<9} n={len(c):>3}  fold {2 ** c['log2_pastl_over_enf'].median():.2f}  PASTL higher in "
                      f"{(c['log2_pastl_over_enf'] > 0).mean():.0%}  P = {wilcoxon(c['pastl'], c['enf']).pvalue:.2g}")
    print("Control genes alone, relative to the gene's TSS ±2 kb ratio (Wilcoxon signed-rank):")
    for r in vs_tss:
        rel = (lr[r] - lr["tss"])[grp.reindex(lr.index) == "control"].dropna()
        print(f"  {REGION_LABEL[r]:<9} n={len(rel):>3}  fold {2 ** rel.median():.2f}  P = {wilcoxon(rel).pvalue:.2g}")


# ---------------------------------------------------------------------------
# Loci
# ---------------------------------------------------------------------------
def dominant_motif_hits(ism: pd.DataFrame, motif_pos: pd.DataFrame, motif_sites: pd.DataFrame) -> pd.DataFrame:
    """One row per (PASTL-dominant 3'UTR substitution, sense-strand motif site containing its position)."""
    dom = (ism.loc[(ism["region"] == "utr3") & (ism["s_diff"] >= DIFF_TAIL), ["symbol", "position", "ref", "alt", "s_diff"]]
           .merge(motif_pos[["symbol", "position"]], on=["symbol", "position"]))
    dom_pos = {g: np.unique(d["position"].to_numpy()) for g, d in dom.groupby("symbol")}
    sites = motif_sites[motif_sites["orientation"] == "sense"]
    pairs = []
    for g, mt, name, hs, he in sites[["symbol", "motif_type", "motif_name", "start", "end"]].itertuples(index=False):
        if g in dom_pos:
            lo, hi = np.searchsorted(dom_pos[g], [hs, he])
            pairs += [(g, int(q), mt, name) for q in dom_pos[g][lo:hi]]
    hits = (pd.DataFrame(pairs, columns=["symbol", "position", "motif_type", "motif_name"]).drop_duplicates()
            .merge(dom, on=["symbol", "position"])
            .rename(columns={"position": "start", "ref": "ref_base", "alt": "alt_base"})
            .sort_values(["symbol", "start", "alt_base", "motif_type", "motif_name"]).reset_index(drop=True))
    hits["s_diff"] = hits["s_diff"].round(4)
    return hits


def locus_data(ism, gene_meta, hits, rbp_name) -> dict:
    """Per locus: substitutions in the window (5'->3', transcript-strand bases), reference-base logo and motif hits."""
    out = {}
    for symbol, (x0, x1) in LOCUS_WINDOWS.items():
        tss, strand = gene_meta[symbol]["tss"], gene_meta[symbol]["strand"]
        g = ism[ism["symbol"] == symbol].drop_duplicates(["position", "alt"]).copy()
        g["rel"] = _rel(g["position"].values, tss, strand)
        g = g[(g["rel"] >= x0) & (g["rel"] <= x1)].sort_values("rel")
        if strand == "-":
            g["ref"] = g["ref"].map(COMP)
            g["alt"] = g["alt"].map(COMP)
        by_pos = g.groupby("rel").agg(pastl_s=("pastl_s", "mean"), ref=("ref", "first"))
        logo = pd.DataFrame(0.0, index=by_pos.index.astype(int), columns=list("ACGT"))
        for p, row in by_pos.iterrows():
            logo.loc[int(p), row["ref"]] = max(row["pastl_s"], 0.0)
        mot = hits[hits["symbol"] == symbol].copy()
        mot["rel"] = _rel(mot["start"].values, tss, strand)
        mot["rbp"] = mot["motif_name"].map(rbp_name).where(mot["motif_type"] == "RBP_fimo")
        mot = (mot[(mot["rel"] >= x0) & (mot["rel"] <= x1)]
               [["rel", "motif_type", "motif_name", "rbp", "ref_base", "alt_base", "s_diff"]]
               .sort_values(["rel", "motif_type", "motif_name"]))
        out[symbol] = {"g": g, "logo": logo, "mot": mot, "xlim": (x0, x1), "strand": strand}
    return out


def report_loci(loci: dict):
    """PASTL-dominant positions inside each callout box and elsewhere in the window."""
    print("\nPASTL-dominant positions inside the callout boxes and elsewhere in each window:")
    for symbol, d in loci.items():
        dom = d["g"].groupby("rel")["s_diff"].max() >= DIFF_TAIL
        in_box = np.zeros(len(dom), dtype=bool)
        for motifs, _ in LOCUS_CALLOUTS.get(symbol, []):
            b0, b1 = min(m[1] for m in motifs), max(m[2] for m in motifs)
            box = (dom.index >= b0) & (dom.index <= b1)
            in_box |= box
            print(f"  {symbol} {' + '.join(m[0] for m in motifs)} ({b0}-{b1}): {int(dom[box].sum())} of {int(box.sum())}")
        print(f"  {symbol} elsewhere in {d['xlim'][0]}-{d['xlim'][1]}: {int(dom[~in_box].sum())} of {int((~in_box).sum())}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _style(ax):
    ax.tick_params(length=2.5, width=palette.LW, pad=2)
    for sp in ax.spines.values():
        sp.set_linewidth(palette.LW)
    ax.minorticks_off()


def _fmt_p(pv: float) -> str:
    if pv >= 1e-3:
        return f"$P$ = {pv:.3f}" if pv < 0.01 else f"$P$ = {pv:.2f}"
    m, e = f"{pv:.1e}".split("e")
    return f"$P$ = {m} × 10$^{{{int(e)}}}$"


def effect_ylim(eff: pd.DataFrame, mot: pd.DataFrame) -> tuple[float, float]:
    """log10 limits shared by the region and motif squares."""
    v = np.log10(pd.concat([eff[MODELS], mot[MODELS]]).to_numpy())
    return v.min() - 0.05 * np.ptp(v), v.max() + 0.05 * np.ptp(v)


def plot_effect_squares(wide, key, groups, labels, colors, p_adj, ylim, fig_dir, stem):
    """Per-gene effect, PASTL (y) vs Enformer (x), one square per group (others in grey behind)."""
    x0, y0 = 0.75, 0.44
    fig = pl.canvas(x0 + SC_BLOCK + 0.10, y0 + SC_BLOCK + 0.10)
    lim = (10 ** ylim[0], 10 ** ylim[1])
    dec = np.arange(np.ceil(ylim[0]), np.floor(ylim[1]) + 1)
    dec = dec[(dec - dec[-1]) % 2 == 0]           # every other decade, all labelled
    tl = [f"$10^{{{int(v)}}}$" for v in dec]
    for k, g in enumerate(groups):
        c, r = k % 2, k // 2
        ax = pl.axes(fig, x0 + c * (SC_SIZE + SC_GAP), y0 + (1 - r) * (SC_SIZE + SC_GAP), SC_SIZE, SC_SIZE)
        w, rest = wide[wide[key] == g], wide[wide[key].isin(groups) & (wide[key] != g)]
        ax.plot(lim, lim, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=0)
        ax.scatter(rest["enf"], rest["pastl"], s=DOT_S, color=OTHER_GREY, alpha=0.6, linewidths=0, zorder=1, clip_on=False)
        ax.scatter(w["enf"], w["pastl"], s=DOT_S * 1.3, color=colors[g], linewidths=0, zorder=2, clip_on=False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xticks(10.0 ** dec)
        ax.set_yticks(10.0 ** dec)
        ax.set_xticklabels(tl if k + 2 >= len(groups) else [])
        ax.set_yticklabels(tl if c == 0 else [])
        ax.text(0.05, 0.95, labels[g], transform=ax.transAxes, ha="left", va="top")
        ax.text(0.97, 0.04, f"PASTL > Enformer: {100 * (w['pastl'] > w['enf']).mean():.0f}%\n{_fmt_p(p_adj[g])}",
                transform=ax.transAxes, ha="right", va="bottom", linespacing=1.15)
        _style(ax)
    fw, fh = fig.get_size_inches()
    fig.text((x0 + SC_BLOCK / 2) / fw, (y0 - 0.18) / fh, "Enformer effect", ha="center", va="top")
    fig.text((x0 - 0.35) / fw, (y0 + SC_BLOCK / 2) / fh, "PASTL effect", ha="right", va="center", rotation=90)
    pl.save(fig, fig_dir, stem)


def plot_dominant_eyes(table, boot, groups, labels, fig_dir, stem):
    """Density of the gene-bootstrap PASTL-dominant share, the estimate (dot) and its 95% CI (line)."""
    height = SC_BLOCK * len(groups) / len(REGION_ORDER)
    fig = pl.canvas(0.58 + SC_BLOCK + 0.10, 0.36 + height + 0.05)
    ax = pl.axes(fig, 0.58, 0.36, SC_BLOCK, height)
    table = table.set_index("group").loc[groups]
    y = np.arange(len(groups))[::-1]
    xs = np.linspace(0, 100, 501)
    ax.axvline(50, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=0)
    for yi, g in zip(y, groups):
        kde = gaussian_kde(boot.loc[boot["group"] == g, "pastl_share_pct"].to_numpy())
        d = kde(xs) + kde(-xs) + kde(200 - xs)   # reflected at the 0 and 100 % bounds
        d = d / d.max() * 0.62
        base = yi - 0.25
        ax.fill_between(xs, base, base + d, where=d > 0.005, color=MODEL_COLORS["pastl"], alpha=0.6, linewidth=0, zorder=1)
        ax.hlines(base, 100 * table.at[g, "share_ci_low"], 100 * table.at[g, "share_ci_high"],
                  color="black", linewidth=palette.LW * 1.5, zorder=2)
        ax.scatter([100 * table.at[g, "pastl_share_of_dominant"]], [base], s=DOT_S * 4, color="black",
                   linewidths=0, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(y - 0.1)
    ax.set_yticklabels([f"{labels[g]}\n$n$ = {table.at[g, 'n_dominant']:,}" for g in groups], linespacing=1.3)
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.set_xlabel("PASTL-dominant (% of dominant positions)")
    _style(ax)
    ax.tick_params(axis="y", length=0)
    pl.save(fig, fig_dir, stem)


def _ylim_top(peak: float) -> float:
    """Next 0.01 strictly above the peak plus 5% headroom."""
    return round((np.floor(peak * 1.05 / 0.01 + 1e-9) + 1) * 0.01, 2)


def plot_locus(symbol: str, d: dict, motif_colors: dict, fig_dir):
    """Reference-base logo (mean PASTL effect), per-substitution lollipops for both models and the
    motif hits at PASTL-dominant positions (translucent marks, so stacked hits darken)."""
    g, logo, mot, (x0, x1), strand = d["g"], d["logo"], d["mot"], d["xlim"], d["strand"]
    y_top = _ylim_top(max(g["pastl_s"].max(), g["enf_s"].max()))
    logo_top = _ylim_top(logo.values.max())
    x, y, w, h = 0.66, 0.25, TRACK_W, TRACK_H
    fig = pl.canvas(x + w + 0.10, y + h + 0.15)
    ax_logo = pl.axes(fig, x, y + 0.775 * h, w, 0.225 * h)
    ax_pastl = pl.axes(fig, x, y + 0.490 * h, w, 0.225 * h)
    ax_enf = pl.axes(fig, x, y + 0.205 * h, w, 0.225 * h)
    ax_mot = pl.axes(fig, x, y + 0.036 * h, w, 0.096 * h)

    logomaker.Logo(logo, ax=ax_logo, color_scheme=BASE_COLORS, font_name="DejaVu Sans")
    ax_logo.set_ylim(0, logo_top)
    ax_logo.set_ylabel("Mean PASTL\neffect\n(ref base)", linespacing=1.0)
    dx = {"A": -0.3, "C": -0.1, "G": 0.1, "T": 0.3}
    for ax, m in [(ax_pastl, "pastl"), (ax_enf, "enf")]:
        xs = g["rel"].values + g["alt"].map(dx).values
        ax.vlines(xs, 0.0, g[f"{m}_s"].values, color=MODEL_COLORS[m], linewidth=0.6, zorder=2)
        ax.scatter(xs, g[f"{m}_s"].values, s=1.65 ** 2, marker="s", c=g["alt"].map(BASE_COLORS).values,
                   linewidths=0, zorder=3)
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel(f"{MODEL_LABEL[m]}\neffect")
    for _, row in mot.iterrows():
        ax_mot.add_patch(patches.Rectangle((row["rel"] - 0.5, 0.25), 1, 0.50,
                                           facecolor=motif_colors[row["motif_type"]], alpha=MOTIF_ALPHA, linewidth=0))
    ax_mot.set_ylim(0, 1)
    ax_mot.set_yticks([0.5])
    ax_mot.set_yticklabels(["Motifs"])
    ax_mot.set_xlabel("Position from TSS (bp)")

    for ax in (ax_logo, ax_pastl, ax_enf, ax_mot):
        ax.set_xlim(x0 - 1, x1 + 1)
        _style(ax)
        ax.spines["left"].set_position(("outward", AXIS_OFFSET))
    for ax in (ax_logo, ax_pastl, ax_enf):
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    for ax, top in ((ax_logo, logo_top), (ax_pastl, y_top), (ax_enf, y_top)):
        ax.set_yticks([0, top])
        ax.set_yticklabels(["0", f"{top:.2f}"])
        ax.spines["left"].set_bounds(0, top)
    ax_mot.spines["left"].set_visible(False)
    ax_mot.tick_params(axis="y", length=0)
    ax_mot.spines["bottom"].set_position(("outward", AXIS_OFFSET))
    ax_logo.annotate(f"$\\mathit{{{symbol}}}$ ({strand}) 3'UTR", xy=(1, 1), xycoords="axes fraction",
                     xytext=(0, 1.5), textcoords="offset points", ha="right", va="bottom", annotation_clip=False)
    handles = ([patches.Patch(facecolor=BASE_COLORS[b], label=b) for b in "ACGT"]
               + [patches.Patch(facecolor=motif_colors[m], alpha=MOTIF_ALPHA, label=MOTIF_LABEL.get(m, m))
                  for m in motif_colors if (mot["motif_type"] == m).any()])
    ax_logo.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, borderaxespad=0,
                   handletextpad=0.4, handlelength=0.8, handleheight=0.8, columnspacing=0.8)

    # callouts: box around the motif letters, labelled with the motif sequence read from the logo
    seq = g.groupby("rel")["ref"].first()
    for motifs, (tx, ty) in LOCUS_CALLOUTS.get(symbol, []):
        b0, b1 = min(m[1] for m in motifs), max(m[2] for m in motifs)
        b_low, b_top = -0.08 * logo_top, logo.loc[b0:b1].values.max() + 0.06 * logo_top
        ax_logo.add_patch(patches.Rectangle((b0 - 0.5, b_low), b1 - b0 + 1, b_top - b_low, fill=False,
                                            edgecolor="black", linewidth=palette.LW, clip_on=False, zorder=4))
        ax_logo.annotate("\n".join(f"{name}: {''.join(seq.loc[s0:s1])}" for name, s0, s1 in motifs),
                         xy=((b0 + b1) / 2, b_top), xytext=(tx, ty * logo_top), ha="right", va="center",
                         annotation_clip=False, zorder=4,
                         arrowprops=dict(arrowstyle="-", color="black", linewidth=palette.LW,
                                         shrinkA=1, shrinkB=0, relpos=(1, 0.5)))
    pl.save(fig, fig_dir, f"locus_{symbol}")


def _box_dots(ax, v, x, color, width):
    bp = ax.boxplot(v, positions=[x], widths=width, showfliers=False, patch_artist=True, zorder=2, manage_ticks=False)
    for part in ("boxes", "whiskers", "caps", "medians"):
        for art in bp[part]:
            art.set_color("black")
            art.set_linewidth(palette.LW)
    bp["boxes"][0].set_facecolor(color)
    jitter = np.random.default_rng(SEED).uniform(-width / 2.6, width / 2.6, len(v))
    ax.scatter(x + jitter, v, s=DOT_S, facecolors="none", edgecolors="black", linewidths=DOT_LW, zorder=3)


def plot_gain_checks(w: pd.DataFrame, fig_dir):
    """Gains by gene set (top; Mann-Whitney) and by target-magnitude tercile (bottom; Kruskal-Wallis)."""
    g = gains(w)
    regions = [r for r in REGION_ORDER if ("sd", r) in g]
    vs_tss = [r for r in regions if r != "tss"]

    def boxes(ax, keys, labels, levels, colors, by):
        bw = 0.78 / len(levels)
        for i, k in enumerate(keys):
            d = pd.DataFrame({"gain": g[k], "by": by(k)}).dropna()
            vals = [d.loc[d["by"] == lv, "gain"].to_numpy() for lv in levels]
            for j, v in enumerate(vals):
                _box_dots(ax, v, i + (j - (len(levels) - 1) / 2) * bw, colors[levels[j]], bw * 0.8)
            pv = mannwhitneyu(*vals).pvalue if len(levels) == 2 else kruskal(*vals).pvalue
            ax.text(i, 1.0, _fmt_p(pv), transform=ax.get_xaxis_transform(), ha="center", va="bottom")
        ax.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, len(keys) - 0.45)
        _style(ax)
        ax.tick_params(axis="x", length=0)

    def tercile(k):
        d = pd.DataFrame({"gain": g[k], "abs_true": w["abs_true"]}).dropna()
        return pd.qcut(d["abs_true"], 3, labels=list(S9_TERC_COLORS)).astype(str).reindex(w.index)

    def legend(fig, x, y, colors, labels):
        ax = pl.axes(fig, x, y, 4.0, 0.16)
        ax.axis("off")
        ax.legend(handles=[patches.Patch(facecolor=colors[k], edgecolor="black", linewidth=palette.LW, label=labels[k])
                           for k in colors], loc="center left", ncol=len(colors), frameon=False,
                  handlelength=0.8, handleheight=0.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)

    H = 3.80
    fig = pl.canvas(6.0, H)
    by_set = lambda k: w["group"]
    ax = pl.axes(fig, 0.62, 2.20, 2.70, 1.20)
    boxes(ax, [("sd", r) for r in regions], [REGION_LABEL[r] for r in regions], list(S9_SET_COLORS), S9_SET_COLORS, by_set)
    ax.set_ylabel("PASTL / Enformer (log$_2$)\nSD of predictions")
    ax = pl.axes(fig, 3.95, 2.20, 1.95, 1.20)
    boxes(ax, [("tss", r) for r in vs_tss], [REGION_LABEL[r] for r in vs_tss], list(S9_SET_COLORS), S9_SET_COLORS, by_set)
    ax.set_ylabel("PASTL / Enformer (log$_2$)\nrelative to TSS ±2 kb")
    legend(fig, 0.62, H - 0.20, S9_SET_COLORS, S9_SET_LABEL)
    ax = pl.axes(fig, 0.62, 0.42, 5.28, 1.15)
    keys = [("sd", "utr3"), ("tss", "utr3"), ("sd", "cds"), ("tss", "cds")]
    boxes(ax, keys, [f"{REGION_LABEL[r]}\n{'SD of predictions' if u == 'sd' else 'relative to TSS ±2 kb'}"
                     for u, r in keys], list(S9_TERC_COLORS), S9_TERC_COLORS, tercile)
    ax.set_ylabel("PASTL / Enformer (log$_2$)")
    legend(fig, 0.62, 1.78, S9_TERC_COLORS, S9_TERC_LABEL)
    pl.save(fig, fig_dir, "gain_by_set_and_target")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", default="out/analysis/ism/scores",
                        help="Per-gene .h5 files from run_ism.py (default: %(default)s)")
    parser.add_argument("--priority_genes", default="out/analysis/ism/priority_genes.tsv",
                        help="Gene set and target per gene, from prioritize_genes.py (default: %(default)s)")
    parser.add_argument("--motif_dir", default="out/analysis/ism/motifs",
                        help="Motif tables from scan_motifs.py (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/ism", help="(default: %(default)s)")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from the saved tables")
    args = parser.parse_args()

    palette.use_style()
    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    priority = pd.read_csv(args.priority_genes, sep="\t")
    group_of = dict(zip(priority["symbol"], priority["group"]))
    motif_pos = pd.read_csv(Path(args.motif_dir) / "motif_scan_positions.tsv", sep="\t")
    motif_sites = pd.read_csv(Path(args.motif_dir) / "motif_scan_sites.tsv", sep="\t")
    ism, gene_meta = load_scores(args.scores_dir)
    pred_sd = scale_scores(ism, gene_meta)
    print(f"Loaded {len(ism):,} scored rows across {len(gene_meta)} genes; SD of reference predictions: "
          + ", ".join(f"{MODEL_LABEL[m]} {pred_sd[m]:.3f}" for m in MODELS))

    def _write(df, name):
        df.to_csv(tab_dir / name, sep="\t", index=False)

    if not args.plot_only:
        eff = regional_effects(ism, pred_sd, group_of)
        pos = motif_positions(ism, motif_pos, motif_sites)
        mot = motif_effects(pos, pred_sd, group_of)
        stats_reg = paired_stats(eff, "region", [r for r in REGION_ORDER if (eff["region"] == r).any()])
        stats_mot = paired_stats(mot, "motif_type", MOTIF_ORDER)
        region_motif_bh(stats_reg, stats_mot)
        reg_pos = region_positions(ism)
        dom_reg, boot_reg = dominant_share(reg_pos, {r: reg_pos["region"] == r for r in REGION_ORDER})
        dom_mot, boot_mot = dominant_share(pos, {g: pos[g] for g in MOTIF_GROUPS})
        w = gain_table(eff, priority)
        magnitude = target_magnitude_checks(w)
        for df, name in [(eff, "regional_effects.tsv"), (stats_reg, "regional_stats.tsv"),
                         (mot, "motif_effects.tsv"), (stats_mot, "motif_stats.tsv"),
                         (dom_reg, "dominant_by_region.tsv"), (dom_mot, "dominant_at_motifs.tsv"),
                         (pd.concat([boot_reg, boot_mot], ignore_index=True), "dominant_bootstrap.tsv"),
                         (pos, "motif_positions.tsv"), (magnitude, "gain_vs_target_magnitude.tsv")]:
            _write(df, name)
        fmt = lambda v: f"{v:.3g}"
        print("\nBy region:\n" + stats_reg.to_string(index=False, float_format=fmt))
        print("\nAt 3'UTR motif sites:\n" + stats_mot.to_string(index=False, float_format=fmt))
        print("\nDominant positions by region:\n" + dom_reg.to_string(index=False, float_format=fmt))
        print("\nDominant positions at motif sites:\n" + dom_mot.to_string(index=False, float_format=fmt))
        print("\nGain vs target magnitude:\n" + magnitude.to_string(index=False, float_format=fmt))
        report_gene_selection(eff, mot, w)

    read = lambda name: pd.read_csv(tab_dir / name, sep="\t")
    eff, mot = read("regional_effects.tsv"), read("motif_effects.tsv")
    stats_reg, stats_mot = read("regional_stats.tsv"), read("motif_stats.tsv")
    boot = read("dominant_bootstrap.tsv")
    p_adj = {**dict(zip(stats_reg["region"], stats_reg["p_bh"])),
             **dict(zip(stats_mot["motif_type"], stats_mot["p_bh"]))}
    regions = [r for r in REGION_ORDER if (eff["region"] == r).any()]

    hits = dominant_motif_hits(ism, motif_pos, motif_sites)
    motif_colors = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(sorted(MOTIF_ORDER))}   # tab10 by sorted type
    rbp = motif_sites[motif_sites["motif_type"] == "RBP_fimo"]
    loci = locus_data(ism, gene_meta, hits, dict(zip(rbp["motif_name"], rbp["motif_alt_id"])))
    for symbol, d in loci.items():
        _write(d["mot"], f"locus_motifs_{symbol}.tsv")
    report_loci(loci)

    ylim = effect_ylim(eff, mot)
    plot_effect_squares(eff, "region", regions, REGION_LABEL, REGION_COLORS, p_adj, ylim, fig_dir, "regional_effects")
    plot_dominant_eyes(read("dominant_by_region.tsv"), boot, regions, REGION_LABEL, fig_dir, "dominant_by_region")
    plot_effect_squares(mot, "motif_type", MOTIF_ORDER, MOTIF_LABEL, {m: motif_colors[m] for m in MOTIF_ORDER},
                        p_adj, ylim, fig_dir, "motif_effects")
    plot_dominant_eyes(read("dominant_at_motifs.tsv"), boot, MOTIF_ORDER, MOTIF_LABEL, fig_dir, "dominant_at_motifs")
    for symbol, d in loci.items():
        plot_locus(symbol, d, motif_colors, fig_dir)
    plot_gain_checks(gain_table(eff, priority), fig_dir)
    print(f"\nSaved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
