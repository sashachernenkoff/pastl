r"""
Compare PASTL with the Central Bin Linear and Enformer Elastic Net on the held-out test genes.

Scores the models (R^2, Pearson r), tests PASTL against each comparator (Williams'
t, Steiger's Z, paired bootstrap of delta R^2), relates the per-gene error
difference to within-gene RNA-protein R^2, and computes partial correlations
between the models and with RNA.

Usage:
  python analysis/performance/performance.py \
      --pastl_predictions out/predictions/<run_id>_best/predictions_all.pkl \
      --enformer_predictions out/predictions/enformer/predictions_all.pkl \
      --linear_predictions out/predictions/<linear_run_id>_best/predictions.pkl \
      --rna out/analysis/performance/rna_aligned_log2.csv \
      --protein out/analysis/performance/prot_aligned.csv \
      --training_history /path/to/training_history.csv \
      --output_dir out/analysis/performance

  Add --plot_only to redraw the figures from the saved tables.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from scipy.stats import norm, pearsonr, spearmanr, t as t_dist
from sklearn.metrics import r2_score
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import io as pio
from analysis.shared import plotting as pl
from analysis.shared import stats

MIN_PATIENTS = 20        # paired RNA/protein patients needed for a per-gene r
N_BOOT = 10_000          # gene resamples for the delta R^2 and partial-r CIs
N_DECILES = 10           # R^2 deciles for the exemplar genes
GENES_PER_DECILE = 2
LOWESS_FRAC = 0.35       # LOWESS span (fraction of genes)
LOWESS_NBOOT = 300       # gene resamples for the LOWESS bands
FROZEN_EPOCHS = 10       # trunk frozen for epochs 1-10 (PASTLConfig.freeze_trunk_epochs)
SEED = 0

MODELS = ["pastl", "linear", "enformer"]
LABELS = {"pastl": "PASTL", "linear": "Central Bin Linear", "enformer": "Enformer Elastic Net"}
SHORT_LABELS = {"pastl": "PASTL", "linear": "Central Bin Linear", "enformer": "Enformer EN"}
COLORS = {"pastl": palette.PASTL, "linear": palette.CENTRAL_BIN, "enformer": palette.ENFORMER}
BAR_GREY = "#A8A7A3"
MARKER_DOT = 3.5         # pt^2, summary dots

DSE_NORM = r"$\Delta\mathrm{SE}_{\mathrm{norm}}$"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def rna_protein_r(rna: pd.DataFrame, prot: pd.DataFrame, min_patients: int = MIN_PATIENTS) -> pd.DataFrame:
    """Within-gene, across-patient RNA-protein Pearson and Spearman r for genes in both matrices."""
    genes = rna.index.intersection(prot.index)
    patients = rna.columns.intersection(prot.columns)
    R, P = rna.loc[genes, patients].to_numpy(), prot.loc[genes, patients].to_numpy()
    rows = {}
    for i, g in enumerate(genes):
        ok = ~np.isnan(R[i]) & ~np.isnan(P[i])
        n = int(ok.sum())
        if n < min_patients or R[i, ok].std() == 0 or P[i, ok].std() == 0:
            continue
        rows[g] = {"pearson": pearsonr(R[i, ok], P[i, ok])[0], "spearman": spearmanr(R[i, ok], P[i, ok])[0],
                   "n_patients": n}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "gene"
    print(f"RNA-protein r: {len(out):,} of {len(genes):,} genes ({len(patients)} patients), "
          f"median Pearson r = {out['pearson'].median():.4f}")
    return out


def test_predictions(pastl: pd.DataFrame, enformer: pd.DataFrame, linear: pd.DataFrame,
                     rna_r: pd.DataFrame) -> pd.DataFrame:
    """Per-gene test-set predictions, squared errors and error contrasts.

    dse = SE(Enformer) - SE(PASTL) and dse_norm = dse / (SE(Enformer) + SE(PASTL)); positive means PASTL is
    better. se_norm_* compares each model with predicting the mean target, over genes with an RNA-protein r.
    """
    test = pastl[pastl["split"] == "test"]
    df = pd.DataFrame({"observed": test["true_label"], "pastl": test["prediction"]})
    df["linear"] = linear["prediction"].reindex(df.index)
    df["enformer"] = enformer["prediction"].reindex(df.index)
    df["rna_protein_r"] = rna_r["pearson"].reindex(df.index)
    df["rna_protein_r2"] = df["rna_protein_r"] ** 2
    for m in MODELS:
        df[f"se_{m}"] = (df[m] - df["observed"]) ** 2
    df["dse"] = df["se_enformer"] - df["se_pastl"]
    df["dse_norm"] = df["dse"] / (df["se_enformer"] + df["se_pastl"] + 1e-12)
    has_r = df["rna_protein_r"].notna()
    se_null = (df["observed"] - df.loc[has_r, "observed"].mean()) ** 2
    for m in MODELS:
        df[f"se_norm_{m}"] = ((se_null - df[f"se_{m}"]) / (se_null + df[f"se_{m}"] + 1e-12)).where(has_r)
    df.index.name = "gene"
    print(f"Test genes: {len(df):,} ({has_r.sum():,} with RNA-protein r)")
    return df


def model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """R^2 and Pearson r of each model on the test genes."""
    rows = [{"model": m, "n": len(df), "r2": r2_score(df["observed"], df[m]),
             "pearson": pearsonr(df["observed"], df[m])[0]} for m in MODELS]
    out = pd.DataFrame(rows)
    for _, r in out.iterrows():
        print(f"  {LABELS[r['model']]:<22} R2={r['r2']:.4f}  r={r['pearson']:.4f}")
    return out


def dependent_r_tests(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Williams' t and Steiger's Z for r(a, y) vs r(b, y), two correlations sharing y."""
    n = len(y)
    r1, r2, r12 = np.corrcoef(y, a)[0, 1], np.corrcoef(y, b)[0, 1], np.corrcoef(a, b)[0, 1]
    rb = (r1 + r2) / 2
    det = 1 - r1 ** 2 - r2 ** 2 - r12 ** 2 + 2 * r1 * r2 * r12
    tw = (r1 - r2) * np.sqrt((n - 1) * (1 + r12) / (2 * (n - 1) / (n - 3) * det + rb ** 2 * (1 - r12) ** 3))
    psi = r12 * (1 - 2 * rb ** 2) - 0.5 * rb ** 2 * (1 - 2 * rb ** 2 - r12 ** 2)
    zs = (np.arctanh(r1) - np.arctanh(r2)) * np.sqrt(n - 3) / np.sqrt(2 - 2 * psi / (1 - rb ** 2) ** 2)
    return {"r_pastl": r1, "r_baseline": r2, "r_between_models": r12,
            "williams_t": tw, "williams_df": n - 3, "williams_p": 2 * t_dist.sf(abs(tw), n - 3),
            "steiger_z": zs, "steiger_p": 2 * norm.sf(abs(zs))}


def compare_models(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """PASTL vs each comparator: paired bootstrap of delta R^2, Williams' t and Steiger's Z, BH-adjusted."""
    def r2_rows(y, p):
        return 1 - ((y - p) ** 2).sum(axis=-1) / ((y - y.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)

    y = df["observed"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    yb, pb = y[idx], df["pastl"].to_numpy()[idx]
    rows = []
    for m in ("enformer", "linear"):
        p = df[m].to_numpy()
        obs = float(r2_rows(y, df["pastl"].to_numpy()) - r2_rows(y, p))
        boot = r2_rows(yb, pb) - r2_rows(yb, p[idx])
        rows.append({"comparison": f"PASTL vs {LABELS[m]}", "n": len(y), "delta_r2": obs,
                     "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                     "p_two_sided": min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), "n_boot": n_boot,
                     **dependent_r_tests(y, df["pastl"].to_numpy(), p)})
    out = pd.DataFrame(rows)
    for col in ("williams_p", "p_two_sided"):
        out[f"{col}_bh"] = stats.bh(out[col])
    print(out[["comparison", "delta_r2", "ci_lo", "ci_hi", "williams_t", "williams_p_bh", "p_two_sided_bh"]]
          .round(4).to_string(index=False))
    return out


def error_trend(df: pd.DataFrame) -> pd.DataFrame:
    """HC3 OLS of dse_norm on RNA-protein R^2, adjusted for target magnitude and its square."""
    d = df.dropna(subset=["rna_protein_r2"]).assign(abs_true=lambda x: x["observed"].abs(),
                                                     r2=lambda x: x["rna_protein_r2"])
    fit = smf.ols("dse_norm ~ r2 + abs_true + I(abs_true**2)", d).fit(cov_type="HC3")
    ci = fit.conf_int().loc["r2"]
    p10, p90 = np.percentile(d["r2"], [10, 90])
    out = pd.DataFrame([{"n": len(d), "coef_r2": fit.params["r2"], "ci_lo": ci[0], "ci_hi": ci[1],
                         "p_hc3": fit.pvalues["r2"], "delta_10_90": fit.params["r2"] * (p90 - p10)}])
    print(f"dse_norm ~ R^2 (HC3, n = {len(d)}): coef = {fit.params['r2']:+.4f}, P = {fit.pvalues['r2']:.3f}, "
          f"delta 10->90 = {out['delta_10_90'].iloc[0]:+.3f}")
    return out


def exemplar_genes(df: pd.DataFrame, n_deciles: int = N_DECILES, per_decile: int = GENES_PER_DECILE) -> pd.DataFrame:
    """Genes nearest the median dse_norm of each RNA-protein R^2 decile."""
    d = df.dropna(subset=["rna_protein_r2"]).copy()
    d["decile"] = pd.qcut(d["rna_protein_r2"], n_deciles, labels=False)
    rows = []
    for dec, s in d.groupby("decile"):
        pick = s.iloc[(s["dse_norm"] - s["dse_norm"].median()).abs().to_numpy().argsort()[:per_decile]]
        rows += [{"gene": g, "decile": dec, "dse_norm": v}
                 for g, v in pick["dse_norm"].sort_values(ascending=False).items()]
    return pd.DataFrame(rows)


def unique_signal(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Partial r of each model with the target given the other model, with bootstrap 95% CIs."""
    df = df.sort_index()   # resample genes in name order
    p, e, y = (df[c].to_numpy() for c in ("pastl", "enformer", "observed"))
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for i in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        boot[i] = stats.partial_r(p[j], y[j], e[j]), stats.partial_r(e[j], y[j], p[j])
    r_p, r_e = stats.partial_r(p, y, e), stats.partial_r(e, y, p)
    out = pd.DataFrame([("PASTL | Enformer Elastic Net", r_p, *np.percentile(boot[:, 0], [2.5, 97.5])),
                        ("Enformer Elastic Net | PASTL", r_e, *np.percentile(boot[:, 1], [2.5, 97.5])),
                        ("difference", r_p - r_e, *np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5]))],
                       columns=["contrast", "partial_r", "ci_lo", "ci_hi"])
    print(out.round(4).to_string(index=False))
    return out


def rna_correlations(df: pd.DataFrame, rna: pd.DataFrame, rna_r: pd.DataFrame) -> pd.DataFrame:
    """Median RNA-protein r, and PASTL prediction vs protein, vs RNA and vs protein given RNA."""
    rna_med = rna.median(axis=1)
    d = pd.DataFrame({"pred": df["pastl"], "prot": df["observed"], "rna": rna_med.reindex(df.index)}).dropna()
    d["rna"] = (d["rna"] - d["rna"].mean()) / d["rna"].std()
    out = pd.DataFrame({"comparison": ["RNA vs protein", "Pred vs protein", "Pred vs RNA", "Pred vs protein | RNA"],
                        "r": [rna_r["pearson"].median(), pearsonr(d["pred"], d["prot"])[0],
                              pearsonr(d["pred"], d["rna"])[0], stats.partial_r(d["pred"], d["prot"], d["rna"])],
                        "n_genes": [len(rna_r), len(d), len(d), len(d)]})
    print(out.round(4).to_string(index=False))
    return out


def heteroscedasticity(df: pd.DataFrame, n_deciles: int = N_DECILES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SD of dse and dse_norm per target-magnitude decile, and target magnitude in the tails of each contrast."""
    d = df.assign(abs_true=df["observed"].abs())
    d["abs_decile"] = pd.qcut(d["abs_true"], n_deciles, labels=False)
    dec = d.groupby("abs_decile").agg(abs_true_med=("abs_true", "median"), sd_dse=("dse", "std"),
                                      sd_dse_norm=("dse_norm", "std"), n=("dse", "size"))
    dec["spearman_rho_raw"], dec["spearman_p_raw"] = spearmanr(dec["abs_true_med"], dec["sd_dse"])
    dec["spearman_rho_norm"], dec["spearman_p_norm"] = spearmanr(dec["abs_true_med"], dec["sd_dse_norm"])
    tails = []
    for col in ("dse", "dse_norm"):
        q10, q90 = d[col].quantile([0.10, 0.90])
        grp = np.where(d[col] <= q10, "Bottom 10%", np.where(d[col] >= q90, "Top 10%", "Middle 80%"))
        tails.append(pd.DataFrame({"gene": d.index, "contrast": col, "group": grp, "abs_true": d["abs_true"].to_numpy()}))
    tails = pd.concat(tails, ignore_index=True)
    print(f"SD(dse) vs target magnitude: rho = {dec['spearman_rho_raw'].iloc[0]:.2f}; "
          f"SD(dse_norm): rho = {dec['spearman_rho_norm'].iloc[0]:.2f}")
    print(tails.groupby(["contrast", "group"])["abs_true"].median().round(2).to_string())
    return dec.reset_index(), tails


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_observed_vs_predicted(df: pd.DataFrame, metrics: pd.DataFrame, fig_dir: Path, side: float = 1.0):
    """Observed vs predicted target, a 2 x 2 grid (PASTL, Enformer Elastic Net; Central Bin Linear below)."""
    gap, ml, mb = 0.2, 0.42, 0.32
    fig = pl.canvas(ml + 2 * side + gap + 0.05, mb + 2 * side + gap + 0.05)
    obs = df["observed"].to_numpy()
    preds = np.concatenate([df[m].to_numpy() for m in MODELS])
    xpad, ypad = (obs.max() - obs.min()) * 0.05, (preds.max() - preds.min()) * 0.05
    ylim = (preds.min() - ypad, preds.max() + ypad)
    met = metrics.set_index("model")
    cell = {"pastl": (0, 1), "enformer": (1, 1), "linear": (0, 0)}   # (column, row from the bottom)
    axes, tops, bots = {}, [ylim[1]], [ylim[0]]
    for m in MODELS:
        c, r = cell[m]
        ax = pl.axes(fig, ml + c * (side + gap), mb + r * (side + gap), side, side)
        slope, icpt = pl.scatter_fit(ax, obs, df[m].to_numpy(), COLORS[m])
        ax.set_xlim(obs.min() - xpad, obs.max() + xpad)
        ax.set_ylim(ylim)
        name = ax.text(0.03, 0.97, SHORT_LABELS[m], transform=ax.transAxes, va="top", ha="left")
        txt = ax.text(0.97, 0.03, "$R^2$ = " + pl.um(f"{met.loc[m, 'r2']:.3f}") + "\n$r$ = "
                      + pl.um(f"{met.loc[m, 'pearson']:.3f}"), transform=ax.transAxes, va="bottom", ha="right",
                      multialignment="right")
        tops.append(pl.text_clearance(ax, name, obs, df[m].to_numpy(), slope, icpt, top=True))
        bots.append(pl.text_clearance(ax, txt, obs, df[m].to_numpy(), slope, icpt, top=False))
        if c > 0:
            ax.tick_params(labelleft=False)   # y tick labels on the left column only
        axes[m] = ax
    for ax in axes.values():
        ax.set_ylim(min(bots), max(tops))
    fw, fh = fig.get_size_inches()   # one shared, centred label per axis
    fig.text((ml + side + gap / 2) / fw, (mb - 0.2) / fh, "Observed protein level", ha="center", va="top")
    fig.text((ml - 0.28) / fw, (mb + side + gap / 2) / fh, "Predicted protein level",
             ha="right", va="center", rotation=90)
    pl.save(fig, fig_dir, "observed_vs_predicted")


def _lowess_band(pct, y, grid, rng, band=True):
    ok = ~np.isnan(y)
    x, y = pct[ok], y[ok]
    fit = lowess(y, x, frac=LOWESS_FRAC, xvals=grid)
    if not band:
        return fit, None, None
    bs = np.empty((LOWESS_NBOOT, len(grid)))
    for b in range(LOWESS_NBOOT):
        i = rng.integers(0, len(x), len(x))
        bs[b] = lowess(y[i], x[i], frac=LOWESS_FRAC, xvals=grid)
    return fit, np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)


def plot_error_trend(df: pd.DataFrame, trend: pd.DataFrame, fig_dir: Path, seed: int = SEED,
                     width: float = 1.68, height: float = 1.58):
    """SE_norm per model (top) and paired dse_norm (strip) against RNA-protein R^2 percentile."""
    d = df.dropna(subset=["rna_protein_r2"])
    pct = d["rna_protein_r2"].rank(pct=True).to_numpy() * 100
    grid = np.linspace(1, 99, 120)
    rng = np.random.default_rng(seed)
    gap = 0.08
    strip_h = 0.36 * (height - gap)
    ml, mb = 0.35, 0.3
    fig = pl.canvas(ml + width + 0.05, mb + height + 0.05)
    top = pl.axes(fig, ml, mb + strip_h + gap, width, height - strip_h - gap)
    top.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=0)
    for m in ("pastl", "enformer", "linear"):
        fit, lo, hi = _lowess_band(pct, d[f"se_norm_{m}"].to_numpy(), grid, rng, band=(m != "linear"))
        if m == "linear":   # reference line only
            top.plot(grid, fit, color=COLORS[m], alpha=0.5, linewidth=palette.LW * 0.6, linestyle=(0, (3, 1.5)), zorder=2)
            continue
        top.fill_between(grid, lo, hi, color=COLORS[m], alpha=0.18, linewidth=0, zorder=1)
        top.plot(grid, fit, color=COLORS[m], alpha=palette.MODEL_ALPHA, linewidth=palette.LW, zorder=3)
    top.set_xlim(0, 100)
    top.set_xticks([0, 25, 50, 75, 100])
    top.tick_params(axis="x", labelbottom=False)
    top.set_ylabel(r"$\mathrm{SE}_{\mathrm{norm}}$")
    pl.zero_fmt(top)
    top.legend(handles=[Line2D([], [], color=COLORS["pastl"], alpha=palette.MODEL_ALPHA, linewidth=palette.LW),
                        Line2D([], [], color=COLORS["linear"], alpha=0.5, linewidth=palette.LW * 0.6, linestyle=(0, (3, 1.5))),
                        Line2D([], [], color=COLORS["enformer"], alpha=palette.MODEL_ALPHA, linewidth=palette.LW)],
               labels=[LABELS[m] for m in ("pastl", "linear", "enformer")], loc="upper left", frameon=False,
               handlelength=1.6, handletextpad=0.5, borderaxespad=0.3)

    strip = pl.axes(fig, ml, mb, width, strip_h)
    strip.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=0)
    fit, lo, hi = _lowess_band(pct, d["dse_norm"].to_numpy(), grid, rng)
    strip.fill_between(grid, lo, hi, color=BAR_GREY, alpha=0.35, linewidth=0, zorder=1)
    strip.plot(grid, fit, color="black", linewidth=palette.LW, zorder=2)
    strip.set_xlim(0, 100)
    strip.set_xticks([0, 25, 50, 75, 100])
    strip.set_xlabel("Per-gene $R^2$ percentile")
    strip.set_ylabel(DSE_NORM)
    tr = trend.iloc[0]
    txt = strip.text(0.03, 0.05, "Trend $P$ = " + pl.um(f"{tr['p_hc3']:.3f}") + ", "
                     + r"$\Delta_{10\rightarrow90}$ = " + pl.um(f"{tr['delta_10_90']:+.3f}"),
                     transform=strip.transAxes, ha="left", va="bottom")
    pl.zero_fmt(strip)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv, axbb, tb = strip.transData.inverted(), strip.get_window_extent(rend), txt.get_window_extent(rend)
    x0, x1 = inv.transform((tb.x0, 0))[0], inv.transform((tb.x1, 0))[0]
    f = (tb.y1 - axbb.y0) / axbb.height + 0.04
    dmin = float(np.nanmin(lo[(grid >= x0) & (grid <= x1)]))
    ylo, yhi = strip.get_ylim()
    strip.set_ylim(min(ylo, (dmin - f * yhi) / (1 - f)), yhi)
    pl.save(fig, fig_dir, "error_trend")


def plot_exemplars(ex: pd.DataFrame, fig_dir: Path, width: float = 1.68, height: float = 0.6):
    """dse_norm of the exemplar genes, coloured by the better model."""
    fig = pl.canvas(0.35 + width + 0.05, 0.4 + height + 0.05)
    ax = pl.axes(fig, 0.35, 0.4, width, height)
    ax.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=0)
    x, v = np.arange(len(ex)), ex["dse_norm"].to_numpy()
    ax.bar(x, v, width=0.7, color=[palette.PASTL if a > 0 else palette.ENFORMER for a in v],
           alpha=palette.MODEL_ALPHA, edgecolor="none", zorder=2)
    ax.set_xlim(-0.5, len(ex) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$\mathit{{{g}}}$" for g in ex["gene"]], rotation=90)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(DSE_NORM + " per gene")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else pl.um(f"{v:.2f}")))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.10 * (hi - lo))
    ax.text(0.03, 0.97, "RNA informativeness →", transform=ax.transAxes, va="top", ha="left")
    pl.save(fig, fig_dir, "exemplar_genes")


def plot_unique_signal(df: pd.DataFrame, partial: pd.DataFrame, fig_dir: Path, side: float = 0.8):
    """Residual scatters of each model against the target, given the other model."""
    p, e, y = (df[c].to_numpy() for c in ("pastl", "enformer", "observed"))
    pairs = [("pastl", stats.residual(p, e), stats.residual(y, e), "PASTL residual"),
             ("enformer", stats.residual(e, p), stats.residual(y, p), "Enformer Elastic Net residual")]
    r = partial.set_index("contrast")["partial_r"].to_numpy()
    gap, ml, mb = 0.34, 0.4, 0.3
    fig = pl.canvas(ml + side + 0.05, mb + 2 * side + gap + 0.05)
    yall = np.concatenate([pairs[0][2], pairs[1][2]])
    pad = (yall.max() - yall.min()) * 0.05
    ylim = (yall.min() - pad, yall.max() + pad)
    axes, bots = [], [ylim[0]]
    for i, (m, rx, ry, xlabel) in enumerate(pairs):
        ax = pl.axes(fig, ml, mb + (1 - i) * (side + gap), side, side)
        slope, icpt = pl.scatter_fit(ax, rx, ry, COLORS[m])
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Protein residual")
        txt = ax.text(0.03, 0.03, "$R^2$ = " + pl.um(f"{r[i] ** 2:.3f}") + "\n$r$ = " + pl.um(f"{r[i]:.3f}"),
                      transform=ax.transAxes, va="bottom", ha="left")
        bots.append(pl.text_clearance(ax, txt, rx, ry, slope, icpt, top=False))
        axes.append(ax)
    for ax in axes:
        ax.set_ylim(min(bots), ylim[1])
    pl.save(fig, fig_dir, "unique_signal")


def plot_rna_correlations(corr: pd.DataFrame, fig_dir: Path, side: float = 0.8):
    """RNA, protein and prediction Pearson r."""
    fig = pl.canvas(0.4 + side + 0.05, 0.6 + side + 0.05)
    ax = pl.axes(fig, 0.4, 0.6, side, side)
    v = corr["r"].to_numpy()
    x = np.arange(len(v))
    bars = ax.bar(x, v, width=0.5, color=BAR_GREY, zorder=2)
    ax.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    for bar, rv in zip(bars, v):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + (0.02 if h >= 0 else -0.02), pl.um(f"{rv:.3f}"),
                ha="center", va="bottom" if h >= 0 else "top")
    ax.set_xticks(x)
    ax.set_xticklabels(corr["comparison"], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Pearson $r$")
    ax.set_ylim(min(0, v.min()) - 0.08, v.max() + 0.14)
    ax.set_xlim(-0.7, len(v) - 0.3)
    pl.zero_fmt(ax)
    pl.save(fig, fig_dir, "rna_correlations")


def plot_heteroscedasticity(dec: pd.DataFrame, tails: pd.DataFrame, fig_dir: Path):
    """SD of dse and dse_norm across target-magnitude deciles, and target magnitude in the tails."""
    fig = pl.canvas(6.0, 1.95)
    for k, (col, label, rho) in enumerate([("sd_dse", r"SD of $\Delta\mathrm{SE}$", "spearman_rho_raw"),
                                           ("sd_dse_norm", "SD of " + DSE_NORM, "spearman_rho_norm")]):
        ax = pl.axes(fig, 0.50 + k * 1.95, 0.45, 1.35, 1.30)
        ax.plot(dec["abs_true_med"], dec[col], color="black", linewidth=palette.LW, zorder=2)
        ax.scatter(dec["abs_true_med"], dec[col], s=MARKER_DOT, color="black", linewidths=0, zorder=3)
        ax.set_ylim(0, dec[col].max() * 1.15)
        ax.text(0.03, 0.97, r"Spearman $\rho$ = " + pl.um(f"{dec[rho].iloc[0]:.2f}"), transform=ax.transAxes,
                va="top", ha="left")
        ax.set_xlabel("|Target|, decile median")
        ax.set_ylabel(label)
        pl.zero_fmt(ax)
    ax = pl.axes(fig, 4.45, 0.45, 1.45, 1.30)
    groups = ["Bottom 10%", "Middle 80%", "Top 10%"]
    data = [tails.loc[(tails["contrast"] == c) & (tails["group"] == g), "abs_true"].to_numpy()
            for c in ("dse", "dse_norm") for g in groups]
    pos = [0, 1, 2, 3.6, 4.6, 5.6]
    bp = ax.boxplot(data, positions=pos, widths=0.6, showfliers=False, patch_artist=True)
    for part in ("boxes", "whiskers", "caps", "medians"):
        for art in bp[part]:
            art.set_color("black")
            art.set_linewidth(palette.LW)
    for b, c in zip(bp["boxes"], ["#6E6E6E", "#D3D3D3", "#6E6E6E"] * 2):
        b.set_facecolor(c)
    ax.set_xticks(pos)
    ax.set_xticklabels(["Bottom\n10%", "Middle\n80%", "Top\n10%"] * 2)
    ax.tick_params(axis="x", length=0)
    for x, t in [(1, r"$\Delta\mathrm{SE}$"), (4.6, DSE_NORM)]:
        ax.text(x, 1.0, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
    ax.set_ylabel("|Target|")
    pl.save(fig, fig_dir, "heteroscedasticity")


def plot_training_curves(hist: pd.DataFrame, fig_dir: Path, frozen_epochs: int = FROZEN_EPOCHS):
    """Training and validation loss per epoch, with the selected epoch."""
    best = hist.loc[hist["val_loss"].idxmin()]
    print(f"Best validation loss {best['val_loss']:.4f} at epoch {best['epoch']:.0f} of {len(hist)}")
    fig = pl.canvas(6.0, 1.95)
    ax = pl.axes(fig, 0.45, 0.45, 5.10, 1.40)
    ax.axvline(frozen_epochs + 0.5, color=palette.REF_GREY, linewidth=palette.REF_LW, linestyle="--", zorder=1)
    for col, c, label in [("train_loss", "#6E6E6E", "Training"), ("val_loss", palette.PASTL, "Validation")]:
        ax.plot(hist["epoch"], hist[col], color=c, linewidth=palette.LW, zorder=2)
        ax.text(hist["epoch"].iloc[-1] + 0.6, hist[col].iloc[-1], label, color=c, va="center", ha="left", clip_on=False)
    ax.scatter([best["epoch"]], [best["val_loss"]], s=MARKER_DOT, color="black", linewidths=0, zorder=3)
    ax.annotate(f"Best epoch {best['epoch']:.0f}", (best["epoch"], best["val_loss"]), xytext=(0, -3),
                textcoords="offset points", ha="center", va="top")
    ax.text(frozen_epochs + 1, 0.98, "Trunk unfrozen", transform=ax.get_xaxis_transform(), va="top", ha="left")
    ax.set_xlim(0, hist["epoch"].max())
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE, z-scored target)")
    pl.save(fig, fig_dir, "training_curves")


def load_training_history(path: str | Path) -> pd.DataFrame:
    """Per-epoch losses from a W&B history export (columns epoch, train/loss, val/loss)."""
    h = pd.read_csv(path).dropna(subset=["epoch"])[["epoch", "train/loss", "val/loss"]]
    h.columns = ["epoch", "train_loss", "val_loss"]
    return h.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pastl_predictions", help="PASTL predictions_all.pkl (all splits)")
    parser.add_argument("--enformer_predictions", help="Enformer Elastic Net predictions_all.pkl")
    parser.add_argument("--linear_predictions", help="Central Bin Linear predictions.pkl (test split)")
    parser.add_argument("--rna", help="rna_aligned_log2.csv from harmonize_rna_prot.py")
    parser.add_argument("--protein", help="prot_aligned.csv from harmonize_rna_prot.py")
    parser.add_argument("--training_history", default=None,
                        help="W&B history CSV of the PASTL run (epoch, train/loss, val/loss); plots the training curves")
    parser.add_argument("--output_dir", default="out/analysis/performance", help="(default: %(default)s)")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from the saved tables")
    args = parser.parse_args()

    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = ["test_predictions", "model_metrics", "model_comparison", "error_trend", "exemplar_genes",
             "unique_signal", "rna_correlations", "heteroscedasticity", "heteroscedasticity_tails"]

    if args.plot_only:
        t = {n: pd.read_csv(tab_dir / f"{n}.tsv", sep="\t") for n in names}
        t["test_predictions"] = t["test_predictions"].set_index("gene")
    else:
        missing = [a for a in ("pastl_predictions", "enformer_predictions", "linear_predictions", "rna", "protein")
                   if getattr(args, a) is None]
        if missing:
            parser.error("missing " + ", ".join(f"--{a}" for a in missing))
        rna, prot = pio.load_matrix(args.rna), pio.load_matrix(args.protein)
        rna_r = rna_protein_r(rna, prot)
        rna_r.to_csv(tab_dir / "rna_protein_r.tsv", sep="\t")
        t = {"test_predictions": test_predictions(pio.load_predictions(args.pastl_predictions),
                                                  pio.load_predictions(args.enformer_predictions),
                                                  pio.load_predictions(args.linear_predictions), rna_r)}
        df = t["test_predictions"]
        t["model_metrics"] = model_metrics(df)
        t["model_comparison"] = compare_models(df)
        t["error_trend"] = error_trend(df)
        t["exemplar_genes"] = exemplar_genes(df)
        t["unique_signal"] = unique_signal(df)
        t["rna_correlations"] = rna_correlations(df, rna, rna_r)
        t["heteroscedasticity"], t["heteroscedasticity_tails"] = heteroscedasticity(df)
        for n in names:
            t[n].to_csv(tab_dir / f"{n}.tsv", sep="\t", index=(n == "test_predictions"))

    palette.use_style()
    df = t["test_predictions"]
    plot_observed_vs_predicted(df, t["model_metrics"], fig_dir)
    plot_error_trend(df, t["error_trend"], fig_dir)
    plot_exemplars(t["exemplar_genes"], fig_dir)
    plot_unique_signal(df, t["unique_signal"], fig_dir)
    plot_rna_correlations(t["rna_correlations"], fig_dir)
    plot_heteroscedasticity(t["heteroscedasticity"], t["heteroscedasticity_tails"], fig_dir)
    if args.training_history:
        hist = load_training_history(args.training_history)
        hist.to_csv(tab_dir / "training_curves.tsv", sep="\t", index=False)
        plot_training_curves(hist, fig_dir)
    print(f"Saved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
