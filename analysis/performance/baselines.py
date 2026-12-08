r"""
Score simple baselines against PASTL on the held-out test genes.

Baselines, fitted on the training genes: ridge on naive sequence features of the
target transcript, base Enformer's predicted lung CAGE, and ridge on gene-set
membership.

Usage:
  python analysis/performance/baselines.py \
      --pastl_predictions out/predictions/<run_id>_best/predictions_all.pkl \
      --enformer_predictions out/predictions/enformer/predictions_all.pkl \
      --linear_predictions out/predictions/<linear_run_id>_best/predictions.pkl \
      --sequences_bed data/sequences_protein.bed \
      --fasta /path/to/GRCh38.d1.vd1.fa \
      --annotation out/analysis/attention/tables/transcript_annotation.tsv \
      --cage out/analysis/pwas/tables/enformer_reference.tsv \
      --gene_sets /path/to/Reactome_Pathways_2024.gmt /path/to/KEGG_2026.gmt \
                  /path/to/GO_Biological_Process_2026.gmt \
      --output_dir out/analysis/performance
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import io as pio
from analysis.shared import plotting as pl
from analysis.shared import stats

PROMOTER_HALF = 1000                   # bp either side of the TSS for promoter GC and CpG o/e
RIDGE_ALPHAS = np.logspace(-2, 4, 25)  # naive-feature ridge, chosen by 5-fold CV on the training genes
GENESET_ALPHAS = 10.0 ** np.arange(0, 6.5, 0.5)   # gene-set ridge, chosen on the validation genes
GENESET_SIZE = (15, 500)
N_BOOT = 2000
SEED = 0

CODONS = ["".join(c) for c in itertools.product("ACGT", repeat=3) if "".join(c) not in ("TAA", "TAG", "TGA")]
FEATURE_GROUPS = {"structure": ["log_gene_length", "exon_count", "log_len_utr5", "log_len_cds", "log_len_utr3"],
                  "gc": ["gc_utr5", "gc_cds", "gc_utr3", "gc_promoter", "cpg_oe_promoter", "gc3_cds"],
                  "codon": [f"codon_{c}" for c in CODONS]}
FEATURE_GROUPS["all"] = sum(FEATURE_GROUPS.values(), [])

LABELS = {"structure": "Length, exons", "gc": "GC, CpG", "codon": "Codon usage", "all": "All naive features",
          "cage": "Predicted\nCAGE", "linear": "Central Bin Linear", "enformer": "Enformer Elastic Net", "pastl": "PASTL"}
COLORS = {"structure": "#D3D3D3", "gc": "#B4B4B4", "codon": "#999999", "all": "#6E6E6E", "cage": "#7A7A7A",
          "linear": palette.CENTRAL_BIN, "enformer": palette.ENFORMER, "pastl": palette.PASTL}
FIG_W = 6.0


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def model_table(pastl: pd.DataFrame, enformer: pd.DataFrame, linear: pd.DataFrame) -> pd.DataFrame:
    """All-split target and predictions per gene (columns split, true, pastl, enformer, linear)."""
    df = pd.DataFrame({"split": pastl["split"], "true": pastl["true_label"], "pastl": pastl["prediction"]})
    df["enformer"] = enformer["prediction"].reindex(df.index)
    df["linear"] = linear["prediction"].reindex(df.index)   # test split only
    return df.dropna(subset=["enformer"])


def naive_features(annotation: pd.DataFrame, bed: pd.DataFrame, fasta: str | Path) -> pd.DataFrame:
    """Gene structure, GC/CpG and codon-usage features of each target transcript (annotation is 1-based, closed)."""
    from pyfaidx import Fasta
    fa = Fasta(str(fasta), sequence_always_upper=True)
    bed = bed.set_index("symbol")
    comp = str.maketrans("ACGTN", "TGCAN")

    def segs(s, e):
        if pd.isna(s) or pd.isna(e):
            return []
        return sorted(zip(map(int, str(s).split(",")), map(int, str(e).split(","))))

    def tx_seq(chrom, sg, strand):
        x = "".join(str(fa[chrom][s - 1:e]) for s, e in sg)
        return x.translate(comp)[::-1] if strand == "-" else x

    def gc(x):
        return (x.count("G") + x.count("C")) / len(x) if x else np.nan

    rows = []
    for _, r in annotation.iterrows():
        f = {"gene": r["Symbol"]}
        if r["Symbol"] in bed.index:
            b = bed.loc[r["Symbol"]]
            es = [int(v) for v in str(b["exonstarts"]).split(",") if v]
            ee = [int(v) for v in str(b["exonends"]).split(",") if v]
            f["log_gene_length"], f["exon_count"] = np.log10(max(ee) - min(es)), len(es)
        for reg, (sc, ec) in {"utr5": ("5UTRStarts", "5UTREnds"), "cds": ("CDSStarts", "CDSEnds"),
                              "utr3": ("3UTRStarts", "3UTREnds")}.items():
            x = tx_seq(r["Chrom"], segs(r[sc], r[ec]), r["Strand"])
            f[f"log_len_{reg}"], f[f"gc_{reg}"] = np.log10(1 + len(x)), gc(x)
            if reg == "cds":
                cds = x
        p = str(fa[r["Chrom"]][int(r["TSS"]) - PROMOTER_HALF:int(r["TSS"]) + PROMOTER_HALF])
        f["gc_promoter"] = gc(p)
        f["cpg_oe_promoter"] = (p.count("CG") * len(p) / (p.count("C") * p.count("G"))
                                if p.count("C") * p.count("G") else np.nan)
        cod = pd.Series([cds[i:i + 3] for i in range(0, len(cds) - len(cds) % 3, 3)], dtype=object).value_counts()
        tot = sum(cod.get(c, 0) for c in CODONS)
        for c in CODONS:
            f[f"codon_{c}"] = cod.get(c, 0) / tot if tot else np.nan
        f["gc3_cds"] = (sum(cod.get(c, 0) for c in CODONS if c[2] in "GC") / tot) if tot else np.nan
        rows.append(f)
    return pd.DataFrame(rows).set_index("gene")


def _score(y: np.ndarray, preds: dict, rng: np.random.Generator, **extra) -> pd.DataFrame:
    rows = []
    for k, p in preds.items():
        lo, hi = stats.bootstrap_r2_ci(y, p, N_BOOT, rng)
        rows.append({"predictor": k, **{n: v(k) if callable(v) else v for n, v in extra.items()}, "n_test": len(y),
                     "pearson": pearsonr(y, p)[0], "r2": r2_score(y, p), "r2_ci_lo": lo, "r2_ci_hi": hi})
    return pd.DataFrame(rows)


def naive_baseline(models: pd.DataFrame, features: pd.DataFrame, rng: np.random.Generator):
    """Ridge on each naive feature group (training genes) vs the three models on the test genes.

    Returns the score table and the test-gene predictions.
    """
    d = models.join(features, how="inner")
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"].dropna(subset=["linear"])
    preds = {}
    for g, cols in FEATURE_GROUPS.items():
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS, cv=5))
        preds[g] = m.fit(tr[cols], tr["true"]).predict(te[cols])
    preds.update({m: te[m].to_numpy() for m in ("linear", "enformer", "pastl")})
    y, p = te["true"].to_numpy(), te["pastl"].to_numpy()
    tab = _score(y, preds, rng, n_features=lambda k: len(FEATURE_GROUPS.get(k, [])), n_train=len(tr))
    tab["partial_r_pastl_given_naive"] = stats.partial_r(p, y, preds["all"])
    tab["partial_r_naive_given_pastl"] = stats.partial_r(preds["all"], y, p)
    print(f"Naive-feature ridge ({len(tr):,} train -> {len(te):,} test genes)")
    print(tab.round(4).to_string(index=False))
    return tab, pd.DataFrame(preds, index=te.index).assign(true=y)


def cage_baseline(models: pd.DataFrame, cage: pd.DataFrame, rng: np.random.Generator):
    """Predicted lung CAGE, mapped to the target by least squares on the training genes, vs the three models."""
    c = cage.drop_duplicates("TARGET_SYMBOL").set_index("TARGET_SYMBOL")["REF_LOG2"].rename("cage")
    d = models.join(c, how="inner")
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"].dropna(subset=["linear"])
    slope, icpt = np.polyfit(tr["cage"], tr["true"], 1)
    y, p = te["true"].to_numpy(), te["pastl"].to_numpy()
    preds = {"cage": slope * te["cage"].to_numpy() + icpt, **{m: te[m].to_numpy() for m in ("linear", "enformer", "pastl")}}
    tab = _score(y, preds, rng)
    tab["partial_r_pastl_given_cage"] = stats.partial_r(p, y, te["cage"].to_numpy())
    tab["partial_r_cage_given_pastl"] = stats.partial_r(te["cage"].to_numpy(), y, p)
    tab["pearson_raw_cage"] = pearsonr(y, te["cage"])[0]
    print(f"Predicted lung CAGE ({len(te):,} test genes; map fitted on {len(tr):,} train genes)")
    print(tab.round(4).to_string(index=False))
    return tab, pd.DataFrame(preds, index=te.index).assign(true=y, cage_raw=te["cage"].to_numpy())


def read_gmt(path: str | Path, universe: set, size: tuple = GENESET_SIZE) -> dict:
    """Gene sets from a .gmt file, restricted to the universe and to size[0]-size[1] genes."""
    sets = {}
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        genes = sorted(set(parts[2:]) & universe)
        if size[0] <= len(genes) <= size[1]:
            sets[f"{Path(path).stem}: {parts[0]}"] = genes
    return sets


def geneset_baseline(models: pd.DataFrame, gmt_paths: list) -> pd.DataFrame:
    """Ridge on gene-set membership (training genes, penalty chosen on validation genes) vs PASTL on test genes."""
    sets = {}
    for path in gmt_paths:
        sets.update(read_gmt(path, set(models.index)))
    names, idx = sorted(sets), {g: i for i, g in enumerate(models.index)}
    X = np.zeros((len(models), len(names)), dtype=np.float32)
    for j, s in enumerate(names):
        X[[idx[g] for g in sets[s]], j] = 1
    tr, va, te = [(models["split"] == s).to_numpy() for s in ("train", "valid", "test")]
    y = models["true"].to_numpy()
    Xc, ym = X - X[tr].mean(0), y[tr].mean()
    w, V = np.linalg.eigh(Xc[tr].T @ Xc[tr])   # one eigendecomposition for every penalty
    Vb = V.T @ (Xc[tr].T @ (y[tr] - ym))
    best = max(((r2_score(y[va], Xc[va] @ (V @ (Vb / (w + a))) + ym), a) for a in GENESET_ALPHAS))
    base = Xc @ (V @ (Vb / (w + best[1]))) + ym
    p = models["pastl"].to_numpy()
    out = pd.DataFrame([{"n_sets": len(names), "alpha": best[1], "test_coverage": float(np.mean(X[te].sum(1) > 0)),
                         "r2": r2_score(y[te], base[te]), "pearson": np.corrcoef(y[te], base[te])[0, 1],
                         "r2_pastl": r2_score(y[te], p[te]),
                         "partial_r_pastl_given_genesets": stats.partial_r(p[te], y[te], base[te]),
                         "partial_r_genesets_given_pastl": stats.partial_r(base[te], y[te], p[te])}])
    print(f"Gene-set ridge ({len(names):,} sets, alpha {best[1]:g})")
    print(out.round(4).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _residual_pair(fig, x0: float, p, y, base, base_color, base_label):
    """Two residual squares: PASTL given the baseline, and the baseline given PASTL."""
    axs = []
    for k, (a, b, col, xlab, ylab) in enumerate(
            [(stats.residual(p, base), stats.residual(y, base), palette.PASTL, "PASTL residual", "Protein residual"),
             (stats.residual(base, p), stats.residual(y, p), base_color, base_label, None)]):
        ax = pl.axes(fig, x0 + k * 0.72, 0.95, 0.66, 0.66)
        pl.scatter_fit(ax, a, b, col)
        ax.text(0.03, 0.03, "$r$ = " + pl.um(f"{np.corrcoef(a, b)[0, 1]:.3f}"), transform=ax.transAxes,
                va="bottom", ha="left")
        ax.set_xlabel(xlab)
        if ylab:
            ax.set_ylabel(ylab)
        axs.append(ax)
    yl = (min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs))
    for ax in axs:
        ax.set_ylim(yl)
    axs[1].tick_params(axis="y", labelleft=False)


def _r2_errorbar(ax, x, row, horizontal):
    err = [[row["r2"] - row["r2_ci_lo"]], [row["r2_ci_hi"] - row["r2"]]]
    kw = dict(color="black", linewidth=palette.LW, capsize=0, zorder=3)
    if horizontal:
        ax.errorbar(row["r2"], x, xerr=err, **kw)
    else:
        ax.errorbar(x, row["r2"], yerr=err, **kw)


def plot_naive_baseline(tab: pd.DataFrame, preds: pd.DataFrame, fig_dir: Path):
    """Naive-feature prediction vs target, held-out R^2 by predictor, residual scatters."""
    fig = pl.canvas(FIG_W, 2.15)
    ax = pl.axes(fig, 0.45, 0.45, 1.30, 1.45)
    y = preds["true"].to_numpy()
    pl.scatter_fit(ax, y, preds["all"].to_numpy(), COLORS["all"])
    a = tab.set_index("predictor").loc["all"]
    ax.text(0.03, 0.97, "$R^2$ = " + pl.um(f"{a['r2']:.3f}") + "\n$r$ = " + pl.um(f"{a['pearson']:.3f}"),
            transform=ax.transAxes, va="top", ha="left")
    ax.set_xlabel("Observed protein level")
    ax.set_ylabel("Naive-feature prediction")

    ax = pl.axes(fig, 2.95, 0.45, 1.20, 1.45)
    for j, row in tab.iloc[::-1].reset_index(drop=True).iterrows():
        ax.barh(j, row["r2"], height=0.6, color=COLORS[row["predictor"]], alpha=palette.MODEL_ALPHA, zorder=2)
        _r2_errorbar(ax, j, row, horizontal=True)
    ax.axvline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels([LABELS[k] for k in tab["predictor"][::-1]])
    ax.set_ylim(-0.6, len(tab) - 0.4)
    ax.set_xlabel("Held-out $R^2$")
    ax.tick_params(axis="y", length=0)
    pl.zero_fmt(ax, "x")

    _residual_pair(fig, 4.60, preds["pastl"].to_numpy(), y, preds["all"].to_numpy(), COLORS["all"], "Naive residual")
    pl.save(fig, fig_dir, "naive_baseline")


def plot_cage_baseline(tab: pd.DataFrame, preds: pd.DataFrame, fig_dir: Path):
    """Predicted lung CAGE vs target, held-out R^2 by predictor, residual scatters."""
    fig = pl.canvas(FIG_W, 2.15)
    ax = pl.axes(fig, 0.45, 0.45, 1.40, 1.45)
    y, cage = preds["true"].to_numpy(), preds["cage_raw"].to_numpy()
    pl.scatter_fit(ax, y, cage, COLORS["cage"])
    a = tab.set_index("predictor").loc["cage"]
    ax.text(0.97, 0.97, "$R^2$ = " + pl.um(f"{a['r2']:.3f}") + "\n$r$ = " + pl.um(f"{a['pearson_raw_cage']:.3f}"),
            transform=ax.transAxes, va="top", ha="right")
    ax.set_xlabel("Observed protein level")
    ax.set_ylabel("Predicted lung CAGE (log$_2$)")

    ax = pl.axes(fig, 2.35, 0.45, 1.80, 1.45)
    for j, row in tab.reset_index(drop=True).iterrows():
        ax.bar(j, row["r2"], width=0.55, color=COLORS[row["predictor"]], alpha=palette.MODEL_ALPHA, zorder=2)
        _r2_errorbar(ax, j, row, horizontal=False)
    ax.axhline(0, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    ax.set_xticks(range(len(tab)))
    ax.set_xticklabels([LABELS[k].replace(" Bin ", " Bin\n").replace(" Elastic", "\nElastic") for k in tab["predictor"]])
    ax.set_xlim(-0.6, len(tab) - 0.4)
    ax.set_ylabel("Held-out $R^2$")
    ax.tick_params(axis="x", length=0)
    pl.zero_fmt(ax)

    _residual_pair(fig, 4.60, preds["pastl"].to_numpy(), y, cage, COLORS["cage"], "CAGE residual")
    pl.save(fig, fig_dir, "predicted_cage")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pastl_predictions", help="PASTL predictions_all.pkl (all splits)")
    parser.add_argument("--enformer_predictions", help="Enformer Elastic Net predictions_all.pkl")
    parser.add_argument("--linear_predictions", help="Central Bin Linear predictions.pkl (test split)")
    parser.add_argument("--sequences_bed", default="data/sequences_protein.bed", help="(default: %(default)s)")
    parser.add_argument("--fasta", help="Reference genome FASTA (with .fai)")
    parser.add_argument("--annotation", help="Transcript annotation TSV from extract_attention.py")
    parser.add_argument("--naive_features", help="Saved naive_features.tsv, in place of --fasta and --annotation")
    parser.add_argument("--cage", help="enformer_reference.tsv from enformer_reference.py")
    parser.add_argument("--gene_sets", nargs="+", help="Gene-set libraries (.gmt)")
    parser.add_argument("--output_dir", default="out/analysis/performance", help="(default: %(default)s)")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from the saved tables")
    args = parser.parse_args()

    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = ["naive_baseline", "naive_baseline_predictions", "cage_baseline", "cage_baseline_predictions"]

    if args.plot_only:
        t = {n: pd.read_csv(tab_dir / f"{n}.tsv", sep="\t") for n in names}
    else:
        req = ["pastl_predictions", "enformer_predictions", "linear_predictions", "cage", "gene_sets"]
        if not args.naive_features:
            req += ["fasta", "annotation"]
        missing = [a for a in req if getattr(args, a) is None]
        if missing:
            parser.error("missing " + ", ".join(f"--{a}" for a in missing))
        models = model_table(pio.load_predictions(args.pastl_predictions), pio.load_predictions(args.enformer_predictions),
                             pio.load_predictions(args.linear_predictions))
        if args.naive_features:
            feats = pd.read_csv(args.naive_features, sep="\t", index_col=0)
        else:
            feats = naive_features(pd.read_csv(args.annotation, sep="\t"), pd.read_csv(args.sequences_bed, sep="\t"),
                                   args.fasta)
            feats.to_csv(tab_dir / "naive_features.tsv", sep="\t")
        rng = np.random.default_rng(SEED)
        t = {}
        t["naive_baseline"], t["naive_baseline_predictions"] = naive_baseline(models, feats, rng)
        t["cage_baseline"], t["cage_baseline_predictions"] = cage_baseline(models, pd.read_csv(args.cage, sep="\t"), rng)
        geneset_baseline(models, args.gene_sets).to_csv(tab_dir / "geneset_baseline.tsv", sep="\t", index=False)
        for n in names:
            t[n].to_csv(tab_dir / f"{n}.tsv", sep="\t", index=n.endswith("predictions"))

    palette.use_style()
    plot_naive_baseline(t["naive_baseline"], t["naive_baseline_predictions"], fig_dir)
    plot_cage_baseline(t["cage_baseline"], t["cage_baseline_predictions"], fig_dir)
    print(f"Saved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
