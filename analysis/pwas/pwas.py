r"""
Variant prioritization and PWAS results: where each model's top-ranked GWAS
variants fall, how they overlap the genome-wide significant variants, and the PWAS
run on each priority set.

Variants are ranked by distance-corrected |score| (build_priority_sets.py).
Significance is BH-FDR q < 0.05. GWAS loci merge significant variants (p < 5e-8)
closer than 1 Mb and are named after the nearest McKay et al. 2017 lead SNP.

Usage:
  python analysis/pwas/pwas.py \
      --priority_dir out/analysis/pwas/priority_snvs \
      --results_dir out/analysis/pwas/results \
      --results_1kg_dir out/analysis/pwas/results_1000genomes \
      --models_dir out/analysis/pwas/models \
      --gwas_vcf /path/to/ebi-a-GCST004744.vcf.gz \
      --mckay /path/to/mckay2017_table2.csv \
      --drugbank /path/to/drugbank_targets.csv \
      --gwas_catalog /path/to/gwas-catalog-download-associations-alt-full.tsv \
      --annotated_manifest out/predictions/variants/gwas_manifest_annotated.tsv \
      --pastl_gwas out/predictions/<run_id>_best/variants/gwas.tsv \
      --enformer_reference out/analysis/pwas/enformer_reference.tsv \
      --output_dir out/analysis/pwas

  The consequence-class plot needs --annotated_manifest, --pastl_gwas and
  --enformer_reference. Add --plot_only to redraw the figures from the saved tables.
"""
import argparse
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from pycirclize import Circos
from scipy.stats import beta, chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import plotting as pl, stats

MODELS       = ["enf", "pastl"]
MODEL_LABEL  = {"pastl": "PASTL", "enf": "Enformer"}
MODEL_COLORS = {"pastl": palette.PASTL, "enf": palette.ENFORMER}
MODEL_SET    = {"pastl": "pastl", "enf": "enformer"}   # prefix of the priority sets and PWAS conditions
BASELINE_COLOR = "#8C8C8C"                            # PWAS on all variants (no prioritization)
COND_COLOR   = {**MODEL_COLORS, "baseline": BASELINE_COLOR}
FILL_ALPHA   = 0.6
KEY          = ["CHROM", "POS", "REF", "ALT"]

GWAS_SIG    = 5e-8
THRESHOLDS  = {"250K": 250_000, "500K": 500_000, "1M": 1_000_000}
PROMOTER_BP = 2_000            # promoter window: TSS +-2 kb
LOCUS_GAP_BP      = 1_000_000  # significant variants closer than this are one locus
LOCUS_NAME_TOL_BP = 3_000_000  # max distance between a McKay lead SNP (GRCh37) and the locus it names
LOCUS_PAD_BP      = 500_000    # a gene is at a GWAS locus when its TSS is within this of the locus
SIG_COL     = "sig_fdr"
CV_MIN      = 0.01             # cv R2 filter of the PWAS (genes above it are tested)

# PWAS conditions, top row first: (result folder, row label, colour key)
CONDITIONS = ([("all", "All variants", "baseline")]
              + [(f"{MODEL_SET[m]}_{t}", f"{MODEL_LABEL[m]} {t}", m) for m in MODELS[::-1] for t in THRESHOLDS])
COND_NAME = {"pastl": "PASTL", "enf": "Enformer", "baseline": "All variants"}

LUNG_TERMS = ["lung cancer", "lung carcinoma", "lung adenocarcinoma",
              "non-small cell lung", "squamous cell lung", "small cell lung"]

# VEP consequence classes, most to least severe (as gwas_config.py)
CLASS_ORDER = ["stop/frameshift", "splice", "missense", "inframe_indel", "5'UTR", "upstream/promoter",
               "regulatory", "synonymous", "intronic", "3'UTR", "downstream", "intergenic", "other"]
CLASS_LABEL = {"5'UTR": "5′UTR", "3'UTR": "3′UTR", "stop/frameshift": "Stop/frameshift", "splice": "Splice",
               "missense": "Missense", "inframe_indel": "In-frame indel", "upstream/promoter": "Upstream/promoter",
               "regulatory": "Regulatory", "synonymous": "Synonymous", "intronic": "Intronic",
               "downstream": "Downstream", "intergenic": "Intergenic", "other": "Other"}
MIN_CLASS_N = 10

QQ_N_BOOT, SEED = 1000, 0      # bootstrap resamples (genes) for the lambda_GC 95% CI

# Circos
CIRCOS_RINGS    = ["250K", "500K", "1M"]   # scatter rings, outermost first
CIRCOS_OPEN_DEG = 16                       # opening at the top for the ring labels
CIRCOS_CHR_BG   = ["#EBEBEB", "#F5F5F5"]
GWAS_RED        = "#D62828"
GWAS_MARK_BP    = 7_000_000                # drawn width of a GWAS locus
LABEL_MIN_SEP_RAD = 0.05                   # min angular separation of neighbouring gene labels
LABEL_CW_OFFSET   = 0.06                   # labels start this far clockwise of their gene (radians)
CIRCOS_VMAX_CAP = 7.0                      # -log10(p) at the top of a ring
CIRCOS_MARKER_A, CIRCOS_ALPHA = 5.0, 0.4
CIRCOS_HIT_A, CIRCOS_HIT_EDGE = 7.5, 0.3
HG38_CHROM_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468,
}
R_CHR, R_GWAS = (30.0, 35.5), (37.5, 40.5)
R_SCAT = {"1M": (43.0, 60.0), "500K": (61.6, 78.6), "250K": (80.2, 97.2)}
R_LABEL = 103.2

# Hit grid
GRID_DROP_UNTESTED = True      # drop genes untested in every prioritized set (all kept in the table)
DOT_R  = (0.15, 0.42)          # dot radius (cell units) at q = 0.05 and at q <= 10^-Q_FULL
Q_FULL = 6.0
ANN_ROWS = ["GWAS locus", "GWAS Catalog", "DrugBank"]
ANN_H, ANN_SLIT_H, ANN_GAP = 0.46, 0.22, 0.30   # in cells
CV_CMAP_MAX = 0.20
CV_CMAP = LinearSegmentedColormap.from_list("cv_r2", ["#FFFFFF", "#404040"])
UNTESTED = "#E9E9E9"

# Panel sizes (inches)
CIRCOS_D  = 4.341
GRID_CELL = 0.212
BAR_SIDE  = 1.464
VENN_W, VENN_H = 4.442, 1.393


# ---------------------------------------------------------------------------
# Variants and GWAS loci
# ---------------------------------------------------------------------------
def load_genes(bed_path) -> pd.DataFrame:
    """Per gene symbol: chromosome, TSS (window centre) and gene body (first exon start to last exon end)."""
    bed = pd.read_csv(bed_path, sep="\t", usecols=["chrom", "start", "end", "symbol", "exonstarts", "exonends"])
    return pd.DataFrame({
        "chrom": bed["chrom"].to_numpy(),
        "tss": ((bed["start"] + bed["end"]) // 2).to_numpy(),
        "gb_start": [min(int(x) for x in str(v).split(",") if x) for v in bed["exonstarts"]],
        "gb_end": [max(int(x) for x in str(v).split(",") if x) for v in bed["exonends"]]},
        index=bed["symbol"].to_numpy())


def load_ranked_variants(priority_dir, genes: pd.DataFrame) -> dict:
    """Each model's variants from build_priority_sets.py, with their rank (distance-corrected and raw) and
    region of the target gene (promoter, gene body, outside)."""
    dt = {"CHROM": "category", "POS": "int32", "REF": "category", "ALT": "category", "gene_symbol": "category",
          "residualized_score": "float64", "raw_score": "float64", "distance_to_tss": "int64", "P_VALUE": "float64"}
    scored = {}
    for m in MODELS:
        df = pd.read_csv(Path(priority_dir) / f"{MODEL_SET[m]}_all_variants.tsv", sep="\t", usecols=list(dt), dtype=dt)
        df["rank"] = np.arange(len(df))   # the table is sorted by residualized score
        df["rank_raw"] = df["raw_score"].rank(method="first", ascending=False).astype(np.int64) - 1
        gb = genes.reindex(df["gene_symbol"].astype(str))
        pos = df["POS"].to_numpy()
        inside = (pos > gb["gb_start"].to_numpy()) & (pos <= gb["gb_end"].to_numpy())   # exon starts 0-based, POS 1-based
        df["region"] = np.where(df["distance_to_tss"] <= PROMOTER_BP, "promoter", np.where(inside, "gene_body", "outside"))
        scored[m] = df
        print(f"[data] {MODEL_LABEL[m]}: {len(df):,} variants")
    for c in ["CHROM", "REF", "ALT", "gene_symbol"]:
        cats = sorted(set().union(*[set(d[c].cat.categories) for d in scored.values()]))
        for d in scored.values():
            d[c] = d[c].cat.set_categories(cats)
    return scored


def merge_models(scored: dict) -> pd.DataFrame:
    """Variants scored by both models, with each model's ranks and GWAS significance."""
    var = scored["pastl"][KEY + ["P_VALUE", "rank", "rank_raw"]].rename(
        columns={"rank": "rank_pastl", "rank_raw": "rank_raw_pastl"}).merge(
        scored["enf"][KEY + ["rank", "rank_raw"]].rename(columns={"rank": "rank_enf", "rank_raw": "rank_raw_enf"}),
        on=KEY, how="inner")
    var["sig"] = var["P_VALUE"] < GWAS_SIG
    return var


def gwas_loci(sig: pd.DataFrame, mckay_path, gwas_vcf) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge the significant variants into loci and name each after the nearest McKay et al. 2017 lead SNP."""
    s = sig.assign(chrom=sig["CHROM"].astype(str)).sort_values(["chrom", "POS"])
    s["locus"] = ((s["chrom"] != s["chrom"].shift()) | (s["POS"].diff() > LOCUS_GAP_BP)).cumsum()
    loci = (s.groupby("locus").agg(chrom=("chrom", "first"), start=("POS", "min"), end=("POS", "max"),
                                   n_sig=("POS", "size"), min_p=("P_VALUE", "min")).reset_index())
    loci["lead_pos"] = s.loc[s.groupby("locus")["P_VALUE"].idxmin(), "POS"].to_numpy()
    loci["name"] = ""
    mckay = pd.read_csv(mckay_path).rename(columns={"rs number": "rsid", "Gene": "gene"})
    rsids, lead37 = set(mckay["rsid"].astype(str)), {}
    with gzip.open(gwas_vcf, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            chrom, pos, rsid, _ = line.split("\t", 3)
            if rsid in rsids:
                lead37[rsid] = (f"chr{chrom}", int(pos))
    for rsid, gene in zip(mckay["rsid"].astype(str), mckay["gene"].astype(str)):
        if rsid not in lead37:
            continue
        cand = loci[loci["chrom"] == lead37[rsid][0]]
        if cand.empty:
            continue
        dist = (cand["lead_pos"] - lead37[rsid][1]).abs()
        if dist.min() <= LOCUS_NAME_TOL_BP:
            i = dist.idxmin()
            loci.loc[i, "name"] = gene if not loci.loc[i, "name"] else f"{loci.loc[i, 'name']}/{gene}"
    return loci, s.drop(columns="chrom").sort_index()


def gene_body_share(scored: dict) -> pd.DataFrame:
    """Share of each model's top-ranked variants in the promoter, gene body and outside, vs all variants."""
    rows = []
    for m in MODELS:
        d = scored[m]
        bg = d["region"].value_counts(normalize=True)
        for t, k in {"All": None, **THRESHOLDS}.items():
            frac = (d["region"] if k is None else d.loc[d["rank"] < k, "region"]).value_counts(normalize=True)
            rows.append({"model": m, "threshold": t, "n_variants": len(d) if k is None else k,
                         **{f"frac_{r}": frac.get(r, 0.0) for r in ["promoter", "gene_body", "outside"]},
                         **{f"log2_vs_all_{r}": np.log2(frac.get(r, np.nan) / bg[r])
                            for r in ["promoter", "gene_body", "outside"]}})
    return pd.DataFrame(rows)


def gwas_enrichment(sig: pd.DataFrame, n_var: int, n_loci: int) -> pd.DataFrame:
    """Significant variants among each model's top-ranked sets, by distance-corrected and raw ranking."""
    rows, n_sig = [], len(sig)
    for ranking, suffix in [("distance-corrected", ""), ("raw", "raw_")]:
        for m in MODELS:
            for t, k in THRESHOLDS.items():
                top = sig[sig[f"rank_{suffix}{m}"] < k]
                expected = k * n_sig / n_var
                rows.append({"ranking": ranking, "model": m, "threshold": t, "top_k": k, "sig_hits": len(top),
                             "expected": expected, "fold_enrichment": len(top) / expected,
                             "loci_with_a_hit": top["locus"].nunique(), "n_loci": n_loci,
                             "n_variants": n_var, "n_sig": n_sig})
    return pd.DataFrame(rows)


def top_set_overlap(var: pd.DataFrame) -> pd.DataFrame:
    """Significant variants in the top-ranked set of PASTL only, both models, or Enformer only."""
    rows = []
    for t, k in THRESHOLDS.items():
        in_p, in_e = var["rank_pastl"] < k, var["rank_enf"] < k
        rows.append({"threshold": t, "top_k": k,
                     "sig_pastl_only": int((in_p & ~in_e & var["sig"]).sum()),
                     "sig_shared": int((in_p & in_e & var["sig"]).sum()),
                     "sig_enf_only": int((~in_p & in_e & var["sig"]).sum()),
                     "all_shared": int((in_p & in_e).sum()),
                     "all_jaccard": (in_p & in_e).sum() / (in_p | in_e).sum()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PWAS results
# ---------------------------------------------------------------------------
def load_pwas(results_dir, genes: pd.DataFrame) -> dict:
    """pwas_results.tsv of every condition found under results_dir, indexed by gene."""
    pwas = {}
    for key, _, _ in CONDITIONS:
        path = Path(results_dir) / key / "pwas_results.tsv"
        if not path.exists():
            print(f"[pwas] {key}: not found, left out ({path})")
            continue
        df = pd.read_csv(path, sep="\t").dropna(subset=["p_value"])
        df["chrom"] = df["gene_symbol"].map(genes["chrom"])
        df["tss"] = df["gene_symbol"].map(genes["tss"])
        df["neg_log10_p"] = -np.log10(df["p_value"].clip(lower=1e-300))
        pwas[key] = df.set_index("gene_symbol")
    return pwas


def condition_summary(pwas: dict) -> pd.DataFrame:
    return pd.DataFrame([{"condition": k, "n_tested": len(df), "n_sig_fdr": int(df[SIG_COL].sum()),
                          "max_p_sig_fdr": df.loc[df[SIG_COL], "p_value"].max(), "median_cv_r2": df["cv_r2"].median()}
                         for k, df in pwas.items()])


def annotation_sets(drugbank_path, catalog_path) -> tuple[set, set]:
    """DrugBank target genes and GWAS Catalog lung-cancer genes."""
    drugbank_path = Path(drugbank_path)
    db = pd.read_csv(drugbank_path, sep="\t" if drugbank_path.suffix == ".tsv" else ",", low_memory=False)
    db_col = next(c for c in ["Gene Name", "Hugo_Symbol", "gene_symbol", "symbol", "Gene"] if c in db.columns)
    gc = pd.read_csv(catalog_path, sep="\t", usecols=["MAPPED_TRAIT", "MAPPED_GENE"], low_memory=False)
    gc = gc[gc["MAPPED_TRAIT"].fillna("").str.lower().apply(lambda s: any(term in s for term in LUNG_TERMS))]
    catalog = {g.strip() for v in gc["MAPPED_GENE"].dropna() for g in re.split(r"[,\-]", v)
               if g.strip() and g.strip().lower() != "intergenic"}
    return set(db[db_col].dropna().astype(str)), catalog


def hit_grid(pwas: dict, genes: pd.DataFrame, loci: pd.DataFrame, drug_targets: set, catalog_genes: set) -> pd.DataFrame:
    """Genes significant in at least one condition (most conditions first), their status in every condition,
    GWAS locus, GWAS Catalog and DrugBank membership, and median cv R2."""
    n_sig = pd.concat([df.index[df[SIG_COL]].to_series() for df in pwas.values()]).value_counts()
    hits = sorted(n_sig.index, key=lambda g: (-n_sig[g], g))

    def at_locus(g):
        c, t = genes["chrom"].get(g), genes["tss"].get(g)
        hit = loci[(loci["chrom"] == c) & (loci["start"] - LOCUS_PAD_BP <= t) & (t <= loci["end"] + LOCUS_PAD_BP)]
        return "" if hit.empty else (hit["name"].iloc[0] or f"{c}:{hit['lead_pos'].iloc[0]:,}")

    rows = []
    for g in hits:
        row = {"gene": g, "chrom": genes["chrom"].get(g), "tss": genes["tss"].get(g), "gwas_locus": at_locus(g),
               "gwas_catalog": g in catalog_genes, "drugbank": g in drug_targets,
               "median_cv_r2": np.median([df.loc[g, "cv_r2"] for df in pwas.values() if g in df.index])}
        for key, _, _ in CONDITIONS:
            df = pwas.get(key)
            tested = df is not None and g in df.index
            row[f"{key}_p"] = df.loc[g, "p_value"] if tested else np.nan
            row[f"{key}_q"] = df.loc[g, "q_fdr"] if tested else np.nan
            row[f"{key}_status"] = "untested" if not tested else "sig" if df.loc[g, SIG_COL] else "ns"
        rows.append(row)
    return pd.DataFrame(rows).set_index("gene")


def ld_sensitivity_grid(grid: pd.DataFrame, pwas_1kg: dict) -> pd.DataFrame:
    """The hit grid's genes with q and status from the PWAS with 1000 Genomes EUR LD."""
    g1 = grid.copy()
    for key, _, _ in CONDITIONS:
        df = pwas_1kg.get(key)
        tested = pd.Series([df is not None and g in df.index for g in g1.index], index=g1.index)
        g1[f"{key}_q"] = [df.loc[g, "q_fdr"] if t else np.nan for g, t in tested.items()]
        g1[f"{key}_status"] = ["untested" if not t else "sig" if df.loc[g, SIG_COL] else "ns" for g, t in tested.items()]
    return g1


def _lambda_gc(p) -> float:
    return float(np.median(chi2.isf(p, 1)) / chi2.ppf(0.5, 1))


def gc_table(pwas: dict, ld_ref: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genomic-control sensitivity per condition: chi2 / max(lambda, 1), BH on the corrected P."""
    rows, summary, rng = [], [], np.random.default_rng(SEED)
    for key, _, _ in CONDITIONS:
        if key not in pwas:
            continue
        df = pwas[key]
        p = df["p_value"].to_numpy()
        lam = _lambda_gc(p)
        lo, hi = np.percentile([_lambda_gc(rng.choice(p, len(p))) for _ in range(QQ_N_BOOT)], [2.5, 97.5])
        p_gc = chi2.sf(chi2.isf(p, 1) / max(lam, 1.0), 1)
        q_gc = stats.bh(p_gc)
        rows.append(pd.DataFrame({"ld_reference": ld_ref, "condition": key, "gene_symbol": df.index,
                                  "z_score": df["z_score"].to_numpy(), "p_value": p, "q_fdr": df["q_fdr"].to_numpy(),
                                  "sig_fdr": df[SIG_COL].to_numpy(), "lambda_gc": lam, "p_gc": p_gc, "q_fdr_gc": q_gc,
                                  "sig_fdr_gc": q_gc < 0.05}))
        summary.append({"ld_reference": ld_ref, "condition": key, "n_tested": len(p), "lambda_gc": lam,
                        "lambda_gc_ci_lo": lo, "lambda_gc_ci_hi": hi, "n_sig_fdr": int(df[SIG_COL].sum()),
                        "n_sig_fdr_gc": int((q_gc < 0.05).sum()), "sig_fdr_gc_genes": ",".join(df.index[q_gc < 0.05])})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summary)


def consequence_effects(scored: dict, manifest_path, pastl_gwas, enformer_reference) -> pd.DataFrame:
    """Distance-corrected |effect| by VEP consequence class, in SDs of each model's reference predictions:
    |residual| of |score| on log10(distance to TSS + 1), fitted on the annotated variants."""
    pastl_ref = (pd.read_csv(pastl_gwas, sep="\t", usecols=["TARGET_GENE", "WT_PRED_Z"])
                 .groupby("TARGET_GENE")["WT_PRED_Z"].first())
    enf_ref = pd.read_csv(enformer_reference, sep="\t").set_index("TARGET_GENE")["REF_LOG2"]
    pred_sd = {"pastl": float(pastl_ref.std(ddof=1)), "enf": float(enf_ref.reindex(pastl_ref.index.astype(str)).std(ddof=1))}
    print("SD of the reference predictions:", {MODEL_LABEL[m]: round(pred_sd[m], 4) for m in MODELS},
          f"({len(pastl_ref):,} genes)")
    ann = pd.read_csv(manifest_path, sep="\t", usecols=KEY + ["TARGET_SYMBOL", "consequence_class"],
                      dtype={"CHROM": "category", "POS": "int32", "REF": "category", "ALT": "category",
                             "TARGET_SYMBOL": "category", "consequence_class": "category"})
    ann = ann.rename(columns={"TARGET_SYMBOL": "gene_symbol"}).drop_duplicates(KEY + ["gene_symbol"])
    rows = []
    for m in MODELS:
        d = scored[m][KEY + ["gene_symbol", "raw_score", "distance_to_tss"]]
        for c in ["CHROM", "REF", "ALT", "gene_symbol"]:
            d = d.astype({c: str})
        d = d.merge(ann.astype({c: str for c in ["CHROM", "REF", "ALT", "gene_symbol"]}),
                    on=KEY + ["gene_symbol"], how="left")
        d = d[d["consequence_class"].notna() & (d["consequence_class"] != "unannotated")]
        x = np.log10(d["distance_to_tss"].to_numpy() + 1)
        slope, intercept = np.polyfit(x, d["raw_score"].to_numpy(), 1)
        d = d.assign(effect=(d["raw_score"] - (intercept + slope * x)).abs() / pred_sd[m])
        s = (d.groupby("consequence_class", observed=True)["effect"]
             .agg(n="size", median="median", q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75)).reset_index())
        rows.append(s.assign(model=m))
    cons = pd.concat(rows, ignore_index=True)
    n = cons.pivot(index="consequence_class", columns="model", values="n")
    keep = [c for c in CLASS_ORDER if c in n.index and (n.loc[c] >= MIN_CLASS_N).all()]
    return cons[cons["consequence_class"].isin(keep)]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _model_legend(ax, alpha=FILL_ALPHA, **kw):
    ax.legend(handles=[patches.Patch(facecolor=MODEL_COLORS[m], edgecolor="none", alpha=alpha, label=MODEL_LABEL[m])
                       for m in MODELS[::-1]], frameon=False, borderaxespad=0, handletextpad=0.4,
              handlelength=0.8, handleheight=0.8, borderpad=0, **kw)


def _bar_pairs(ax, table, value_col, label_col, fmt, dy):
    bar_w, off = 0.22, 0.13
    for j, m in enumerate(MODELS):
        r = table[table["model"] == m].set_index("threshold").loc[list(THRESHOLDS)]
        xs = np.arange(len(THRESHOLDS)) + (-off if j == 0 else off)
        ax.bar(xs, r[value_col], width=bar_w, color=MODEL_COLORS[m], alpha=FILL_ALPHA, zorder=2)
        for xi, v, lab in zip(xs, r[value_col], r[label_col]):
            ax.text(xi, v + dy, fmt(lab), ha="center", va="bottom")
    ax.set_xticks(range(len(THRESHOLDS)))
    ax.set_xticklabels([f"Top {t}" for t in THRESHOLDS])
    ax.set_xlim(-0.55, len(THRESHOLDS) - 0.45)
    ax.tick_params(axis="x", length=0)


def plot_gene_body(regions: pd.DataFrame, fig_dir):
    """Share of each model's top-ranked variants inside the target gene's body."""
    r = regions.assign(pct=100 * regions["frac_gene_body"])
    gb_all = 100 * r.loc[r["threshold"] == "All", "frac_gene_body"].mean()
    fig = pl.canvas(BAR_SIDE + 0.9, BAR_SIDE + 0.6)
    ax = pl.axes(fig, 0.55, 0.30, BAR_SIDE, BAR_SIDE)
    _bar_pairs(ax, r, "pct", "pct", lambda v: f"{v:.0f}", 0.8)
    ax.axhline(gb_all, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    ax.text(len(THRESHOLDS) - 0.42, gb_all, "All\nvariants", ha="left", va="center", clip_on=False)
    ax.set_ylim(0, r["pct"].max() * 1.15)
    ax.set_ylabel("Top ranked variants within gene (%)")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
    ax.spines["left"].set_bounds(0, max(t for t in ax.get_yticks() if t <= ax.get_ylim()[1]))
    _model_legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1.5)
    pl.save(fig, fig_dir, "gene_body")


def _lens_area(r1, r2, d):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return np.pi * min(r1, r2) ** 2
    a1 = r1 ** 2 * np.arccos((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1))
    a2 = r2 ** 2 * np.arccos((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2))
    return a1 + a2 - 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))


def _venn_distance(r1, r2, area):
    lo, hi = abs(r1 - r2), r1 + r2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _lens_area(r1, r2, mid) > area else (lo, mid)
    return (lo + hi) / 2


def plot_top_set_overlap(overlap: pd.DataFrame, fig_dir):
    """Area-proportional Venns of the significant variants in each model's top-ranked set."""
    r_max = max(np.sqrt((overlap[a] + overlap["sig_shared"]).max() / np.pi) for a in ["sig_pastl_only", "sig_enf_only"])
    fig = pl.canvas(VENN_W + 0.4, VENN_H + 0.5)
    ax = pl.axes(fig, 0.2, 0.1, VENN_W, VENN_H)
    gap, x0 = 0.9, 0.0
    for _, o in overlap.iterrows():
        n_p, n_e = o["sig_pastl_only"] + o["sig_shared"], o["sig_enf_only"] + o["sig_shared"]
        r_p, r_e = np.sqrt(n_p / np.pi), np.sqrt(n_e / np.pi)
        d = _venn_distance(r_p, r_e, o["sig_shared"])
        c_p, c_e = x0 + r_p, x0 + r_p + d
        for (c, r), m in [((c_p, r_p), "pastl"), ((c_e, r_e), "enf")]:
            ax.add_patch(patches.Circle((c, 0), r, facecolor=MODEL_COLORS[m], edgecolor="none", alpha=FILL_ALPHA, zorder=2))
        for xx, v in [(((c_p - r_p) + (c_e - r_e)) / 2, o["sig_pastl_only"]),
                      (((c_e - r_e) + (c_p + r_p)) / 2, o["sig_shared"]),
                      (((c_p + r_p) + (c_e + r_e)) / 2, o["sig_enf_only"])]:
            ax.text(xx, 0, f"{v}", ha="center", va="center", fontsize=palette.FS_TICK, zorder=4)
        ax.text((x0 + c_e + r_e) / 2, -r_max - 1.2, f"Top {o['threshold']}", ha="center", va="top",
                fontsize=palette.FS_TICK)
        x0 = c_e + r_e + gap
    ax.set_xlim(-0.2, x0 - gap + 0.2)
    ax.set_ylim(-r_max - 3.4, r_max + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    pl.save(fig, fig_dir, "top_set_overlap")


def _ring_keys(pwas, t):
    return [(m, f"{MODEL_SET[m]}_{t}") for m in MODELS if f"{MODEL_SET[m]}_{t}" in pwas]


def plot_circos(pwas: dict, loci: pd.DataFrame, hit_genes: list, genes: pd.DataFrame, fig_dir):
    """Circos of the PWAS, one scatter ring per threshold (250K outermost); FDR line per ring,
    GWAS loci in red, ideogram innermost; FDR-significant genes labelled."""
    chroms = list(HG38_CHROM_SIZES)
    vmax = min(CIRCOS_VMAX_CAP, max(pwas[k]["neg_log10_p"].max() for t in CIRCOS_RINGS for _, k in _ring_keys(pwas, t)) + 0.8)
    fdr_line = {}
    for t in CIRCOS_RINGS:
        s = [pwas[k].loc[pwas[k][SIG_COL], "p_value"] for _, k in _ring_keys(pwas, t)]
        s = pd.concat(s) if s else pd.Series(dtype=float)
        fdr_line[t] = -np.log10(s.max()) if len(s) else None
    label_genes = {g for g in hit_genes if genes["chrom"].get(g) in chroms
                   and any(g in pwas[k].index for t in CIRCOS_RINGS for _, k in _ring_keys(pwas, t))}

    W = CIRCOS_D + 1.6
    fig = pl.canvas(W, W + 0.4)
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([0.8 / fw, 1.0 / fh, CIRCOS_D / fw, CIRCOS_D / fh], polar=True)
    circos = Circos({c: HG38_CHROM_SIZES[c] for c in chroms}, start=CIRCOS_OPEN_DEG / 2,
                    end=360 - CIRCOS_OPEN_DEG / 2, space=1.2)
    r_lbl_pt = CIRCOS_D * 72 / 2 * (sum(R_CHR) / 2) / 100   # pycirclize r runs 0-100 to the axes edge
    for i, sector in enumerate(circos.sectors):
        c = sector.name
        chr_track = sector.add_track(R_CHR)
        chr_track.axis(fc=CIRCOS_CHR_BG[i % 2], ec="black", lw=palette.LW)
        lbl = c.replace("chr", "")
        fits = TextPath((0, 0), lbl, size=palette.FS_SMALL).get_extents().width * 1.1 <= sector.rad_size * r_lbl_pt
        chr_track.text(lbl, color="#333333", size=palette.FS_SMALL, **({} if fits else {"orientation": "vertical"}))
        gw = sector.add_track(R_GWAS)
        gw.axis(fc="white", ec="black", lw=palette.LW)
        for _, l in loci[loci["chrom"] == c].iterrows():
            mid = (l["start"] + l["end"]) / 2
            gw.rect(max(0, mid - GWAS_MARK_BP / 2), min(sector.size, mid + GWAS_MARK_BP / 2), fc=GWAS_RED, ec="none")
        for t in CIRCOS_RINGS:
            track = sector.add_track(R_SCAT[t])
            track.axis(fc="white", ec="none")
            if fdr_line[t] is not None:
                track.line([0, sector.size], [fdr_line[t], fdr_line[t]], vmin=0, vmax=vmax,
                           lw=palette.LW, ls=(0, (4, 2)), color="black", zorder=2)
            pts = pd.concat([pwas[k].loc[pwas[k]["chrom"] == c, ["tss", "neg_log10_p"]].assign(color=MODEL_COLORS[m])
                             for m, k in _ring_keys(pwas, t)]).sort_values("neg_log10_p")
            hit = (pts["neg_log10_p"] >= fdr_line[t]).to_numpy() if fdr_line[t] is not None else np.zeros(len(pts), bool)
            for sel, kw in [(~hit, dict(s=CIRCOS_MARKER_A, edgecolors="none", alpha=CIRCOS_ALPHA, lw=0, zorder=3)),
                            (hit, dict(s=CIRCOS_HIT_A, edgecolors="black", lw=CIRCOS_HIT_EDGE, zorder=4))]:
                if sel.any():
                    track.scatter(pts["tss"].to_numpy()[sel], np.minimum(pts["neg_log10_p"].to_numpy()[sel], vmax),
                                  vmin=0, vmax=vmax, color=pts["color"].to_numpy()[sel].tolist(), **kw)
    for t in CIRCOS_RINGS:
        circos.text(t, r=sum(R_SCAT[t]) / 2, deg=0, size=palette.FS_SMALL, color="black")
    circos.plotfig(ax=ax)

    # gene labels: each starts LABEL_CW_OFFSET clockwise of its gene, neighbours are pushed apart, and a leader
    # line runs to every FDR-significant point of the gene (one per model and ring)
    def r_of(v, t):
        return R_SCAT[t][0] + min(max(v, 0) / vmax, 1) * (R_SCAT[t][1] - R_SCAT[t][0])

    anns = []
    for g in label_genes:
        theta = circos.get_sector(genes.at[g, "chrom"]).x_to_rad(genes.at[g, "tss"])
        ends = [(m, r_of(pwas[k].loc[g, "neg_log10_p"], t)) for t in CIRCOS_RINGS for m, k in _ring_keys(pwas, t)[::-1]
                if g in pwas[k].index and pwas[k].loc[g, SIG_COL]]
        if not ends:   # significant only without prioritization
            for m in MODELS[::-1]:
                pts = [(pwas[k].loc[g, "neg_log10_p"], t) for t in CIRCOS_RINGS for mm, k in _ring_keys(pwas, t)
                       if mm == m and g in pwas[k].index]
                if pts:
                    v, t = max(pts)
                    ends.append((m, r_of(v, t)))
        anns.append({"gene": g, "theta": theta, "theta_l": theta + LABEL_CW_OFFSET, "ends": ends})
    anns.sort(key=lambda a: a["theta_l"])
    for _ in range(50):
        moved = False
        for i in range(1, len(anns)):
            gap = anns[i]["theta_l"] - anns[i - 1]["theta_l"]
            if gap < LABEL_MIN_SEP_RAD:
                shift = (LABEL_MIN_SEP_RAD - gap) / 2
                anns[i - 1]["theta_l"] -= shift
                anns[i]["theta_l"] += shift
                moved = True
        if not moved:
            break
    for a in anns:
        for m, r_end in a["ends"]:
            ax.plot([a["theta_l"], a["theta"]], [R_LABEL, r_end], color=MODEL_COLORS[m], lw=palette.LW, zorder=5,
                    clip_on=False)
        rotation = 90 - np.degrees(a["theta_l"])
        if rotation < -90:
            rotation += 180
        ax.text(a["theta_l"], R_LABEL + 1.5, a["gene"], ha="left" if np.sin(a["theta_l"]) >= 0 else "right",
                va="center", rotation=rotation, rotation_mode="anchor", fontsize=palette.FS_LABEL, color="#222222",
                fontweight="bold", fontstyle="italic", zorder=6, clip_on=False)

    lax = pl.axes(fig, W / 2 - 1.5, 0.05, 3.0, 0.40)
    lax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", mfc=MODEL_COLORS[m], mec="none", alpha=CIRCOS_ALPHA,
                      ms=np.sqrt(CIRCOS_MARKER_A), label=MODEL_LABEL[m]) for m in MODELS[::-1]]
    handles += [Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=CIRCOS_HIT_EDGE,
                       ms=np.sqrt(CIRCOS_HIT_A), label="Significant"),
                Line2D([], [], color="black", lw=palette.LW, ls=(0, (4, 2)), label="FDR $q$ < 0.05"),
                patches.Patch(facecolor=GWAS_RED, label="GWAS locus")]
    lax.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, borderaxespad=0,
               handletextpad=0.5, handlelength=1.6, handleheight=0.7, columnspacing=1.4)
    pl.save(fig, fig_dir, "circos")


def _dot_radius(q):
    n = np.clip((-np.log10(q) + np.log10(0.05)) / (Q_FULL + np.log10(0.05)), 0, 1)
    return DOT_R[0] + (DOT_R[1] - DOT_R[0]) * n


def grid_genes(grid: pd.DataFrame, conds: list) -> list:
    """Hit-grid genes, without those untested in every prioritized set (GRID_DROP_UNTESTED)."""
    prior = [f"{k}_status" for k, _, ck in conds if ck != "baseline"]
    return [g for g in grid.index if not GRID_DROP_UNTESTED or (grid.loc[g, prior] != "untested").any()]


def draw_hit_grid(ax, grid: pd.DataFrame, genes_shown: list, conds: list, legend_below: bool):
    """Hit grid: FDR-significant dots by condition (rows) and gene (columns), annotation rows below."""
    n_rows, n_cols = len(conds), len(genes_shown)
    grid_h = n_rows + ANN_GAP + (len(ANN_ROWS) + 1) * ANN_H
    for r, (key, _, ckey) in enumerate(conds):
        y = n_rows - r - 0.5
        for c, g in enumerate(genes_shown):
            status = grid.loc[g, f"{key}_status"]
            ax.add_patch(patches.Rectangle((c, y - 0.5), 1, 1, facecolor=UNTESTED if status == "untested" else "white",
                                           edgecolor="black", linewidth=palette.LW, zorder=1))
            if status == "sig":
                ax.add_patch(patches.Circle((c + 0.5, y), _dot_radius(grid.loc[g, f"{key}_q"]),
                                            facecolor=COND_COLOR[ckey], edgecolor="none", alpha=FILL_ALPHA, zorder=3))
    keys = [ck for _, _, ck in conds]
    for r in range(1, n_rows):
        if keys[r] != keys[r - 1]:
            ax.plot([0, n_cols], [n_rows - r, n_rows - r], color="black", linewidth=1.5 * palette.LW, zorder=4)
    ax.add_patch(patches.Rectangle((0, 0), n_cols, n_rows, facecolor="none", edgecolor="black",
                                   linewidth=palette.LW, zorder=4, clip_on=False))
    ann = {"GWAS locus": grid["gwas_locus"].fillna("") != "", "GWAS Catalog": grid["gwas_catalog"],
           "DrugBank": grid["drugbank"]}
    y_ann = {}
    for i, name in enumerate(ANN_ROWS + ["cv $R^2$"]):
        y0 = -ANN_GAP - (i + 1) * ANN_H
        y_ann[name] = y0 + ANN_H / 2
        for c, g in enumerate(genes_shown):
            if name == "cv $R^2$":
                fc = CV_CMAP(min(grid.loc[g, "median_cv_r2"], CV_CMAP_MAX) / CV_CMAP_MAX)
            else:
                fc = "black" if ann[name][g] else "white"
            ax.add_patch(patches.Rectangle((c + 0.14, y0 + (ANN_H - ANN_SLIT_H) / 2), 0.72, ANN_SLIT_H, facecolor=fc,
                                           edgecolor="black", linewidth=palette.LW, zorder=2))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(-grid_h + n_rows, n_rows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(genes_shown, rotation=90, style="italic")
    ax.xaxis.tick_top()
    ax.set_yticks([n_rows - r - 0.5 for r in range(n_rows)] + list(y_ann.values()))
    ax.set_yticklabels([label for _, label, _ in conds] + list(y_ann))
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    any_untested = (grid.loc[genes_shown, [f"{k}_status" for k, _, _ in conds]] == "untested").any().any()
    kw = dict(fontsize=palette.FS_SMALL, va="center", ha="left")
    q_lab = lambda q: "0.05" if q == 0.05 else f"$10^{{{int(np.log10(q))}}}$"
    dot = lambda x, y, q: ax.add_patch(patches.Circle((x, y), _dot_radius(q), facecolor=palette.REF_GREY,
                                                      edgecolor="none", alpha=FILL_ALPHA, clip_on=False))
    box = lambda x, y, w, h, **k: ax.add_patch(patches.Rectangle((x, y), w, h, clip_on=False, **k))
    if legend_below:   # FDR q sizes, then the cv R2 scale, under the annotation rows
        y_leg = -ANN_GAP - (len(ANN_ROWS) + 1) * ANN_H - 0.85
        ax.text(0, y_leg, "FDR $q$", **kw)
        for i, q in enumerate([0.05, 1e-3, 10 ** -Q_FULL]):
            dot(1.75 + 1.9 * i, y_leg, q)
            ax.text(1.75 + 1.9 * i + 0.55, y_leg, q_lab(q), **kw)
        if any_untested:
            box(6.2, y_leg - 0.3, 0.6, 0.6, facecolor=UNTESTED, edgecolor="black", linewidth=palette.LW)
            ax.text(7.0, y_leg, "Not tested", **kw)
        y_cv = y_leg - 1.0
        ax.text(0, y_cv, "cv $R^2$", **kw)
        for i, v in enumerate(np.linspace(0, 1, 24)):
            box(1.75 + i * 0.075, y_cv - ANN_SLIT_H / 2, 0.08, ANN_SLIT_H, facecolor=CV_CMAP(v), edgecolor="none")
        box(1.75, y_cv - ANN_SLIT_H / 2, 24 * 0.075, ANN_SLIT_H, facecolor="none", edgecolor="black", linewidth=palette.LW)
        ax.text(1.6, y_cv, "0", **{**kw, "ha": "right"})
        ax.text(1.75 + 24 * 0.075 + 0.15, y_cv, f"≥{CV_CMAP_MAX:g}", **kw)
    else:              # beside the grid
        x0 = n_cols + 0.9
        ax.text(x0 - 0.35, n_rows - 0.3, "FDR $q$", **kw)
        for i, q in enumerate([0.05, 1e-3, 10 ** -Q_FULL]):
            yy = n_rows - 1.25 - 0.95 * i
            dot(x0, yy, q)
            ax.text(x0 + 0.6, yy, q_lab(q), **kw)
        if any_untested:
            yy = n_rows - 4.3
            box(x0 - 0.3, yy - 0.3, 0.6, 0.6, facecolor=UNTESTED, edgecolor="black", linewidth=palette.LW)
            ax.text(x0 + 0.6, yy, "Not tested", **kw)
        yc = y_ann["cv $R^2$"]
        for i, v in enumerate(np.linspace(0, 1, 24)):
            box(x0 - 0.3 + i * 0.075, yc - 0.2, 0.08, 0.4, facecolor=CV_CMAP(v), edgecolor="none")
        box(x0 - 0.3, yc - 0.2, 24 * 0.075, 0.4, facecolor="none", edgecolor="black", linewidth=palette.LW)
        ax.text(x0 - 0.3, yc - 0.62, "0", fontsize=palette.FS_SMALL, va="center", ha="center")
        ax.text(x0 - 0.3 + 24 * 0.075, yc - 0.62, f"≥{CV_CMAP_MAX:g}", fontsize=palette.FS_SMALL, va="center", ha="center")
    return grid_h


def _grid_size(conds, n_genes, cell):
    return n_genes * cell, (len(conds) + ANN_GAP + (len(ANN_ROWS) + 1) * ANN_H) * cell


def plot_hit_grid(grid: pd.DataFrame, conds: list, fig_dir):
    """PWAS hit grid."""
    shown = grid_genes(grid, conds)
    gw, gh = _grid_size(conds, len(shown), GRID_CELL)
    fig = pl.canvas(gw + 1.2, gh + 1.2)
    draw_hit_grid(pl.axes(fig, 0.85, 0.75, gw, gh), grid, shown, conds, legend_below=True)
    pl.save(fig, fig_dir, "hit_grid")


def _supp_legend(fig, x, y, w, handles):
    lax = pl.axes(fig, x, y, w, 0.16)
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, borderaxespad=0, handletextpad=0.4,
               handlelength=0.8, handleheight=0.8, columnspacing=1.5)


def _cond_handles():
    return [patches.Patch(facecolor=COND_COLOR[k], edgecolor="none", label=COND_NAME[k]) for k in ["pastl", "enf", "baseline"]]


def plot_consequence(cons: pd.DataFrame, fig_dir):
    """Distance-corrected variant effect by consequence class (median, IQR)."""
    order = cons[cons["model"] == "pastl"].set_index("consequence_class")["median"].sort_values().index.tolist()
    fig = pl.canvas(6.0, 2.60)
    ax = pl.axes(fig, 1.55, 0.42, 3.00, 2.08)
    for j, m in enumerate(MODELS):
        s = cons[cons["model"] == m].set_index("consequence_class").loc[order]
        ys = np.arange(len(order)) + (-0.17 if j == 0 else 0.17)
        ax.errorbar(s["median"], ys, xerr=[s["median"] - s["q25"], s["q75"] - s["median"]], fmt="o",
                    color=MODEL_COLORS[m], markersize=2.2, markeredgecolor="black", markeredgewidth=0.2,
                    elinewidth=0.8, capsize=0, zorder=3, label=MODEL_LABEL[m])
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLASS_LABEL.get(c, c) for c in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Distance-corrected variant effect (SD of predictions)")
    ax.tick_params(axis="y", length=0)
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=h[::-1], labels=l[::-1], loc="lower right", frameon=False, borderaxespad=0, handletextpad=0.4,
              handlelength=1.0)
    pl.save(fig, fig_dir, "consequence")


def plot_gwas_enrichment(enrich: pd.DataFrame, sig: pd.DataFrame, fig_dir):
    """Fold enrichment (left) and cumulative recall (right) of the GWAS-significant
    variants, ranked by distance-corrected (top) and raw (bottom) effect."""
    n_var, n_sig = int(enrich["n_variants"].iloc[0]), int(enrich["n_sig"].iloc[0])
    H = 4.12
    fig = pl.canvas(6.0, H)
    for row, (ranking, suffix, name) in enumerate([("distance-corrected", "", "Ranked by distance-corrected effect"),
                                                   ("raw", "raw_", "Ranked by raw |effect|")]):
        y0 = 2.30 - row * 1.98
        e = enrich[enrich["ranking"] == ranking]
        ax = pl.axes(fig, 0.75, y0, 1.90, 1.30)
        _bar_pairs(ax, e, "fold_enrichment", "sig_hits", lambda n: f"{n}", 0.02)
        ax.axhline(1, color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
        ax.set_ylim(0, max(1.0, e["fold_enrichment"].max()) * 1.22)
        ax.set_ylabel("GWAS-significant variants\n(observed / expected)")
        if row == 0:
            _model_legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1.5)

        ax = pl.axes(fig, 3.65, y0, 1.90, 1.30)
        for t, k in THRESHOLDS.items():
            ax.axvline(100 * k / n_var, color=palette.REF_GREY, linestyle=":", linewidth=palette.LW, zorder=1)
            ax.text(100 * k / n_var, 101, t, ha="center", va="bottom", color=palette.REF_GREY)
        ax.plot([0, 100], [0, 100], color="black", linestyle="--", linewidth=palette.LW, zorder=2, label="Random")
        for m in MODELS:
            r = np.sort(sig[f"rank_{suffix}{m}"].to_numpy())
            ax.step(np.r_[0, 100 * (r + 1) / n_var, 100], np.r_[0, 100 * np.arange(1, n_sig + 1) / n_sig, 100],
                    where="post", color=MODEL_COLORS[m], linewidth=0.8, zorder=3, label=MODEL_LABEL[m])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Variants ranked (%)")
        ax.set_ylabel("GWAS-significant variants\nrecovered (%)")
        if row == 0:
            h, l = ax.get_legend_handles_labels()
            ax.legend(handles=h[::-1], labels=l[::-1], loc="lower right", frameon=False, borderaxespad=0,
                      handletextpad=0.4, handlelength=1.4)
        fig.text(0.08 / 6.0, (y0 + 1.30 + (0.40 if row == 0 else 0.25)) / H, name, ha="left", va="center",
                 fontsize=palette.FS_LABEL)
    pl.save(fig, fig_dir, "gwas_enrichment_recall")


def plot_cv_r2(cv_all: dict, pwas: dict, hit_genes: list, conds: list, fig_dir):
    """Imputation cv R2 per condition (left) and of each hit gene in every condition (right)."""
    rows = [c for c in conds if c[0] in cv_all]
    hit_cv = pd.DataFrame({key: [cv_all[key].get(g, np.nan) for g in hit_genes] for key, _, _ in rows}, index=hit_genes)
    lo = min(min(np.nanpercentile(v, 1) for v in cv_all.values()), np.nanmin(hit_cv.to_numpy())) - 0.02
    hi = max(max(np.nanpercentile(v, 99) for v in cv_all.values()), np.nanmax(hit_cv.to_numpy())) + 0.03
    dot_s = 1.7 ** 2
    fig = pl.canvas(6.0, 2.55)
    ax = pl.axes(fig, 0.55, 0.62, 1.95, 1.70)
    for r, (key, _, ck) in enumerate(rows):
        bp = ax.boxplot(cv_all[key].dropna().to_numpy(), positions=[r], widths=0.55, showfliers=False,
                        patch_artist=True, zorder=2, manage_ticks=False)
        for part in ("boxes", "whiskers", "caps", "medians"):
            for art in bp[part]:
                art.set_color("black")
                art.set_linewidth(palette.LW)
        bp["boxes"][0].set_facecolor(COND_COLOR[ck])
        bp["boxes"][0].set_alpha(FILL_ALPHA)
    ax.axhline(CV_MIN, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([label for _, label, _ in rows], rotation=90)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Imputation model cross-validated $R^2$")
    ax.tick_params(axis="x", length=0)

    ax = pl.axes(fig, 2.85, 0.62, 3.05, 1.70)
    offs = np.linspace(-0.34, 0.34, len(rows))
    for c, g in enumerate(hit_genes):
        for o, (key, _, ck) in zip(offs, rows):
            v = hit_cv.loc[g, key]
            if np.isnan(v):
                continue
            is_sig = g in pwas[key].index and bool(pwas[key].loc[g, SIG_COL])
            ax.scatter([c + o], [v], s=dot_s, facecolor=COND_COLOR[ck] if is_sig else "white",
                       edgecolor="black" if is_sig else COND_COLOR[ck], linewidths=0.3, zorder=3)
    ax.axhline(CV_MIN, color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
    for c in range(1, len(hit_genes)):
        ax.axvline(c - 0.5, color="#E3E3E3", linewidth=palette.REF_LW, zorder=0)
    ax.set_xticks(range(len(hit_genes)))
    ax.set_xticklabels(hit_genes, rotation=90, style="italic")
    ax.set_xlim(-0.5, len(hit_genes) - 0.5)
    ax.set_ylim(lo, hi)
    ax.set_yticklabels([])
    ax.tick_params(axis="x", length=0)
    ax.text(1.0, 1.02, "Within each gene, left to right: " + ", ".join(label for _, label, _ in rows),
            transform=ax.transAxes, ha="right", va="bottom")
    mk = dict(marker="o", linestyle="", markeredgewidth=0.3, markersize=1.7)
    _supp_legend(fig, 0.55, 2.40, 5.35, _cond_handles() + [
        Line2D([], [], markerfacecolor=BASELINE_COLOR, markeredgecolor="black", label="FDR-significant", **mk),
        Line2D([], [], markerfacecolor="white", markeredgecolor=BASELINE_COLOR, label="Not significant", **mk),
        Line2D([], [], color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW,
               label=f"Tested above cv $R^2$ = {CV_MIN:g}")])
    pl.save(fig, fig_dir, "cv_r2")


def plot_pwas_qq(pwas: dict, lam: pd.DataFrame, conds: list, fig_dir):
    """PWAS QQ plots per threshold with lambda_GC (95% CI); 95% pointwise null band."""
    lam = lam[lam["ld_reference"] == "within-cohort"].set_index("condition")
    qq_s = 1.0
    fig = pl.canvas(6.0, 2.30)
    y_max = max(df["neg_log10_p"].max() for df in pwas.values()) * 1.05
    x_max = -np.log10(0.5 / max(len(df) for df in pwas.values())) * 1.08
    for i, t in enumerate(THRESHOLDS):
        ax = pl.axes(fig, 0.55 + i * 1.90, 0.42, 1.45, 1.45)
        ax.plot([0, x_max], [0, x_max], color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
        n = max(len(pwas[k]) for k, _, _ in conds if k.endswith(f"_{t}"))
        j = np.arange(1, n + 1)
        ax.fill_between(-np.log10((j - 0.5) / n), -np.log10(beta.ppf(0.975, j, n - j + 1)),
                        -np.log10(beta.ppf(0.025, j, n - j + 1)), color=palette.REF_GREY, alpha=0.25, linewidth=0, zorder=0)
        text = []
        for key, _, ck in conds:
            if not (key == "all" or key.endswith(f"_{t}")):
                continue
            p = np.sort(pwas[key]["p_value"].to_numpy())
            ax.scatter(-np.log10((np.arange(1, len(p) + 1) - 0.5) / len(p)), -np.log10(np.clip(p, 1e-300, None)),
                       s=qq_s, color=COND_COLOR[ck], alpha=FILL_ALPHA, linewidths=0, zorder=2 if ck == "baseline" else 3)
            r = lam.loc[key]
            text.append(f"{COND_NAME[ck]} $\\lambda_{{\\mathrm{{GC}}}}$ = {r['lambda_gc']:.2f} "
                        f"({r['lambda_gc_ci_lo']:.2f}-{r['lambda_gc_ci_hi']:.2f})")
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Expected −log$_{10}$ $P$")
        if i == 0:
            ax.set_ylabel("Observed −log$_{10}$ $P$")
        ax.text(0.04, 0.97, f"Top {t}", transform=ax.transAxes, ha="left", va="top", fontsize=palette.FS_TICK)
        ax.text(0.04, 0.86, "\n".join(text), transform=ax.transAxes, ha="left", va="top", linespacing=1.2)
    _supp_legend(fig, 6.0 / 2 - 1.5, 2.08, 3.0, _cond_handles()
                 + [patches.Patch(facecolor=palette.REF_GREY, alpha=0.25, edgecolor="none", label="95% null band")])
    pl.save(fig, fig_dir, "pwas_qq")


def ld_z_pairs(pwas: dict, pwas_1kg: dict, conds: list) -> pd.DataFrame:
    return pd.concat([pwas[k][["z_score"]].merge(pwas_1kg[k][["z_score"]], left_index=True, right_index=True,
                                                 suffixes=("", "_1kg")).assign(ck=ck)
                      for k, _, ck in conds if k in pwas_1kg])


def plot_1000genomes_ld(zz: pd.DataFrame, grid_1kg: pd.DataFrame, shown: list, conds: list, fig_dir):
    """PWAS z with 1000 Genomes EUR LD vs within-cohort LD (left); hit grid with
    1000 Genomes EUR LD (right)."""
    fig = pl.canvas(6.0, 3.05)
    ax = pl.axes(fig, 0.55, 0.62, 1.55, 1.55)
    zl = float(np.abs(zz[["z_score", "z_score_1kg"]].to_numpy()).max()) * 1.05
    ax.plot([-zl, zl], [-zl, zl], color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    for ck in ["baseline", "enf", "pastl"]:
        d = zz[zz["ck"] == ck]
        ax.scatter(d["z_score"], d["z_score_1kg"], s=1.0, color=COND_COLOR[ck], alpha=FILL_ALPHA, linewidths=0, zorder=2)
    ax.set_xlim(-zl, zl)
    ax.set_ylim(-zl, zl)
    ax.set_xlabel("PWAS $z$, within-cohort LD")
    ax.set_ylabel("PWAS $z$, 1000 Genomes EUR LD")
    ax.text(0.04, 0.97, f"$r$ = {np.corrcoef(zz['z_score'], zz['z_score_1kg'])[0, 1]:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=palette.FS_TICK)
    _supp_legend(fig, 0.30, 2.62, 2.0, _cond_handles())
    gw, gh = _grid_size(conds, len(shown), 0.21)
    draw_hit_grid(pl.axes(fig, 3.05, 0.30, gw, gh), grid_1kg, shown, conds, legend_below=False)
    pl.save(fig, fig_dir, "pwas_1000genomes_ld")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priority_dir", default="out/analysis/pwas/priority_snvs",
                        help="{model}_all_variants.tsv from build_priority_sets.py (default: %(default)s)")
    parser.add_argument("--results_dir", default="out/analysis/pwas/results",
                        help="pwas_association.py output per condition, within-cohort LD (default: %(default)s)")
    parser.add_argument("--results_1kg_dir", default="out/analysis/pwas/results_1000genomes",
                        help="The same with 1000 Genomes EUR LD (default: %(default)s)")
    parser.add_argument("--models_dir", default="out/analysis/pwas/models",
                        help="train_imputation_models.py output per condition (default: %(default)s)")
    parser.add_argument("--sequences_bed", default="data/sequences_protein.bed", help="(default: %(default)s)")
    parser.add_argument("--gwas_vcf", help="LUAD GWAS VCF (GRCh37), to place the McKay lead SNPs")
    parser.add_argument("--mckay", help="McKay et al. 2017 Table 2 (csv: rs number, Gene)")
    parser.add_argument("--drugbank", help="DrugBank targets table")
    parser.add_argument("--gwas_catalog", help="GWAS Catalog associations (alt full) TSV")
    parser.add_argument("--annotated_manifest", help="gwas_manifest_annotated.tsv (consequence classes)")
    parser.add_argument("--pastl_gwas", help="PASTL GWAS predictions, for the reference predictions (consequence classes)")
    parser.add_argument("--enformer_reference", help="enformer_reference.py output (consequence classes)")
    parser.add_argument("--output_dir", default="out/analysis/pwas", help="(default: %(default)s)")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from the saved tables")
    args = parser.parse_args()

    palette.use_style()
    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    genes = load_genes(args.sequences_bed)
    pwas = load_pwas(args.results_dir, genes)
    pwas_1kg = load_pwas(args.results_1kg_dir, genes)
    conds = [c for c in CONDITIONS if c[0] in pwas]
    cv_all = {key: pd.read_csv(Path(args.models_dir) / key / "cv_performance.tsv", sep="\t").set_index("gene_symbol")
              for key, _, _ in conds if (Path(args.models_dir) / key / "cv_performance.tsv").exists()}

    def _write(df, name, **kw):
        df.to_csv(tab_dir / name, sep="\t", index=kw.get("index", False))

    fmt = lambda v: f"{v:.3g}"
    if not args.plot_only:
        missing = [f for f in ("gwas_vcf", "mckay", "drugbank", "gwas_catalog") if getattr(args, f) is None]
        if missing:
            parser.error("required unless --plot_only: " + ", ".join(f"--{f}" for f in missing))
        scored = load_ranked_variants(args.priority_dir, genes)
        var = merge_models(scored)
        loci, sig = gwas_loci(var[var["sig"]].copy(), args.mckay, args.gwas_vcf)
        print(f"[data] {len(var):,} variants scored by both models; {len(sig):,} genome-wide significant "
              f"(p < {GWAS_SIG:.0e}) in {len(loci)} loci")
        print(loci.to_string(index=False))
        regions = gene_body_share(scored)
        overlap = top_set_overlap(var)
        enrich = gwas_enrichment(sig, len(var), len(loci))
        conditions = condition_summary(pwas)
        grid = hit_grid(pwas, genes, loci, *annotation_sets(args.drugbank, args.gwas_catalog))
        grid_1kg = ld_sensitivity_grid(grid, pwas_1kg)
        gc_w, lam_w = gc_table(pwas, "within-cohort")
        gc_k, lam_k = gc_table(pwas_1kg, "1000 Genomes EUR")
        for df, name in [(loci, "gwas_loci.tsv"), (sig, "gwas_sig_variants.tsv"), (regions, "gene_body_share.tsv"),
                         (overlap, "top_set_overlap.tsv"), (enrich, "gwas_enrichment.tsv"),
                         (conditions, "pwas_conditions.tsv"), (pd.concat([gc_w, gc_k]), "pwas_gc.tsv"),
                         (pd.concat([lam_w, lam_k]), "lambda_gc.tsv")]:
            _write(df, name)
        _write(grid, "pwas_hit_grid.tsv", index=True)
        _write(grid_1kg, "pwas_hit_grid_1000genomes.tsv", index=True)
        print("\nGene-body share of the top-ranked variants:\n" + regions.to_string(index=False, float_format=fmt))
        print("\nSignificant variants in the top-ranked sets:\n" + overlap.to_string(index=False, float_format=fmt))
        print("\nGWAS enrichment:\n" + enrich.to_string(index=False, float_format=fmt))
        print("\nPWAS conditions:\n" + conditions.to_string(index=False, float_format=fmt))
        print("\nlambda_GC and FDR hits after GC correction:\n"
              + pd.concat([lam_w, lam_k]).to_string(index=False, float_format=fmt))
        if args.annotated_manifest and args.pastl_gwas and args.enformer_reference:
            cons = consequence_effects(scored, args.annotated_manifest, args.pastl_gwas, args.enformer_reference)
            _write(cons, "consequence_effects.tsv")
            print("\nDistance-corrected effect by consequence class:\n"
                  + cons.to_string(index=False, float_format=fmt))

    read = lambda name, **kw: pd.read_csv(tab_dir / name, sep="\t", **kw)
    loci, grid = read("gwas_loci.tsv"), read("pwas_hit_grid.tsv", index_col=0)
    grid_1kg = read("pwas_hit_grid_1000genomes.tsv", index_col=0)
    hit_genes, shown = grid.index.tolist(), grid_genes(grid, conds)
    print("Hit grid: dropped (untested in every prioritized set):", [g for g in hit_genes if g not in shown])
    zz = ld_z_pairs(pwas, pwas_1kg, conds)
    print(f"z (within-cohort LD) vs z (1000 Genomes EUR LD): r = {np.corrcoef(zz['z_score'], zz['z_score_1kg'])[0, 1]:.3f} "
          f"({len(zz):,} gene-condition pairs)")
    print("Imputation cv R2 per condition:")
    for key, cv in cv_all.items():
        v = cv["cv_r2"].dropna()
        print(f"  {key:<14} {len(v):>6,} genes  median {v.median():.4f}  {int((v > CV_MIN).sum()):,} above {CV_MIN:g}")
    if "all" in cv_all:
        print("Variants in each prioritized set's model, % of the all-variant model, genes untested in every set:")
        for g in [g for g in hit_genes if g not in shown]:
            print(f"  {g}: " + ", ".join(f"{k} {100 * cv_all[k]['n_variants'].get(g, 0) / cv_all['all']['n_variants'][g]:.1f}%"
                                         for k, _, ck in conds if ck != "baseline" and k in cv_all))

    plot_circos(pwas, loci, hit_genes, genes, fig_dir)
    plot_hit_grid(grid, conds, fig_dir)
    plot_gene_body(read("gene_body_share.tsv"), fig_dir)
    plot_top_set_overlap(read("top_set_overlap.tsv"), fig_dir)
    if (tab_dir / "consequence_effects.tsv").exists():
        plot_consequence(read("consequence_effects.tsv"), fig_dir)
    plot_gwas_enrichment(read("gwas_enrichment.tsv"), read("gwas_sig_variants.tsv"), fig_dir)
    plot_cv_r2({k: v["cv_r2"] for k, v in cv_all.items()}, pwas, hit_genes, conds, fig_dir)
    plot_pwas_qq(pwas, read("lambda_gc.tsv"), conds, fig_dir)
    plot_1000genomes_ld(zz, grid_1kg, shown, conds, fig_dir)
    print(f"\nSaved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
