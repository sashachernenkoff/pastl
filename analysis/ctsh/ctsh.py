r"""
CTSH, the PASTL-specific PWAS hit at 15q25: whether its association is independent of
the CHRNA5 GWAS signal, which variants carry its imputation weights, and what its
top-weighted variant (DRIVER, a splice-region variant in intron 2) does to
splicing, mRNA and protein.

Conditions the CTSH PWAS on the CHRNA5 lead and on the window's top GWAS variant,
annotates the weighted variants, checks GTEx lung QTLs and 15q25 LD, and tests
DRIVER's dosage against cryptic-exon inclusion, exonic and intronic reads (EISA),
RNA and protein.

Usage:
  python analysis/ctsh/ctsh.py \
      --pastl_gwas out/predictions/<run_id>_best/variants/gwas.tsv \
      --enformer_gwas out/predictions/enformer/variants/gwas.tsv \
      --annotated_manifest out/predictions/variants/gwas_manifest_annotated.tsv \
      --gtex_eqtl /path/to/Lung.v10.eQTLs.SuSiE_summary.parquet \
      --gtex_sqtl /path/to/Lung.v10.sQTLs.SuSiE_summary.parquet \
      --gvcf_dir /path/to/CPTAC_germline/gvcf \
      --fasta /path/to/GRCh38.d1.vd1.fa \
      --gtf /path/to/gencode.v36.annotation.gtf.gz \
      --output_dir out/analysis/ctsh
"""
import argparse
import gzip
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import plotting as pl, stats
from analysis.pwas.train_imputation_models import build_sample_map

FOCUS          = "CTSH"
DRIVER         = "chr15:78939136:T:C"   # CTSH's top PWAS contributor (VEP splice region)
LD_EXTRA_GENES = ["PSMA4", "HYKK"]   # genotype matrices that hold the 15q25 (CHRNA5) lead SNP
LOCUS_GENES    = ["CRABP1", "IREB2", "HYKK", "PSMA4", "ADAMTS7", "MORF4L1", "CTSH"]   # windows tiling 15q25

MODELS      = ["pastl", "enf"]
MODEL_LABEL = {"pastl": "PASTL", "enf": "Enformer"}
MODEL_SCORE = {"pastl": "DELTA_Z", "enf": "LOG2FC"}
MODEL_SET   = {"pastl": "pastl", "enf": "enformer"}   # prefix of the priority sets and PWAS conditions
THRESHOLDS  = ["250K", "500K", "1M"]
SETS        = ["all"] + [f"{MODEL_SET[m]}_{t}" for m in MODELS for t in THRESHOLDS]
KEY         = ["CHROM", "POS", "REF", "ALT"]

PROMOTER_BP  = 2_000     # TSS +-2 kb
LOCUS_PAD_BP = 500_000   # a gene is at a GWAS locus when its TSS is within this of the locus
MAX_COND_R2  = 0.99      # weighted variants in near-perfect LD with the conditioning variant are dropped
Z_TOL        = 1e-3      # reproduced vs pwas_results.tsv z

# protein vs RNA: variants tested (label: variant id)
PQTL_VARIANTS = {"splice-region driver": DRIVER,
                 "TSS missense (r = 0.96 with driver)": "chr15:78944951:C:T",
                 "3'UTR, Enformer-prioritized": "chr15:78922087:G:A",
                 "CHRNA5 lead (control)": "chr15:78565644:C:G"}
N_BOOT = 2_000
SEED   = 0

# splicing and EISA. Junctions are 0-based half-open introns [start, end), as count_junctions.py
# (a GTEx leafcutter id is start:end+1)
SPLICE_VARIANTS   = {"splice-region driver": DRIVER, "TSS missense (r = 0.96 with driver)": "chr15:78944951:C:T"}
CANON_SHARE       = 0.5   # canonical intron: >= this share of the reads of the junctions sharing a splice site with it,
CANON_MIN_PATIENT = 0.9   # ... and seen in >= this share of patients
CRYPTIC_JUNCTIONS = [(78_937_423, 78_937_685), (78_937_823, 78_939_139)]   # the two junctions of the cryptic exon (clu_23934)
SKIP_JUNCTION     = (78_937_423, 78_939_139)                               # the canonical intron that skips it
CRYPTIC_EXON      = (78_937_685, 78_937_823)
MIN_JUNC_READS    = 10    # min reads behind a patient's junction ratio
STOPS = {"TAA", "TAG", "TGA"}
_RC   = str.maketrans("ACGTN", "TGCAN")
_COMP = str.maketrans("ACGT", "TGCA")

# Panel sizes (inches and pt)
PANEL_SIZES  = {"b": (4.45, 2.5), "c": (3.45, 2.3), "d": (4.4, 1.9), "e": (2.5, 1.9)}
AXIS_OFFSET  = 1.5                    # pt; detached axes
LOCUS_Z_SET  = "pastl_250K"          # the PASTL set whose weights are shown
LOCUS_Z_SETS = ["pastl_250K", "pastl_500K", "pastl_1M"]   # PWAS z bars, top to bottom in each group
LOCUS_SET_ALPHA    = [0.9, 0.6, 0.3]  # PWAS z bars: opacity of the PASTL colour per set
LOCUS_BAR_H        = 0.22             # PWAS z bars: thickness and gap within a group (category units)
LOCUS_BAR_GAP      = 0.04
LOCUS_BAR_W_IN     = 0.75             # width of the bars
LOCUS_BAR_GAP_IN   = 0.85             # between the square plot and the bars (bar labels)
LOCUS_TRACK_GENES  = ["CHRNA5", "CTSH"]   # genes drawn under the regional plot (GENCODE exons, collapsed)
LOCUS_XLIM_MB      = (78.50, 79.05)
LOCUS_YMAX         = 60
LOCUS_YTICKS       = [0, 20, 40, 60]
LOCUS_LABEL_OFFSET = (2.5, 2.5)       # pt above-right of the point
LOCUS_CBAR_POS     = [0.62, 0.655, 0.25, 0.035]   # r2 colour bar [x, y, w, h], axes fraction
TRACK_GREY         = "#333333"
NMD_EXON_GREY      = "#82878b"
TRACK_CHEVRON_FRAC = 0.006            # one intron chevron per this fraction of the x-range
TRACK_EXON_PT      = 5.2              # exon box height
ISM_BIN_BP     = 500                  # window track: max effect per bin of this many bp
ZOOM_BP        = 27.5                 # zoom: 2 x this many bp, DRIVER lined up with the tracks above
ISM_ROW_RATIOS = [0.22, 0.28, 1.2, 0.42, 0.6]   # CTSH exons, PWAS weights, window track, wedge, zoom
WEDGE_GAP_PT   = 2
SASHIMI_XLIM   = (78_937_217, 78_939_371)   # sashimi window (0-based): 100 bp past exon 3 to 200 bp into intron 1
SASHIMI_YMAX   = 0.5                        # coverage axis top, mean depth per million mapped reads
SASHIMI_ARC_PT = (0.3, 1.4)                 # arc width floor, and width of the largest arc; linear in reads
EDGE_DATA   = "#6D597A"
GT_COLORS   = ["#E0E0E0", "#A6A6A6", "#5E5E5E"]   # DRIVER genotypes 0 / 1 / 2 ALT alleles
GT_LABEL    = {0: "T/T", 1: "T/C", 2: "C/C"}      # DRIVER genotype, + strand alleles
R2_CMAP     = LinearSegmentedColormap.from_list("r2", ["#E9E4EC", EDGE_DATA])
WEIGHT_CMAP = LinearSegmentedColormap.from_list("w", ["#CBEDE8", palette.PASTL])
BASE_COLORS = {"A": "#2ca02c", "C": "#1f77b4", "G": "#ff7f0e", "T": "#d62728"}   # substituted base
FS          = palette.FS_SMALL


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _vid(df):
    return df["CHROM"].astype(str) + ":" + df["POS"].astype(str) + ":" + df["REF"].astype(str) + ":" + df["ALT"].astype(str)


def _flip(v):
    c, p, r, a = v.split(":")
    return f"{c}:{p}:{a}:{r}"


def _ivals(s, e):
    if pd.isna(s) or str(s) == "":
        return []
    return list(zip(map(int, str(s).split(",")), map(int, str(e).split(","))))


def _in(pos, ivals):
    return any(a < pos <= b for a, b in ivals)   # interval starts 0-based, POS 1-based


def _dose(x):
    x = x.astype(float)
    return x.fillna(x.mean())


def _ld(geno, ids):
    X = geno[ids].astype(float)
    X = X.fillna(X.mean(axis=0))
    R = X.corr().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(R, 1.0)
    return R, X


def _pwas_z(w, z, R):
    """PWAS z as pwas_association.py: w'z / sqrt(w'Rw)."""
    v = w @ R @ w
    return (w @ z) / np.sqrt(v) if v > 0 else np.nan


def _conditional_z(w, z, R, r, z_l):
    """PWAS z conditioned on a variant L (as FUSION's post-process); r = r(i, L)."""
    keep = r ** 2 <= MAX_COND_R2
    w, z, R, r = w[keep], z[keep], R[np.ix_(keep, keep)], r[keep]
    s = np.sqrt(1 - r ** 2)
    z_c = (z - r * z_l) / s
    R_c = (R - np.outer(r, r)) / np.outer(s, s)
    np.fill_diagonal(R_c, 1.0)
    return _pwas_z(w, z_c, R_c), int((~keep).sum())


def _p(z):
    return 2 * norm.sf(abs(z)) if np.isfinite(z) else np.nan


def _ols(y, X):
    """Slope, SE and P of the first covariate (ordinary least squares)."""
    X = np.column_stack([np.ones(len(y))] + list(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(X.T @ X)))
    return beta[1], se[1], 2 * tdist.sf(abs(beta[1] / se[1]), dof)


def _hc3(y, x):
    r = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit(cov_type="HC3")
    return r.params[1], r.bse[1], r.pvalues[1]


def _logit(p):
    return np.log(p / (1 - p))


def _fasta(fasta, chrom, start, end):
    with open(f"{fasta}.fai") as f:
        _, off, lb, lbytes = next(list(map(int, l.split("\t")[1:5])) for l in f if l.split("\t")[0] == chrom)
    with open(fasta, "rb") as f:
        f.seek(off + (start // lb) * lbytes + start % lb)
        raw = f.read((end - start) + ((end - start) // lb + 2) * (lbytes - lb))
    return raw.replace(b"\n", b"").replace(b"\r", b"")[:end - start].decode().upper()


def _tx(fasta, chrom, start, end, strand):
    s = _fasta(fasta, chrom, start, end)
    return s[::-1].translate(_RC) if strand == "-" else s


def _rel(pos, tss, strand):
    return (pos - tss) if strand == "+" else (tss - pos)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_bed(bed_path) -> pd.DataFrame:
    """Gene positions by symbol; tss is the 0-based window centre."""
    bed = pd.read_csv(bed_path, sep="\t", usecols=["chrom", "start", "end", "strand", "symbol", "ensembl_gene_id"])
    bed["tss"] = (bed["start"] + bed["end"]) // 2
    return bed.drop_duplicates("symbol").set_index("symbol")


def load_features(feature_path, bed: pd.DataFrame, gene: str) -> dict:
    """Target-transcript intervals (5'UTR, CDS, 3'UTR), gene body, TSS and strand of a gene."""
    f = pd.read_csv(feature_path, sep="\t").drop_duplicates("Symbol").set_index("Symbol").loc[gene]
    iv = {"5'UTR": _ivals(f["5UTRStarts"], f["5UTREnds"]), "CDS": _ivals(f["CDSStarts"], f["CDSEnds"]),
          "3'UTR": _ivals(f["3UTRStarts"], f["3UTREnds"])}
    ex = [x for v in iv.values() for x in v]
    return {"iv": iv, "body": (min(a for a, _ in ex), max(b for _, b in ex)),
            "tss": int(bed.loc[gene, "tss"]), "strand": bed.loc[gene, "strand"], "chrom": bed.loc[gene, "chrom"]}


def region_of(F: dict, pos: int) -> str:
    """Region of a variant (1-based POS) on the target transcript."""
    if abs(pos - (F["tss"] + 1)) <= PROMOTER_BP:
        return f"TSS ±{PROMOTER_BP // 1000} kb"
    for k in ["5'UTR", "CDS", "3'UTR"]:
        if _in(pos, F["iv"][k]):
            return k
    return "Intron" if F["body"][0] < pos <= F["body"][1] else "Outside gene"


def load_genotypes(genotype_dir, genes) -> dict:
    """CPTAC dosage matrices (samples x variants) of the genes, same samples in each."""
    geno = {g: pd.read_csv(Path(genotype_dir) / f"{g}.tsv.gz", sep="\t", index_col=0, low_memory=False) for g in genes}
    for g, x in geno.items():
        assert x.index.equals(geno[FOCUS].index), f"{g}: genotype samples differ from {FOCUS}"
    return geno


def load_gwas(manifest_path, regions) -> tuple[pd.DataFrame, pd.Series]:
    """GWAS z (sign(beta) * isf(P / 2)) and P per variant id, and VEP class per (gene, variant), inside regions."""
    parts = []
    for c in pd.read_csv(manifest_path, sep="\t", chunksize=1_000_000,
                         usecols=KEY + ["TARGET_SYMBOL", "EMPIRICAL_EFFECT", "P_VALUE", "consequence_class"]):
        keep = np.zeros(len(c), bool)
        for ch, s, e in regions:
            keep |= (c["CHROM"] == ch).to_numpy() & (c["POS"] > s).to_numpy() & (c["POS"] <= e).to_numpy()
        parts.append(c[keep])
    ann = pd.concat(parts)
    ann["variant_id"] = _vid(ann)
    ann["z_gwas"] = np.sign(ann["EMPIRICAL_EFFECT"]) * norm.isf(np.clip(ann["P_VALUE"], 1e-300, 1) / 2)
    gwas_z = ann.drop_duplicates("variant_id").set_index("variant_id")[["z_gwas", "P_VALUE"]]
    vep = ann.drop_duplicates(["TARGET_SYMBOL", "variant_id"]).set_index(["TARGET_SYMBOL", "variant_id"])["consequence_class"]
    return gwas_z, vep


def match_z(gwas_z: pd.DataFrame, ids) -> dict:
    """(GWAS z, P) per genotype variant id; allele-flipped matches negated (as pwas_association.py)."""
    out = {}
    for v in ids:
        if v in gwas_z.index:
            out[v] = (gwas_z.at[v, "z_gwas"], gwas_z.at[v, "P_VALUE"])
        elif _flip(v) in gwas_z.index:
            out[v] = (-gwas_z.at[_flip(v), "z_gwas"], gwas_z.at[_flip(v), "P_VALUE"])
    return out


def locus_lead(gene: str, F: dict, loci: pd.DataFrame, geno: dict, gwas_z: pd.DataFrame):
    """GWAS locus lead SNP of a gene within LOCUS_PAD_BP of a locus (gwas_loci.tsv), with its dosages."""
    ch = F["chrom"]
    cand = loci[(loci["chrom"] == ch) & ((loci["start"] - F["tss"]).abs().le(LOCUS_PAD_BP)
                                          | (loci["end"] - F["tss"]).abs().le(LOCUS_PAD_BP)
                                          | ((loci["start"] <= F["tss"]) & (loci["end"] >= F["tss"])))]
    if cand.empty:
        return None
    lc = cand.iloc[0]
    for src in [gene] + LD_EXTRA_GENES:
        cols = [c for c in geno[src].columns if c.startswith(f"{ch}:{lc.lead_pos}:")]
        zz = match_z(gwas_z, cols)
        if zz:
            v = next(iter(zz))
            return {"locus": lc["name"], "id": v, "z": zz[v][0], "P": zz[v][1], "src": src, "dose": _dose(geno[src][v])}
    print(f"  [WARN] {gene}: lead SNP {ch}:{lc.lead_pos} of locus {lc['name']} not in any genotype matrix")
    return None


def load_pwas_models(models_dir, results_dir, gene: str):
    """Imputation weights per set, CV performance and PWAS results of the gene."""
    weights = {}
    for st in SETS:
        p = Path(models_dir) / st / f"{gene}_weights.tsv"
        if p.exists():
            weights[st] = pd.read_csv(p, sep="\t").set_index("variant_id")["weight"]
    cv = pd.concat([pd.read_csv(Path(models_dir) / st / "cv_performance.tsv", sep="\t").assign(set=st) for st in SETS])
    res = pd.concat([pd.read_csv(Path(results_dir) / st / "pwas_results.tsv", sep="\t").assign(set=st) for st in SETS])
    return weights, cv.set_index(["gene_symbol", "set"]), res.set_index(["gene_symbol", "set"])


def load_window_scores(gwas_paths: dict, gene: str) -> dict:
    """Each model's score of every variant in the gene's window (gwas.tsv of predict_variants.py)."""
    window = {}
    for m in MODELS:
        parts = [c[c["TARGET_SYMBOL"] == gene] for c in
                 pd.read_csv(gwas_paths[m], sep="\t", usecols=KEY + ["TARGET_SYMBOL", MODEL_SCORE[m]], chunksize=2_000_000)]
        w = pd.concat(parts)
        window[m] = pd.Series(w[MODEL_SCORE[m]].to_numpy(), index=_vid(w))
    return window


def load_ranks(priority_dir, ids) -> dict:
    """Genome-wide priority rank (1 = top) of the variants ids, either allele order, from build_priority_sets.py."""
    want = set(ids) | {_flip(v) for v in ids}
    ranks = {}
    for m in MODELS:
        out, offset = {}, 0
        for c in pd.read_csv(Path(priority_dir) / f"{MODEL_SET[m]}_all_variants.tsv", sep="\t", usecols=KEY,
                             chunksize=2_000_000):
            vid = _vid(c).to_numpy()
            hit = np.flatnonzero(np.isin(vid, list(want)))
            out.update({vid[i]: offset + i + 1 for i in hit})   # the table is sorted by residualized score
            offset += len(c)
        ranks[m] = out
        print(f"[data] {MODEL_LABEL[m]}: {offset:,} ranked variants")
    return ranks


# ---------------------------------------------------------------------------
# PWAS conditioning and the weights
# ---------------------------------------------------------------------------
def pwas_conditional(gene, F, weights, cv, res, geno, gwas_z, vep, lead, window, ranks):
    """Per set: the PWAS z reproduced, conditioned on the locus lead and on the window's top GWAS variant, and
    from in-gene weights; per weighted variant: region, VEP class, scores, ranks and share of the PWAS z."""
    z_rows, var_rows = [], []
    zall = match_z(gwas_z, geno[gene].columns)
    top_id = max(zall, key=lambda v: abs(zall[v][0]))   # most significant GWAS variant in the gene's window
    top_dose = _dose(geno[gene][top_id])
    for st, wv in weights.items():
        zz = match_z(gwas_z, wv.index)
        ids = [v for v in wv.index if v in zz and v in geno[gene].columns]
        if not ids:
            continue
        w = wv.loc[ids].to_numpy()
        z = np.array([zz[v][0] for v in ids])
        R, X = _ld(geno[gene], ids)
        w = w * np.nan_to_num(X.std(axis=0, ddof=0).to_numpy(), nan=0.0)   # per-allele -> per-SD, as pwas_association.py
        z_rep = _pwas_z(w, z, R)
        denom = np.sqrt(w @ R @ w)
        pos = [int(v.split(":")[1]) for v in ids]
        reg = [region_of(F, p) for p in pos]
        local = np.array([r != "Outside gene" for r in reg])
        z_loc = _pwas_z(w[local], z[local], R[np.ix_(local, local)]) if local.any() else np.nan
        row = {"gene": gene, "set": st, "n_weights": len(wv), "n_matched": len(ids),
               "cv_r2": cv.loc[(gene, st), "cv_r2"] if (gene, st) in cv.index else np.nan,
               "z_file": res.loc[(gene, st), "z_score"] if (gene, st) in res.index else np.nan,
               "q_file": res.loc[(gene, st), "q_fdr"] if (gene, st) in res.index else np.nan,
               "z": z_rep, "p": _p(z_rep), "z_in_gene": z_loc, "p_in_gene": _p(z_loc)}
        for tag, ref, z_l in ([("lead", lead["dose"], lead["z"])] if lead else []) + [("window_top", top_dose, zall[top_id][0])]:
            r = np.nan_to_num(np.array([np.corrcoef(X[v], ref)[0, 1] for v in ids]))
            zc, n_drop = _conditional_z(w, z, R, r, z_l)
            row.update({f"z_cond_{tag}": zc, f"p_cond_{tag}": _p(zc), f"n_dropped_{tag}": n_drop,
                        f"max_r2_{tag}": float(np.max(r ** 2)) if len(r) else np.nan})
        row.update({"lead_locus": lead["locus"] if lead else "", "lead_id": lead["id"] if lead else "",
                    "lead_p": lead["P"] if lead else np.nan, "window_top_id": top_id, "window_top_p": zall[top_id][1]})
        z_rows.append(row)
        r_lead = (np.array([np.corrcoef(X[v], lead["dose"])[0, 1] for v in ids]) if lead else np.full(len(ids), np.nan))
        for i, v in enumerate(ids):
            var_rows.append({
                "gene": gene, "set": st, "variant_id": v, "pos": pos[i],
                "dist_to_tss": (pos[i] - (F["tss"] + 1)) * (1 if F["strand"] == "+" else -1),
                "region": reg[i], "vep_class": vep.get((gene, v), vep.get((gene, _flip(v)), "")),
                "weight": w[i], "z_gwas": z[i], "p_gwas": zz[v][1],
                "contribution": w[i] * z[i] / denom,   # sums to the PWAS z
                "r2_lead": r_lead[i] ** 2,
                **{f"score_{m}": window[m].get(v, np.nan) for m in MODELS},
                **{f"rank_{m}": ranks[m].get(v, ranks[m].get(_flip(v), np.nan)) for m in MODELS}})
    zt, vt = pd.DataFrame(z_rows), pd.DataFrame(var_rows)
    vt["abs_contribution"] = vt["contribution"].abs()
    bad = zt[(zt["z"] - zt["z_file"]).abs() > Z_TOL]
    print(f"\nReproduction: {len(zt) - len(bad)}/{len(zt)} PWAS z match pwas_results.tsv (|dz| <= {Z_TOL})")
    if len(bad):
        print(bad[["gene", "set", "z", "z_file", "n_weights", "n_matched"]].to_string(index=False))
    return zt, vt


def region_contribution(vt: pd.DataFrame) -> pd.DataFrame:
    """Share of |PWAS z contribution| by target-transcript region, per set."""
    return (vt.groupby(["gene", "set", "region"])["abs_contribution"].sum()
            / vt.groupby(["gene", "set"])["abs_contribution"].sum()).unstack("region").fillna(0)


def gtex_qtls(paths: dict, ens_id: str, geno_gene: pd.DataFrame) -> pd.DataFrame:
    """GTEx lung eQTL / sQTL credible-set variants of the gene, with their CPTAC r^2 with DRIVER."""
    drv_dose = _dose(geno_gene[DRIVER]) if DRIVER in geno_gene else None
    rows = []
    for kind, path in paths.items():
        q = pd.read_parquet(path)
        gene_src = q["gene_id"] if "gene_id" in q.columns else q["phenotype_id"]
        q = q[gene_src.astype(str).str.contains(ens_id)].copy()
        parts = q["variant_id"].str.split("_", expand=True)   # chrN_pos_ref_alt_b38
        q["vid"] = parts[0] + ":" + parts[1] + ":" + parts[2] + ":" + parts[3]
        cs_col = next((c for c in ["cs_id", "cs", "credible_set"] if c in q.columns), None)
        for v in q.itertuples():
            g_id = v.vid if v.vid in geno_gene else (_flip(v.vid) if _flip(v.vid) in geno_gene else None)
            r2 = (np.corrcoef(_dose(geno_gene[g_id]), drv_dose)[0, 1] ** 2
                  if g_id is not None and drv_dose is not None else np.nan)
            rows.append({"kind": kind, "phenotype_id": v.phenotype_id, "cs": getattr(v, cs_col) if cs_col else "",
                         "variant_id": v.vid, "pip": v.pip, "afc": getattr(v, "afc", np.nan), "r2_driver_cptac": r2,
                         "is_driver": v.vid in (DRIVER, _flip(DRIVER))})
        print(f"\nGTEx lung {kind}s of {FOCUS} ({ens_id}): {len(q)} credible-set rows, {q['phenotype_id'].nunique()} phenotypes")
    return pd.DataFrame(rows)


def locus_ld(geno: dict, gwas_z: pd.DataFrame, lead: dict) -> pd.DataFrame:
    """CPTAC-genotyped variants in the LOCUS_GENES windows: GWAS P and r^2 with the CHRNA5 lead and with DRIVER."""
    loc_geno = pd.concat([geno[g] for g in LOCUS_GENES], axis=1)
    loc_geno = loc_geno.loc[:, ~loc_geno.columns.duplicated()]
    lead_d, drv_d = lead["dose"], _dose(geno[FOCUS][DRIVER])
    zl = match_z(gwas_z, loc_geno.columns)
    locus = pd.DataFrame({"variant_id": loc_geno.columns, "pos": [int(c.split(":")[1]) for c in loc_geno.columns]})
    locus["p_gwas"] = [zl[v][1] if v in zl else np.nan for v in locus["variant_id"]]
    X = loc_geno.apply(_dose)
    locus["r2_lead"] = X.corrwith(lead_d).to_numpy() ** 2
    locus["r2_driver"] = X.corrwith(drv_d).to_numpy() ** 2
    locus = locus.sort_values("pos").reset_index(drop=True)
    gw = locus[locus["p_gwas"] < 5e-8]
    print(f"\n15q25: {len(locus):,} CPTAC-genotyped variants in the {', '.join(LOCUS_GENES)} windows "
          f"({locus['pos'].min():,}-{locus['pos'].max():,}); lead {lead['id']} (P = {lead['P']:.2g})")
    print(f"  genome-wide significant: {len(gw)}; their r2 with the lead: median {gw['r2_lead'].median():.2f}, "
          f"max r2 with {DRIVER}: {gw['r2_driver'].max():.3f}")
    print(f"  r2(lead, driver) = {np.corrcoef(lead_d, drv_d)[0, 1] ** 2:.4f}; variants with r2 >= 0.5 to the driver:")
    print(locus[locus["r2_driver"] >= 0.5].round(4).to_string(index=False))
    return locus


# ---------------------------------------------------------------------------
# Protein vs RNA by genotype
# ---------------------------------------------------------------------------
def case_genotypes(geno: dict, genes, sample_map: dict) -> pd.DataFrame:
    """Genotype matrix of the genes (variants pooled) indexed by CPTAC case id."""
    g = pd.concat([geno[x] for x in dict.fromkeys(genes)], axis=1)
    g = g.loc[:, ~g.columns.duplicated()]
    g.index = g.index.map(lambda s_: sample_map.get(s_))
    return g[g.index.notna() & ~g.index.duplicated()]


def case_dose(cg: pd.DataFrame, v: str, cases):
    """Dosage of v's ALT allele per case (genotyped with swapped alleles -> 2 - dosage); None if not genotyped."""
    col = v if v in cg.columns else (_flip(v) if _flip(v) in cg.columns else None)
    if col is None:
        return None
    d = _dose(cg.loc[cases, col])
    return d if col == v else 2 - d


def protein_rna(prot: pd.Series, rna: pd.Series, pg: pd.DataFrame, gwas_z: pd.DataFrame):
    """Protein and RNA (z-scored) on dosage per PQTL_VARIANTS variant; protein - RNA with a bootstrap 95% CI."""
    cases = [c for c in prot.index if c in pg.index and pd.notna(prot[c]) and pd.notna(rna[c])]
    yp = ((prot[cases] - prot[cases].mean()) / prot[cases].std()).to_numpy(float)
    yr = ((rna[cases] - rna[cases].mean()) / rna[cases].std()).to_numpy(float)
    print(f"\nProtein vs RNA: {FOCUS} in {len(cases)} genotyped normal-tissue patients "
          f"(z-scored; effects in SD per ALT allele); RNA-protein r = {np.corrcoef(yp, yr)[0, 1]:.3f}")
    zl = match_z(gwas_z, pg.columns)
    rng = np.random.default_rng(SEED)
    rows = []
    for lab, v in PQTL_VARIANTS.items():
        dser = case_dose(pg, v, cases)
        if dser is None:
            print(f"  {lab}: {v} not genotyped")
            continue
        col = v if v in pg.columns else _flip(v)
        d = dser.to_numpy()
        bp, sp_, pp = _ols(yp, [d])
        br, sr, pr = _ols(yr, [d])
        bc, sc, pc = _ols(yp, [d, yr])
        boot = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(d), len(d))
            if d[i].std() == 0:
                continue
            boot.append(_ols(yp[i], [d[i]])[0] - _ols(yr[i], [d[i]])[0])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"label": lab, "variant_id": v,
                     "genotype_counts": pd.Series(np.round(d)).value_counts().sort_index().to_dict(),
                     "alt_freq": d.mean() / 2, "beta_protein": bp, "p_protein": pp, "beta_rna": br, "p_rna": pr,
                     "beta_protein_given_rna": bc, "p_protein_given_rna": pc,
                     "diff_protein_minus_rna": bp - br, "diff_ci_lo": lo, "diff_ci_hi": hi,
                     "p_gwas": zl.get(col, (np.nan, np.nan))[1]})
    pq = pd.DataFrame(rows)
    print(pq.round(4).to_string(index=False))
    patients = pd.DataFrame({"case_id": cases, "dosage_driver": _dose(pg.loc[cases, DRIVER]).to_numpy(),
                             "protein": prot[cases].to_numpy(), "rna": rna[cases].to_numpy(),
                             "protein_z": yp, "rna_z": yr})
    return pq, patients, cases


# ---------------------------------------------------------------------------
# Splicing
# ---------------------------------------------------------------------------
def junction_matrix(junction_dir, bam_case: pd.Series, jg: pd.DataFrame) -> pd.DataFrame:
    """Junction reads (cases x (intron_start, intron_end)) of FOCUS in the genotyped patients."""
    jc = pd.read_csv(Path(junction_dir) / "junction_counts.tsv", sep="\t")
    jc = jc[jc["region"] == FOCUS]
    JM = jc.pivot_table(index="file_id", columns=["intron_start", "intron_end"], values="n_reads",
                        aggfunc="sum", fill_value=0)
    JM.index = JM.index.map(bam_case.get)
    JM = JM.loc[[c for c in JM.index if c in jg.index]]
    print(f"\nSplicing: {FOCUS} junctions in {len(JM)} genotyped normal-lung RNA-seq patients ({JM.shape[1]:,} junctions)")
    return JM


def splice_structure(JM: pd.DataFrame, F: dict, fasta) -> dict:
    """Canonical introns and exons of FOCUS (from the junction reads), DRIVER's place on the transcript strand, and
    the cryptic exon's splice sites, length and stop codons in the reading frame of the downstream exons."""
    chrom, strand, span = F["chrom"], F["strand"], F["body"]
    tot = JM.sum()
    juncs = [k for k in tot.index if span[0] <= k[0] and k[1] <= span[1]]
    canon = sorted(k for k in juncs
                   if tot[k] / tot[[q for q in juncs if q[0] == k[0] or q[1] == k[1]]].sum() >= CANON_SHARE
                   and (JM[k] > 0).mean() >= CANON_MIN_PATIENT)
    assert SKIP_JUNCTION in canon, f"{SKIP_JUNCTION} is not a canonical intron"
    exons = [(span[0], canon[0][0])] + [(a[1], b[0]) for a, b in zip(canon[:-1], canon[1:])] + [(canon[-1][1], span[1])]
    tx_order = (lambda x: x) if strand == "+" else (lambda x: x[::-1])
    exons_tx, introns_tx = tx_order(exons), tx_order(canon)
    print(f"  {len(canon)} canonical introns, {len(exons)} exons (span {span[0]:,}-{span[1]:,}, {strand} strand)")

    _, p1, ref, alt = DRIVER.split(":")
    d0 = int(p1) - 1
    ia, ib = min(canon, key=lambda ab: 0 if ab[0] <= d0 < ab[1] else min(abs(d0 - ab[0]), abs(d0 - ab[1] + 1)))
    i_num = introns_tx.index((ia, ib)) + 1
    don_pos = (d0 - ia if strand == "+" else (ib - 1) - d0) + 1
    donor8 = _tx(fasta, chrom, ia, ia + 8, "+") if strand == "+" else _tx(fasta, chrom, ib - 8, ib, "-")
    up_exon = exons_tx[i_num - 1]
    print(f"  {DRIVER}: intron {i_num} ({ia:,}-{ib:,}), donor +{don_pos}; donor +1..+8 {donor8}; "
          f"ALT {(ref if strand == '+' else ref.translate(_COMP))}>{(alt if strand == '+' else alt.translate(_COMP))} "
          f"(transcript strand); exon {i_num} upstream of it is {up_exon[1] - up_exon[0]} bp")

    cx = _tx(fasta, chrom, *CRYPTIC_EXON, strand)
    if strand == "-":
        acc2 = _tx(fasta, chrom, CRYPTIC_EXON[1], CRYPTIC_EXON[1] + 2, "-")
        don2 = _tx(fasta, chrom, CRYPTIC_EXON[0] - 2, CRYPTIC_EXON[0], "-")
    else:
        acc2 = _tx(fasta, chrom, CRYPTIC_EXON[0] - 2, CRYPTIC_EXON[0], "+")
        don2 = _tx(fasta, chrom, CRYPTIC_EXON[1], CRYPTIC_EXON[1] + 2, "+")
    mature = "".join(_tx(fasta, chrom, a, b, strand) for a, b in exons_tx[i_num - 1:])   # upstream exon onward

    def run(seq, f):
        cod = [seq[i:i + 3] for i in range(f, len(seq) - 2, 3)]
        return next((i for i, c in enumerate(cod) if c in STOPS), len(cod))

    frame = max(range(3), key=lambda f: run(mature, f))
    cx_off = (frame - len(mature[:up_exon[1] - up_exon[0]])) % 3
    cx_stops = [i + 1 for i, c in enumerate(cx[k:k + 3] for k in range(cx_off, len(cx) - 2, 3)) if c in STOPS]
    n_down = len(exons_tx) - i_num - 1   # exon junctions downstream of the cryptic exon
    print(f"  cryptic exon {CRYPTIC_EXON[0]:,}-{CRYPTIC_EXON[1]:,}: {len(cx)} bp ({'in frame' if len(cx) % 3 == 0 else 'frameshift'}), "
          f"acceptor ..{acc2}, donor {don2}..; ORF frame {frame} of exon {i_num} ({run(mature, frame)} codons to the first stop); "
          f"stop codons in the cryptic exon at codon(s) {cx_stops or 'none'}; {n_down} exon junctions downstream "
          f"(NMD rule, a premature stop upstream of the last exon junction: {'met' if cx_stops and n_down else 'not met'})")
    return {"chrom": chrom, "strand": strand, "juncs": juncs, "canon": canon, "exons_tx": exons_tx, "d0": d0,
            "alt": alt, "ia": ia, "ib": ib, "i_num": i_num, "cx_len": len(cx), "cx_off": cx_off, "cx_stops": cx_stops}


def cryptic_exon_transcripts(gtf_path, chrom: str) -> list:
    """GENCODE transcripts of FOCUS with the cryptic exon as an exon (exact coordinates; exon_number 5'->3')."""
    out = []
    with gzip.open(gtf_path, "rt") as f:
        for line in f:
            if "\texon\t" not in line or f'gene_name "{FOCUS}";' not in line:
                continue
            c = line.split("\t")
            if c[0] == chrom and int(c[3]) - 1 == CRYPTIC_EXON[0] and int(c[4]) == CRYPTIC_EXON[1]:
                a = dict(kv.strip().split(" ", 1) for kv in c[8].strip().rstrip(";").split(";") if kv.strip())
                out.append((a["transcript_name"].strip('"'), a["transcript_type"].strip('"'), int(a["exon_number"])))
    print("  cryptic exon in GENCODE: " + ("; ".join(f"{n} ({t}), exon {e}" for n, t, e in out) or "no transcript"))
    return out


def splicing_by_genotype(JM: pd.DataFrame, S: dict, jg: pd.DataFrame, mapped: pd.Series, bam_case: pd.Series):
    """Per patient: cryptic-exon inclusion, background minor-junction share and junction RPM; each on the dosage
    of every SPLICE_VARIANTS variant (HC3)."""
    jcases = list(JM.index)
    cry = JM[CRYPTIC_JUNCTIONS].sum(axis=1)
    skip = JM[SKIP_JUNCTION]
    i2_sites = {SKIP_JUNCTION[0], SKIP_JUNCTION[1]}
    bg_minor = [k for k in S["juncs"] if k not in S["canon"] and k not in CRYPTIC_JUNCTIONS and not (i2_sites & set(k))]
    bg_canon = [k for k in S["canon"] if k != SKIP_JUNCTION]
    ju = pd.DataFrame({"cryptic_reads": cry, "skip_reads": skip,
                       "inclusion": (cry / 2) / (cry / 2 + skip),
                       "bg_minor_reads": JM[bg_minor].sum(axis=1), "bg_canonical_reads": JM[bg_canon].sum(axis=1),
                       "junction_rpm": JM[S["juncs"]].sum(axis=1) / mapped.rename(index=bam_case).loc[jcases] * 1e6},
                      index=jcases)
    ju["bg_share"] = ju["bg_minor_reads"] / (ju["bg_minor_reads"] + ju["bg_canonical_reads"])
    raw = {"cryptic inclusion (logit)": "inclusion", "background minor share (logit)": "bg_share",
           "junction reads (log2 RPM)": "junction_rpm"}
    rows = []
    for lab, v in SPLICE_VARIANTS.items():
        d = case_dose(jg, v, jcases)
        if d is None:
            print(f"  {lab}: {v} not genotyped")
            continue
        ju[f"dosage {lab}"] = d.to_numpy()
        gt = d.round()
        for name, y, ok in [
                ("cryptic inclusion (logit)", _logit(ju["inclusion"]),
                 (ju["cryptic_reads"] / 2 + ju["skip_reads"] >= MIN_JUNC_READS) & ju["inclusion"].between(0, 1, inclusive="neither")),
                ("background minor share (logit)", _logit(ju["bg_share"]),
                 (ju["bg_minor_reads"] + ju["bg_canonical_reads"] >= MIN_JUNC_READS) & ju["bg_share"].between(0, 1, inclusive="neither")),
                ("junction reads (log2 RPM)", np.log2(ju["junction_rpm"]), ju["junction_rpm"] > 0)]:
            b, se, p = _hc3(y[ok], d[ok])
            rows.append({"variant": lab, "variant_id": v, "measure": name, "n": int(ok.sum()),
                         "beta_per_allele": b, "se": se, "p": p,
                         **{f"median_gt{int(k)}": m for k, m in ju.loc[ok, raw[name]].groupby(gt[ok]).median().items()},
                         **{f"n_gt{int(k)}": int(m) for k, m in gt[ok].value_counts().sort_index().items()}})
    sp = pd.DataFrame(rows)
    print("  per-allele effects (HC3); medians by genotype on the raw scale (inclusion / share / RPM):")
    print(sp.round({c: 5 for c in sp.columns if c != "p"}).to_string(index=False, formatters={"p": "{:.2g}".format}))
    return sp, ju


def eisa(junction_dir, mapped: pd.Series, bam_case: pd.Series, jg: pd.DataFrame, prot: pd.Series, cases):
    """Exon-intron split: log2 CPM of exonic (mature mRNA) and intronic + boundary (pre-mRNA) sense reads, and their
    difference, on dosage (HC3); protein (log2 TMT ratio) on dosage alongside."""
    ei = pd.read_csv(Path(junction_dir) / "exon_intron_counts.tsv", sep="\t")
    ei = ei[ei["region"] == FOCUS]
    ex_ = ei[ei["read_class"] == "exon"].groupby("orientation")["n_reads"].sum()
    in_ = ei[ei["read_class"] == "intron"].groupby("orientation")["n_reads"].sum()
    sense = ex_.idxmax()
    EI = ei[ei["orientation"] == sense].pivot_table(index="file_id", columns="read_class", values="n_reads",
                                                    aggfunc="sum", fill_value=0)
    EI["pre"] = EI["intron"] + (EI["boundary"] if "boundary" in EI else 0)
    EI["mapped_reads"] = mapped.loc[EI.index].to_numpy()
    EI.index = EI.index.map(bam_case.get)
    EI = EI.loc[[c for c in EI.index if c in jg.index]]
    EI["log2_exon"] = np.log2((EI["exon"] + 1) / EI["mapped_reads"] * 1e6)
    EI["log2_pre"] = np.log2((EI["pre"] + 1) / EI["mapped_reads"] * 1e6)
    print(f"\nEISA at {FOCUS}, {len(EI)} patients; sense strand '{sense}': "
          f"{ex_[sense] / ex_.sum():.1%} of exonic and {in_[sense] / in_.sum():.1%} of intronic reads; "
          f"median per patient: exonic {EI['exon'].median():,.0f}, pre-mRNA {EI['pre'].median():,.0f} reads")
    rows = []
    for lab, v in SPLICE_VARIANTS.items():
        d = case_dose(jg, v, list(EI.index))
        if d is None:
            continue
        EI[f"dosage {lab}"] = d.to_numpy()
        for name, y in [("exonic (mature mRNA)", EI["log2_exon"]), ("intronic + boundary (pre-mRNA)", EI["log2_pre"]),
                        ("exonic - pre-mRNA (post-transcriptional)", EI["log2_exon"] - EI["log2_pre"])]:
            b, se, p = _hc3(y, d)
            rows.append({"variant": lab, "variant_id": v, "measure": name, "n": len(y),
                         "log2_per_allele": b, "se": se, "p": p, "fold_per_allele": 2 ** b})
        dp = case_dose(jg, v, list(cases))
        b, se, p = _hc3(prot[cases].astype(float), dp)
        rows.append({"variant": lab, "variant_id": v, "measure": "protein (log2 TMT ratio)", "n": len(cases),
                     "log2_per_allele": b, "se": se, "p": p, "fold_per_allele": 2 ** b})
    ea = pd.DataFrame(rows)
    print(ea.round({c: 4 for c in ea.columns if c != "p"}).to_string(index=False, formatters={"p": "{:.2g}".format}))
    return ea, EI


def driver_family(sp: pd.DataFrame, ea: pd.DataFrame) -> pd.DataFrame:
    """BH across DRIVER's five per-allele tests: NMD-exon inclusion, mature mRNA, pre-mRNA, their difference, protein."""
    fam = pd.concat([sp.loc[(sp["variant_id"] == DRIVER) & (sp["measure"] == "cryptic inclusion (logit)"), ["measure", "p"]],
                     ea.loc[ea["variant_id"] == DRIVER, ["measure", "p"]]], ignore_index=True)
    assert len(fam) == 5, fam
    fam["p_bh"] = stats.bh(fam["p"])
    print(f"\n{DRIVER}: BH across its {len(fam)} per-allele tests:")
    print(fam.to_string(index=False, formatters={"p": "{:.2g}".format, "p_bh": "{:.2g}".format}))
    return fam


# ---------------------------------------------------------------------------
# ISM
# ---------------------------------------------------------------------------
def prediction_sd(ism_scores_dir) -> dict:
    """SD of each model's reference predictions over the ISM genes (run_ism.py), as ism.py."""
    refs = {m: [] for m in MODELS}
    files = sorted(Path(ism_scores_dir).glob("*.h5"))
    for h5_path in files:
        with h5py.File(h5_path, "r") as f:
            refs["pastl"].append(float(f.attrs["ref_pastl"]))
            refs["enf"].append(float(f.attrs["ref_enformer"]))
    sd = {m: float(np.std(refs[m], ddof=1)) for m in MODELS}
    print(f"\nSD of the reference predictions over the {len(files)} ISM genes: "
          + ", ".join(f"{MODEL_LABEL[m]} {sd[m]:.4f}" for m in MODELS))
    return sd


def load_window_ism(path):
    """Full-window ISM of run_window_ism.py: metadata and one row per substitution (signed deltas)."""
    with h5py.File(path, "r") as f:
        meta = {k: (f.attrs[k].decode() if isinstance(f.attrs[k], bytes) else f.attrs[k]) for k in f.attrs}
        d = pd.DataFrame({"position": f["position"][:].astype(np.int64),
                          "ref": f["ref_base"][:].astype(str), "alt": f["alt_base"][:].astype(str),
                          "pastl": f["pastl_delta"][:], "enf": f["enformer_delta"][:]})
    return meta, d


def window_ism_positions(d: pd.DataFrame, pred_sd: dict, S: dict) -> pd.DataFrame:
    """Effect per position (largest |ALT - REF| / SD of predictions over its substitutions); reports the DRIVER intron's
    donor positions and the DRIVER substitution."""
    fw = d.drop_duplicates(["position", "alt"])
    fw_pos = pd.DataFrame({m: (fw[m].abs() / pred_sd[m]).groupby(fw["position"]).max() for m in MODELS})
    ia, ib, i_num, d0 = S["ia"], S["ib"], S["i_num"], S["d0"]
    don = {k: (ia + k - 1 if S["strand"] == "+" else ib - k) for k in range(1, 9)}   # intron i_num donor +k, 0-based
    drv = fw[(fw["position"] == d0) & (fw["alt"] == S["alt"])]
    assert len(drv) == 1, f"{DRIVER} not found in the full-window ISM"
    print(f"\nFull-window ISM of {FOCUS}: {len(fw_pos):,} positions; effect per position (SD of predictions)")
    for m in MODELS:
        top = fw_pos[m].idxmax()
        k = [k for k, q in don.items() if q == top]
        print(f"  {MODEL_LABEL[m]}: top position {top:,} ({fw_pos[m].max():.4f})"
              + (f", intron {i_num} donor +{k[0]}" if k else ""))
    print(pd.DataFrame({f"intron {i_num} donor +{k}": fw_pos.loc[q] for k, q in don.items()}).T.round(4).to_string())
    for m in MODELS:
        print(f"  {DRIVER} substitution: {MODEL_LABEL[m]} {abs(drv[m].iloc[0]) / pred_sd[m]:.4f} SD; its position is in "
              f"the top {100 * (fw_pos[m] >= fw_pos.loc[d0, m]).mean():.2f}% of positions")
    return fw_pos


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _style(ax):
    ax.tick_params(length=2.5, width=palette.LW, pad=2)
    for sp_ in ax.spines.values():
        sp_.set_linewidth(palette.LW)
    ax.minorticks_off()


def _txt(ax, x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    return ax.text(x, y, s, **kw)


def _p_fmt(p):
    if p >= 0.001:
        return f"$P$ = {p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"$P$ = {m} × 10$^{{{int(e)}}}$"


def gtf_exons(gtf_path, genes) -> dict:
    """All GENCODE exons of each gene, merged (0-based half-open), and the gene's strand."""
    keys = {g: f'gene_name "{g}";' for g in genes}
    rows = []
    with gzip.open(gtf_path, "rt") as f:
        for line in f:
            if "\texon\t" not in line or not any(k in line for k in keys.values()):
                continue
            c = line.split("\t")
            g = next(g for g, k in keys.items() if k in c[8])
            rows.append((g, c[0], int(c[3]) - 1, int(c[4]), c[6]))
    ex = pd.DataFrame(rows, columns=["gene", "chrom", "start", "end", "strand"])
    merged = {}
    for g, sub in ex.groupby("gene"):
        iv = []
        for a_, b_ in sorted(zip(sub["start"], sub["end"])):
            if iv and a_ <= iv[-1][1]:
                iv[-1] = (iv[-1][0], max(iv[-1][1], b_))
            else:
                iv.append((a_, b_))
        merged[g] = {"exons": iv, "strand": sub["strand"].iloc[0]}
    return merged


def draw_locus(ax, ax_genes, ax_z, locus, lead_id, zt, track_exons, chrom):
    """15q25 regional plot coloured by r^2 with the CHRNA5 lead over the gene tracks, and the CTSH PWAS z bars."""
    lc = locus.dropna(subset=["p_gwas"]).copy()
    lc["mb"] = lc["pos"] / 1e6
    lc = lc[lc["mb"].between(*LOCUS_XLIM_MB)]
    lc["nl"] = -np.log10(lc["p_gwas"])
    lc = lc.sort_values("r2_lead")
    sc = ax.scatter(lc["mb"], lc["nl"], c=lc["r2_lead"], cmap=R2_CMAP, vmin=0, vmax=1, s=4, lw=0,
                    rasterized=True, zorder=2)
    ld = lc[lc["variant_id"] == lead_id]
    dr = lc[lc["variant_id"] == DRIVER]
    ax.scatter(ld["mb"], ld["nl"], marker="D", s=12, facecolor="black", edgecolor="white", lw=0.3, zorder=4)
    ax.scatter(dr["mb"], dr["nl"], marker="*", s=40, c=dr["r2_lead"], cmap=R2_CMAP, vmin=0, vmax=1,
               edgecolor="black", lw=0.5, zorder=4)   # filled with its own r2 with the lead
    for sub, lab in [(ld, "CHRNA5 lead"), (dr, "CTSH driver")]:   # label above-right, clear of the points
        if len(sub):
            ax.annotate(lab, xy=(sub["mb"].iloc[0], sub["nl"].iloc[0]), xytext=LOCUS_LABEL_OFFSET,
                        textcoords="offset points", ha="left", va="bottom", fontsize=FS, zorder=5)
    ax.axhline(-np.log10(5e-8), color=palette.REF_GREY, lw=palette.REF_LW, zorder=1)
    ax.set_xlim(*LOCUS_XLIM_MB)
    ax.set_ylim(0, LOCUS_YMAX)
    ax.set_yticks(LOCUS_YTICKS)
    ax.set_xticks([])
    ax.set_ylabel("LUAD GWAS −log$_{10}$ $P$")
    ax.spines[["top", "right", "bottom"]].set_visible(False)   # y-axis only
    ax.spines["left"].set_position(("outward", AXIS_OFFSET))
    ax.spines["left"].set_bounds(0, LOCUS_YMAX)
    ax.set_anchor("SW")
    _style(ax)
    cax = ax.inset_axes(LOCUS_CBAR_POS)
    cb = plt.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.outline.set_linewidth(palette.LW)
    cax.tick_params(labelsize=FS, length=1.5, width=palette.LW, pad=1)
    cax.set_title("$r^2$ with CHRNA5 lead", fontsize=FS, pad=1.5)
    # gene tracks: GENCODE exons collapsed, dashed introns with strand chevrons
    chev_step = (LOCUS_XLIM_MB[1] - LOCUS_XLIM_MB[0]) * TRACK_CHEVRON_FRAC
    for g in LOCUS_TRACK_GENES:
        y_ = 0
        ex, strand_ = track_exons[g]["exons"], track_exons[g]["strand"]
        g0, g1 = ex[0][0] / 1e6, ex[-1][1] / 1e6
        _txt(ax_genes, (g0 + g1) / 2, y_ + 0.5, f"{g} →" if strand_ == "+" else f"← {g}", style="italic",
             ha="center", va="bottom")
        ax_genes.plot([g0, g1], [y_, y_], color=TRACK_GREY, lw=0.35, ls=(0, (2, 1.2)), zorder=1)
        for (a_, b_), (c_, _) in zip(ex[:-1], ex[1:]):   # chevrons inside introns
            i0, i1 = b_ / 1e6, c_ / 1e6
            n_ch = int((i1 - i0) // chev_step)
            for xm in (np.linspace(i0, i1, n_ch + 2)[1:-1] if n_ch else []):
                ax_genes.plot([xm], [y_], marker="<" if strand_ == "-" else ">", ms=1.3, mew=0, color=TRACK_GREY, zorder=2)
        ex_h = TRACK_EXON_PT / (ax_genes.get_position().height * ax_genes.figure.get_figheight() * 72) * 2.2   # pt -> data (ylim span 2.2)
        for a_, b_ in ex:
            ax_genes.add_patch(patches.Rectangle((a_ / 1e6, y_ - ex_h / 2), max((b_ - a_) / 1e6, 0.0004), ex_h,
                                                 color=TRACK_GREY, lw=0, zorder=3))
    ax_genes.set_xlim(*LOCUS_XLIM_MB)
    ax_genes.add_artist(patches.ConnectionPatch(
        (float(dr["mb"].iloc[0]), float(dr["nl"].iloc[0])), (float(dr["mb"].iloc[0]), -ex_h / 2), coordsA=ax.transData,
        coordsB=ax_genes.transData, color=palette.REF_GREY, lw=palette.REF_LW, shrinkA=3.2, shrinkB=0,
        zorder=0.5))   # DRIVER: star down to the gene track
    # square block: plot + gene track
    fh, fw = ax.figure.get_figheight(), ax.figure.get_figwidth()
    p0, q0 = ax.get_position(original=True), ax_genes.get_position(original=True)
    h_plot, h_extra = p0.height * fh, (p0.y0 - q0.y0) * fh
    ax.set_box_aspect(h_plot / (h_plot + h_extra))
    ax.apply_aspect()
    p_, q_ = ax.get_position(), ax_genes.get_position()
    ax_genes.set_position([p_.x0, q_.y0, p_.width, q_.height])
    zb_ = q_.y0 - AXIS_OFFSET / 72 / fh   # the gene-track x-axis line
    ax_z.set_position([p_.x1 + LOCUS_BAR_GAP_IN / fw, zb_, LOCUS_BAR_W_IN / fw, p_.y1 - zb_])
    ax_genes.set_ylim(-0.6, 1.6)
    ax_genes.set_xticks([]); ax_genes.set_yticks([])
    ax_genes.spines[["top", "right", "left"]].set_visible(False)
    ax_genes.spines["bottom"].set_position(("outward", AXIS_OFFSET))
    ax_genes.spines["bottom"].set_linewidth(palette.LW)
    x0_bp, x1_bp = int(LOCUS_XLIM_MB[0] * 1e6), int(LOCUS_XLIM_MB[1] * 1e6)
    ax_genes.annotate(f"{chrom}:{x0_bp:,}-{x1_bp:,} ({(x1_bp - x0_bp) / 1e3:,.0f} kb)",
                      xy=(0, 0), xycoords="axes fraction", xytext=(0, -(AXIS_OFFSET + 3)),
                      textcoords="offset points", ha="left", va="top", fontsize=FS, annotation_clip=False)
    # CTSH PWAS z per PASTL set: as run, conditioned on the CHRNA5 lead, in-gene weights only
    groups = [("As run", "z"), ("Conditioned\non CHRNA5 lead", "z_cond_lead"), ("In-gene\nweights only", "z_in_gene")]
    n_set = len(LOCUS_Z_SETS)
    offs = (np.arange(n_set) - (n_set - 1) / 2) * (LOCUS_BAR_H + LOCUS_BAR_GAP)
    vmax = 0
    for gi, (_, col) in enumerate(groups):
        for si, st in enumerate(LOCUS_Z_SETS):
            v = float(zt[(zt["gene"] == FOCUS) & (zt["set"] == st)][col].iloc[0])
            y_ = gi + offs[si]   # 250K at the top of each group
            ax_z.barh(y_, v, height=LOCUS_BAR_H, color=palette.PASTL, alpha=LOCUS_SET_ALPHA[si], lw=0, zorder=2)
            _txt(ax_z, v + 0.08, y_, f"{v:.1f}", ha="left", va="center")
            if gi == 0:   # set labels inside the first group's bars
                _txt(ax_z, 0.1, y_, st.split("_")[1], ha="left", va="center", zorder=3)
            vmax = max(vmax, v)
    ax_z.axvline(norm.isf(0.025), color=palette.REF_GREY, linewidth=palette.REF_LW, zorder=1)
    _txt(ax_z, norm.isf(0.025) + 0.1, -0.6, "$P$ = 0.05", color=palette.REF_GREY, ha="left", va="center")
    ax_z.set_yticks(range(len(groups)), [g for g, _ in groups])
    ax_z.set_ylim(len(groups) - 0.5, -0.75)
    ax_z.set_xlim(0, vmax * 1.2)
    ax_z.set_xlabel("CTSH PWAS $z$\n(PASTL top-ranked variants)")
    ax_z.tick_params(axis="y", length=0)
    ax_z.spines[["top", "right"]].set_visible(False)
    _style(ax_z)


def plot_locus_15q25(locus, lead_id, zt, track_exons, chrom, fig_dir):
    fig = pl.canvas(*PANEL_SIZES["b"])
    gs = fig.add_gridspec(2, 2, width_ratios=[3.6, 1.0], height_ratios=[3, 0.35], wspace=0.3, hspace=0.06,
                          left=0.11, right=0.97, bottom=0.1, top=0.93)
    draw_locus(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[0, 1]),
               locus, lead_id, zt, track_exons, chrom)
    pl.save(fig, fig_dir, "locus_15q25")


def _track_top(peak):
    # next 0.01 strictly above the peak plus 5% headroom
    return round((np.floor(peak * 1.05 / 0.01 + 1e-9) + 1) * 0.01, 2)


def _butterfly_axis(ax, top):
    # track y-axis: detached, ticks at the top value in each direction and 0
    ax.set_ylim(-top, top)
    ax.set_yticks([-top, 0, top], [f"{top:.2f}", "0", f"{top:.2f}"])
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_position(("outward", AXIS_OFFSET))
    ax.spines["left"].set_bounds(-top, top)
    ax.axhline(0, color="black", lw=palette.LW, zorder=3)
    _txt(ax, 0.005, 0.98, "PASTL", transform=ax.transAxes, va="top", color=palette.PASTL)
    _txt(ax, 0.005, 0.02, "Enformer", transform=ax.transAxes, va="bottom", color=palette.ENFORMER)


def draw_window_ism(ax_tx, ax_w, ax, ax_zoom, meta, d, pred_sd, vt, track_exons, S):
    """Top to bottom (layout of Avsec et al. 2021, Fig. 4f): CTSH exons, PWAS weights, the full-window track,
    a wedge to the zoom, every substitution around DRIVER."""
    d = d.copy()
    tss, strand = int(meta["tss"]), str(meta["strand"])
    d["rel"] = _rel(d["position"].to_numpy(), tss, strand)
    for m in MODELS:
        d[f"{m}_s"] = d[m].abs() / pred_sd[m]
    xlim_kb = (d["rel"].min() / 1e3, d["rel"].max() / 1e3)
    drv_rel = _rel(S["d0"], tss, strand)
    for ax_ in (ax_tx, ax_w, ax):
        ax_.set_xlim(*xlim_kb)
    ax.add_artist(patches.ConnectionPatch(
        (drv_rel / 1e3, 1), (drv_rel / 1e3, 0), coordsA=ax_tx.get_xaxis_transform(), coordsB=ax.get_xaxis_transform(),
        color=palette.REF_GREY, lw=palette.REF_LW, zorder=0.5))   # DRIVER: one line, gene track to window track
    # CTSH: GENCODE exons collapsed, dashed introns with strand chevrons, name at the left end
    ex = track_exons[FOCUS]["exons"]
    rel_ex = sorted(tuple(sorted(_rel(np.array([a_, b_]), tss, strand) / 1e3)) for a_, b_ in ex)
    g0, g1 = rel_ex[0][0], rel_ex[-1][1]
    ax_tx.plot([g0, g1], [0, 0], color=TRACK_GREY, lw=0.35, ls=(0, (2, 1.2)), zorder=1)
    step = (xlim_kb[1] - xlim_kb[0]) * TRACK_CHEVRON_FRAC
    for (_, e1), (e2, _) in zip(rel_ex[:-1], rel_ex[1:]):
        n_ch = int((e2 - e1) // step)
        for xm in (np.linspace(e1, e2, n_ch + 2)[1:-1] if n_ch else []):
            ax_tx.plot([xm], [0], marker=">", ms=1.3, mew=0, color=TRACK_GREY, zorder=2)   # 5'->3' left to right
    for e0, e1 in rel_ex:
        ax_tx.add_patch(patches.Rectangle((e0, -0.3), max(e1 - e0, 0.15), 0.6, color=TRACK_GREY, lw=0, zorder=3))
    _txt(ax_tx, g0 - 1.5, 0, f"{FOCUS} →", style="italic", ha="right", va="center")
    ax_tx.set_ylim(-0.35, 0.85); ax_tx.axis("off")
    # PWAS weights of the PASTL set (size: share of the PWAS z)
    w = vt[(vt["gene"] == FOCUS) & (vt["set"] == LOCUS_Z_SET)].copy()
    w["rel"] = _rel(w["pos"].to_numpy() - 1, tss, strand)
    strength = w["abs_contribution"] / w["abs_contribution"].max()
    is_drv = (w["variant_id"] == DRIVER).to_numpy()
    ax_w.scatter(w["rel"][~is_drv] / 1e3, np.zeros((~is_drv).sum()), s=3 + 30 * strength[~is_drv],
                 c=WEIGHT_CMAP(strength[~is_drv]), lw=0, zorder=4, clip_on=False)
    drv = w[is_drv]
    ax_w.scatter(drv["rel"] / 1e3, np.zeros(len(drv)), marker="*", s=18, c=WEIGHT_CMAP(strength[is_drv]),
                 edgecolor="black", lw=0.5, zorder=5, clip_on=False)
    _txt(ax_w, xlim_kb[0], 0, "PWAS weights  ", ha="right", va="center")
    ax_w.set_ylim(-0.6, 0.6); ax_w.axis("off")
    # full-window track: max effect per bin, PASTL up, Enformer down
    d["bin"] = (d["rel"] // ISM_BIN_BP) * ISM_BIN_BP
    b = d.groupby("bin")[[f"{m}_s" for m in MODELS]].max()
    ax.fill_between(b.index / 1e3, 0, b["pastl_s"], step="post", color=palette.PASTL, lw=0, zorder=2)
    ax.fill_between(b.index / 1e3, 0, -b["enf_s"], step="post", color=palette.ENFORMER, lw=0, zorder=2)
    _style(ax)
    _butterfly_axis(ax, _track_top(b.max().max()))
    ax.set_ylabel(f"Max effect\nper {ISM_BIN_BP} bp")
    w0, w1 = int(meta["seq_start"]), int(meta["seq_end"])
    ax.annotate(f"{meta['chrom']}:{w0:,}-{w1:,} ({(w1 - w0) / 1e3:,.0f} kb)",
                xy=(0, 0), xycoords=ax.get_yaxis_transform(), xytext=(1.5, -1.5),
                textcoords="offset points", ha="left", va="top", fontsize=FS)
    # zoom: every substitution around the intron donor (transcript strand, 5'->3')
    f_drv = (drv_rel / 1e3 - xlim_kb[0]) / (xlim_kb[1] - xlim_kb[0])
    z_lo = drv_rel - f_drv * 2 * ZOOM_BP
    z_hi = z_lo + 2 * ZOOM_BP
    z = d[(d["rel"] >= z_lo - 1) & (d["rel"] <= z_hi + 1)]
    don_rel = _rel(S["ib"] - 1 if strand == "-" else S["ia"], tss, strand)   # intron +1
    alt_tx = z["alt"].map(lambda a: a.translate(_COMP) if strand == "-" else a)   # substituted base, transcript strand
    jit = alt_tx.map({"A": -0.3, "C": -0.1, "G": 0.1, "T": 0.3})
    keep = ((z["rel"] + jit) >= z_lo) & ((z["rel"] + jit) <= z_hi)
    z, alt_tx, jit = z[keep], alt_tx[keep], jit[keep]
    ax_zoom.vlines(z["rel"] + jit, 0, z["pastl_s"], color=palette.PASTL, lw=0.6, zorder=2)   # PASTL only
    ax_zoom.scatter(z["rel"] + jit, z["pastl_s"], s=1.65 ** 2, marker="s", c=alt_tx.map(BASE_COLORS).values,
                    linewidths=0, zorder=3, clip_on=False)
    ax_zoom.legend(handles=[patches.Patch(facecolor=BASE_COLORS[b_], label=b_) for b_ in "ACGT"], loc="upper right",
                   bbox_to_anchor=(1, 0.8), ncol=4, frameon=False, fontsize=FS, handlelength=0.8 * 1.2,
                   handleheight=0.8, handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
    ax_zoom.axvspan(z_lo - 1, don_rel - 0.5, color="#EEEEEE", lw=0, zorder=0)   # exon
    ax_zoom.axvline(drv_rel, color=palette.REF_GREY, lw=palette.REF_LW, zorder=1)
    _style(ax_zoom)
    top_z = _track_top(z["pastl_s"].max())
    ax_zoom.set_ylim(0, top_z)
    ax_zoom.set_yticks([0, top_z], ["0", f"{top_z:.2f}"])
    ax_zoom.spines[["top", "right"]].set_visible(False)
    ax_zoom.spines["left"].set_position(("outward", AXIS_OFFSET))
    ax_zoom.spines["left"].set_bounds(0, top_z)
    zt_ = ax_zoom.get_xaxis_transform()
    i_num = S["i_num"]
    _txt(ax_zoom, (max(z_lo, don_rel - 0.5 - 32) + don_rel - 0.5) / 2, 0.93, f"exon {i_num}", ha="center", va="top", transform=zt_)
    _txt(ax_zoom, (don_rel - 0.5 + z_hi) / 2, 0.93, f"intron {i_num}", ha="center", va="top", transform=zt_)
    ax_zoom.set_ylabel("PASTL\neffect")
    ax_zoom.xaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
    ax_zoom.set_xlim(z_lo, z_hi)
    ax_zoom.spines["bottom"].set_position(("outward", AXIS_OFFSET))
    ax_zoom.set_xlabel("Position from TSS (bp)")
    # wedge from the zoomed interval on the window track to the zoom (figure coordinates)
    fig = ax.figure
    to_fig = fig.transFigure.inverted()
    (xa0, ya), (xa1, _) = to_fig.transform(ax.transData.transform([(z_lo / 1e3, ax.get_ylim()[0]),
                                                                  (z_hi / 1e3, ax.get_ylim()[0])]))
    zb = ax_zoom.get_position()
    ya -= WEDGE_GAP_PT / 72 / fig.get_figheight()   # start below the coordinate label
    fig.patches.append(patches.Polygon([(xa0, ya), (xa1, ya), (zb.x1, zb.y1), (zb.x0, zb.y1)], closed=True,
                                       transform=fig.transFigure, facecolor="#EEEEEE", edgecolor=palette.REF_GREY,
                                       lw=palette.REF_LW, zorder=0))


def plot_window_ism(meta, d, pred_sd, vt, track_exons, S, fig_dir):
    fig = pl.canvas(*PANEL_SIZES["c"])
    gs = fig.add_gridspec(5, 1, height_ratios=ISM_ROW_RATIOS, hspace=0.05, left=0.2, right=0.97, bottom=0.12, top=0.97)
    draw_window_ism(*[fig.add_subplot(gs[k]) for k in (0, 1, 2, 4)], meta, d, pred_sd, vt, track_exons, S)
    pl.save(fig, fig_dir, "window_ism")


def sense_coverage(coverage_path, bam_case: pd.Series):
    """Per-base sense-strand depth per million mapped reads, per case (count_coverage.py), and its first base."""
    z = np.load(coverage_path)
    s_, a_ = z["sense"], z["antisense"]
    cov = s_ if s_.sum() >= a_.sum() else a_   # the dominant strand is sense (as the EISA)
    cpm = pd.DataFrame(cov / z["mapped_reads"][:, None] * 1e6, index=pd.Index(z["file_id"]).map(bam_case.get))
    return cpm.groupby(level=0).mean(), int(z["start"])


def draw_sashimi(ax_tt, ax_cr, ax_gene, cpm, c0, ju, JM, S):
    """Measured RNA-seq coverage and junction reads by DRIVER genotype, over the two isoform models; transcript
    strand 5' -> 3' left to right."""
    gt = ju[f"dosage {list(SPLICE_VARIANTS)[0]}"].round().astype(int)
    gt = gt[gt.index.isin(cpm.index)]
    x0, x1 = SASHIMI_XLIM
    xs = np.arange(x0, x1)
    i_num, strand, d0 = S["i_num"], S["strand"], S["d0"]
    ex2, ex3 = S["exons_tx"][i_num - 1], S["exons_tx"][i_num]   # exons upstream and downstream of DRIVER's intron
    jn = {k: JM[k] for k in [SKIP_JUNCTION] + CRYPTIC_JUNCTIONS}
    n_max = max(jn[SKIP_JUNCTION].loc[gt.index[sel_]].mean() for sel_ in (gt == 0, gt >= 1))
    lw_ = lambda n: max(SASHIMI_ARC_PT[0], SASHIMI_ARC_PT[1] * n / n_max)   # width proportional to reads
    for ax_, sel, k, lab in [(ax_tt, gt == 0, 0, "T/T"), (ax_cr, gt >= 1, 1, "T/C + C/C")]:
        ids = gt.index[sel]
        y = cpm.loc[ids].mean().to_numpy()[x0 - c0:x1 - c0]   # mean per-base depth per million mapped reads
        ax_.fill_between(xs, 0, np.minimum(y, SASHIMI_YMAX), step="post", facecolor=GT_COLORS[k], lw=0, zorder=2)
        ax_.step(xs, np.minimum(y, SASHIMI_YMAX), where="post", color="black", lw=0.3, zorder=3)

        def arc(a, b, n, up):
            t = np.linspace(0, np.pi, 60)
            ax_x = a + (b - a) * (1 - np.cos(t)) / 2
            u = SASHIMI_YMAX / 10   # arc geometry in tenths of the axis
            ax_y = (SASHIMI_YMAX + 0.5 * u + 3.5 * u * np.sin(t)) if up else (-0.8 * u - 3.5 * u * np.sin(t))
            ax_.plot(ax_x, ax_y, color="black", lw=lw_(n), zorder=4, solid_capstyle="butt", clip_on=False)
            _txt(ax_, (a + b) / 2, ax_y.max() + 0.3 * u if up else ax_y.min() - 0.3 * u, f"{n:,.0f}", ha="center",
                 va="bottom" if up else "top", zorder=5)

        arc(*SKIP_JUNCTION, jn[SKIP_JUNCTION].loc[ids].mean(), up=True)
        for j in CRYPTIC_JUNCTIONS:
            arc(*j, jn[j].loc[ids].mean(), up=False)
        ax_.set_xlim(x1, x0)   # 5' -> 3'
        ax_.set_ylim(-0.55 * SASHIMI_YMAX, 1.55 * SASHIMI_YMAX)
        _style(ax_)
        ax_.set_xticks([])
        ax_.spines[["top", "right", "bottom"]].set_visible(False)
        ax_.spines["left"].set_position(("outward", AXIS_OFFSET))
        ax_.spines["left"].set_bounds(0, SASHIMI_YMAX)
        ax_.set_yticks([0, SASHIMI_YMAX], ["0", f"{SASHIMI_YMAX:g}"])
        ax_.set_ylabel("Coverage\n(RPM)")
        _txt(ax_, ex2[0] - 60, 0.9 * SASHIMI_YMAX, f"{lab} ($n$ = {len(ids)})", ha="left", va="top")
    # isoform models, one row each: canonical exon 2 - exon 3, and exon 2 - cryptic exon (with its stop codon) - exon 3
    ylo, yhi, y_top = -1.7, 2.6, 2.0
    ex_h = TRACK_EXON_PT / (ax_gene.get_position().height * ax_gene.figure.get_figheight() * 72) * (yhi - ylo)
    step = (x1 - x0) / 25
    for y_, exs in [(y_top, [(ex2, TRACK_GREY), (ex3, TRACK_GREY)]),
                    (0.0, [(ex2, TRACK_GREY), (CRYPTIC_EXON, NMD_EXON_GREY), (ex3, TRACK_GREY)])]:
        ax_gene.plot([x0, x1], [y_, y_], color=TRACK_GREY, lw=0.35, ls=(0, (2, 1.2)), zorder=1)
        bounds = sorted([x0, x1] + [v for (a, b), _ in exs for v in (max(a, x0), min(b, x1))])
        for i0, i1 in zip(bounds[0::2], bounds[1::2]):   # chevrons in the introns (and the flanks)
            n_ch = int((i1 - i0) // step)
            for xm in (np.linspace(i0, i1, n_ch + 2)[1:-1] if n_ch else []):
                ax_gene.plot([xm], [y_], marker="<" if strand == "+" else ">", ms=1.3, mew=0,
                             color=TRACK_GREY, zorder=2)   # axis runs high -> low genomic, so '>' is 5'->3' for -
        for (a, b), fc in exs:
            a, b = max(a, x0), min(b, x1)
            ax_gene.add_patch(patches.Rectangle((a, y_ - ex_h / 2), b - a, ex_h, facecolor=fc, lw=0, zorder=3))
    for (a, b), lab in [(ex2, f"exon {i_num}"), (CRYPTIC_EXON, "NMD exon"), (ex3, f"exon {i_num + 1}")]:
        a, b = max(a, x0), min(b, x1)
        _txt(ax_gene, (a + b) / 2, -ex_h / 2 - 0.15, lab, ha="center", va="top",
             color=NMD_EXON_GREY if lab == "NMD exon" else "black")
    if S["cx_stops"]:
        off = S["cx_off"] + 3 * (S["cx_stops"][0] - 1)
        sx = CRYPTIC_EXON[1] - off - 1.5 if strand == "-" else CRYPTIC_EXON[0] + off + 1.5
        sw = max(3, (x1 - x0) * 0.006)   # the stop codon (3 bp), widened to be visible
        ax_gene.add_patch(patches.Rectangle((sx - sw / 2, -ex_h / 2), sw, ex_h, facecolor="white", edgecolor="black",
                                            lw=0.5, zorder=4))
        _txt(ax_gene, sx, ex_h / 2 + 0.1, "stop", ha="center", va="bottom")
    ax_gene.add_artist(patches.ConnectionPatch(
        (d0, 1), (d0, -ex_h / 2), coordsA=ax_tt.get_xaxis_transform(), coordsB=ax_gene.transData,
        color=palette.REF_GREY, lw=palette.REF_LW, zorder=0.5))   # DRIVER: top of the T/T track to the bottom isoform
    ax_gene.scatter([d0], [1], transform=ax_tt.get_xaxis_transform(), marker="*", s=18,
                    facecolor="white", edgecolor="black", lw=0.5, zorder=5, clip_on=False)
    ax_gene.set_xlim(x1, x0); ax_gene.set_ylim(ylo, yhi)
    ax_gene.set_xticks([]); ax_gene.set_yticks([])
    ax_gene.spines[["top", "right", "left"]].set_visible(False)
    ax_gene.spines["bottom"].set_position(("outward", AXIS_OFFSET))
    ax_gene.spines["bottom"].set_linewidth(palette.LW)
    ax_gene.annotate(f"{S['chrom']}:{x0 + 1:,}-{x1:,} ({(x1 - x0) / 1e3:.1f} kb)", xy=(0, 0), xycoords="axes fraction",
                     xytext=(0, -(AXIS_OFFSET + 3)), textcoords="offset points", ha="left", va="top",
                     fontsize=FS, annotation_clip=False)
    ax_gene.annotate(f"$\\mathit{{{FOCUS}}}$ ({strand})", xy=(1, 0), xycoords="axes fraction",
                     xytext=(0, -(AXIS_OFFSET + 3)), textcoords="offset points", ha="right", va="top",
                     fontsize=FS, annotation_clip=False)


def draw_inclusion(ax_inc, ju, p_bh):
    """Cryptic (NMD) exon inclusion by DRIVER genotype; BH-adjusted P."""
    gt = ju[f"dosage {list(SPLICE_VARIANTS)[0]}"].round().astype(int)
    ok = (ju["cryptic_reads"] / 2 + ju["skip_reads"] >= MIN_JUNC_READS)
    vals = [100 * ju.loc[ok & (gt == k), "inclusion"].to_numpy() for k in (0, 1, 2)]
    rng = np.random.default_rng(SEED)
    for k, v in enumerate(vals):
        if len(v) >= 5:
            ax_inc.boxplot([v], positions=[k], widths=0.55, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=GT_COLORS[k], edgecolor="black", lw=palette.LW),
                           medianprops=dict(color="black", lw=0.6), whiskerprops=dict(lw=palette.LW),
                           capprops=dict(lw=palette.LW))
        ax_inc.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=1.5, facecolor="none",
                       edgecolor="black", lw=0.25, zorder=3)
    ax_inc.set_xticks([0, 1, 2], [f"{GT_LABEL[k]}\n$n$ = {len(v)}" for k, v in enumerate(vals)])
    ax_inc.set_xlim(-0.6, 2.6)
    ax_inc.set_ylabel("NMD exon inclusion (%)")
    ax_inc.set_ylim(0, 1.2 * max(v.max() for v in vals if len(v)))
    _txt(ax_inc, 0.04, 0.99, _p_fmt(p_bh["cryptic inclusion (logit)"]), transform=ax_inc.transAxes, ha="left", va="top")
    ax_inc.spines[["top", "right"]].set_visible(False)
    _style(ax_inc)


def plot_splicing(cpm, c0, ju, JM, S, p_bh, fig_dir):
    fig = pl.canvas(*PANEL_SIZES["d"])
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.1], wspace=0.35, left=0.17, right=0.97, bottom=0.2, top=0.95)
    gd = gs[0, 0].subgridspec(3, 1, height_ratios=[1, 1, 0.8], hspace=0.3)
    draw_sashimi(*[fig.add_subplot(gd[k]) for k in range(3)], cpm, c0, ju, JM, S)
    draw_inclusion(fig.add_subplot(gs[0, 1]), ju, p_bh)
    pl.save(fig, fig_dir, "splicing")


def plot_levels(ea, p_bh, fig_dir):
    """Per-allele log2 change in pre-mRNA, mature mRNA and protein (EISA rows of DRIVER), 95% CI."""
    fig = pl.canvas(*PANEL_SIZES["e"])
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.16, right=0.97, bottom=0.2, top=0.9)[0])
    e = ea[ea["variant_id"] == DRIVER].set_index("measure")
    rows = [(lab, e.at[m, "log2_per_allele"], e.at[m, "se"]) for lab, m in [
        ("pre-mRNA\n(intronic reads)", "intronic + boundary (pre-mRNA)"),
        ("mature mRNA\n(exonic reads)", "exonic (mature mRNA)"),
        ("protein\n(log$_2$ TMT ratio)", "protein (log2 TMT ratio)")]]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, b_, se_) in zip(y, rows):
        ax.errorbar([b_], [yi], xerr=[[1.96 * se_]], fmt="o", ms=3, mfc="black", mec="black",
                    ecolor="black", elinewidth=0.6, capsize=0)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=palette.REF_GREY, lw=palette.REF_LW)
    diff = "exonic - pre-mRNA (post-transcriptional)"
    xb = max(max(r[1] + 1.96 * r[2] for r in rows[:2]) + 0.06, 0.05)   # bracket right of the x = 0 line
    ax.plot([xb, xb + 0.04, xb + 0.04, xb], [y[0], y[0], y[1], y[1]], color="black", lw=palette.LW)
    _txt(ax, xb + 0.07, (y[0] + y[1]) / 2, f"Δ {e.at[diff, 'log2_per_allele']:.2f}\n{_p_fmt(p_bh[diff])}".replace("-", "−"),
         ha="left", va="center")
    ax.set_xlim(min(r[1] - 1.96 * r[2] for r in rows) - 0.1, xb + 0.9)
    ax.set_xlabel("log$_2$ change per C allele (95% CI)")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.spines[["top", "right"]].set_visible(False)
    _style(ax)
    pl.save(fig, fig_dir, "levels")


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models_dir", default="out/analysis/pwas/models",
                        help="train_imputation_models.py output, one folder per set (default: %(default)s)")
    parser.add_argument("--results_dir", default="out/analysis/pwas/results",
                        help="pwas_association.py output (within-cohort LD), one folder per set (default: %(default)s)")
    parser.add_argument("--genotype_dir", default="out/analysis/pwas/genotypes",
                        help="CPTAC dosage matrices from build_genotype_matrix.py (default: %(default)s)")
    parser.add_argument("--priority_dir", default="out/analysis/pwas/priority_snvs",
                        help="build_priority_sets.py output (default: %(default)s)")
    parser.add_argument("--gwas_loci", default="out/analysis/pwas/tables/gwas_loci.tsv",
                        help="GWAS loci from pwas.py (default: %(default)s)")
    parser.add_argument("--pastl_gwas", required=True, help="PASTL gwas.tsv from predict_variants.py")
    parser.add_argument("--enformer_gwas", required=True, help="Enformer gwas.tsv from predict_variants.py")
    parser.add_argument("--annotated_manifest", required=True, help="gwas_manifest_annotated.tsv (GWAS effect, P, VEP class)")
    parser.add_argument("--feature_table", default="out/analysis/attention/tables/feature_annotation.tsv",
                        help="Target-transcript features from extract_attention.py (default: %(default)s)")
    parser.add_argument("--sequences_bed", default="data/sequences_protein.bed", help="(default: %(default)s)")
    parser.add_argument("--gtex_eqtl", required=True, help="GTEx v10 Lung.v10.eQTLs.SuSiE_summary.parquet")
    parser.add_argument("--gtex_sqtl", required=True, help="GTEx v10 Lung.v10.sQTLs.SuSiE_summary.parquet")
    parser.add_argument("--protein", default="out/analysis/performance/prot_aligned.csv",
                        help="prot_aligned.csv from harmonize_rna_prot.py (default: %(default)s)")
    parser.add_argument("--rna", default="out/analysis/performance/rna_aligned_log2.csv",
                        help="rna_aligned_log2.csv from harmonize_rna_prot.py (default: %(default)s)")
    parser.add_argument("--gvcf_dir", required=True, help="CPTAC {case_id}.g.vcf.gz files, to map VCF samples to cases")
    parser.add_argument("--junction_dir", default="out/analysis/ctsh/junctions",
                        help="count_junctions.py and count_coverage.py output (default: %(default)s)")
    parser.add_argument("--fasta", required=True, help="GRCh38 FASTA with .fai index")
    parser.add_argument("--gtf", required=True, help="GENCODE v36 annotation GTF (.gtf.gz)")
    parser.add_argument("--ism_scores_dir", default="out/analysis/ism/scores",
                        help="ISM scores from run_ism.py, for the SD of predictions (default: %(default)s)")
    parser.add_argument("--window_ism", default="out/analysis/ctsh/window_ism/CTSH.h5",
                        help="Merged full-window ISM from run_window_ism.py (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/ctsh", help="(default: %(default)s)")
    args = parser.parse_args()

    palette.use_style()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    def _write(df, name, index=False):
        df.to_csv(tab_dir / name, sep="\t", index=index)

    # inputs
    bed = load_bed(args.sequences_bed)
    F = load_features(args.feature_table, bed, FOCUS)
    geno = load_genotypes(args.genotype_dir, dict.fromkeys([FOCUS] + LD_EXTRA_GENES + LOCUS_GENES))
    loci = pd.read_csv(args.gwas_loci, sep="\t")
    regions = {(bed.loc[g, "chrom"], int(bed.loc[g, "start"]), int(bed.loc[g, "end"])) for g in geno}
    regions |= {(r.chrom, r.lead_pos - 1, r.lead_pos) for r in loci.itertuples()}
    gwas_z, vep = load_gwas(args.annotated_manifest, regions)
    weights, cv, res = load_pwas_models(args.models_dir, args.results_dir, FOCUS)
    window = load_window_scores({"pastl": args.pastl_gwas, "enf": args.enformer_gwas}, FOCUS)
    ranks = load_ranks(args.priority_dir, {v for wv in weights.values() for v in wv.index})
    lead = locus_lead(FOCUS, F, loci, geno, gwas_z)

    # PWAS conditioning and the weights
    zt, vt = pwas_conditional(FOCUS, F, weights, cv, res, geno, gwas_z, vep, lead, window, ranks)
    share = region_contribution(vt)
    _write(zt, "pwas_conditional.tsv")
    _write(vt.drop(columns="abs_contribution"), "weights_annotated.tsv")
    _write(share, "region_contribution.tsv", index=True)
    print("\nPWAS z as run, conditioned on the locus lead / the window's top GWAS variant, and from in-gene weights only")
    print(zt[["set", "n_weights", "cv_r2", "z", "p", "q_file", "z_in_gene", "p_in_gene"]
             + [c for c in zt.columns if c.startswith(("z_cond", "p_cond", "max_r2"))]].round(4).to_string(index=False))
    print("\nShare of |PWAS z contribution| by target-transcript region")
    print(share.round(2).to_string())
    f = vt[vt["set"].str.startswith(MODEL_SET["pastl"])].sort_values(["set", "abs_contribution"], ascending=[True, False])
    print(f"\n{FOCUS}: weighted variants in the PASTL sets, by |contribution|")
    print(f[["set", "variant_id", "dist_to_tss", "region", "vep_class", "weight", "p_gwas", "contribution", "r2_lead",
             "score_pastl", "score_enf", "rank_pastl", "rank_enf"]].to_string(index=False))

    # GTEx credible sets, 15q25 LD
    qtl = gtex_qtls({"eQTL": args.gtex_eqtl, "sQTL": args.gtex_sqtl},
                    str(bed.loc[FOCUS, "ensembl_gene_id"]).split(".")[0], geno[FOCUS])
    if len(qtl):
        _write(qtl, "qtl_ctsh.tsv")
        print(qtl.groupby(["kind", "phenotype_id", "cs"])
                 .agg(n_variants=("variant_id", "size"), max_pip=("pip", "max"), driver_in_cs=("is_driver", "any"),
                      max_r2_driver=("r2_driver_cptac", "max")).reset_index().round(3).to_string(index=False))
    locus = locus_ld(geno, gwas_z, lead)
    _write(locus, "locus_15q25.tsv")

    # protein vs RNA
    sample_map = build_sample_map(args.gvcf_dir)
    prot = pd.read_csv(args.protein, index_col=0).loc[FOCUS]
    rna = pd.read_csv(args.rna, index_col=0).loc[FOCUS]
    pq, pq_patients, cases = protein_rna(prot, rna, case_genotypes(geno, [FOCUS] + LD_EXTRA_GENES, sample_map), gwas_z)
    _write(pq, "pqtl_ctsh.tsv")
    _write(pq_patients, "pqtl_ctsh_patients.tsv")

    # splicing, EISA
    jdir = Path(args.junction_dir)
    bam_case = pd.read_csv(jdir / "bam_cases.tsv", sep="\t").set_index("file_id")["case_id"]
    mapped = pd.read_csv(jdir / "bam_info.tsv", sep="\t").set_index("file_id")["mapped_reads"]
    jg = case_genotypes(geno, [FOCUS], sample_map)
    JM = junction_matrix(jdir, bam_case, jg)
    S = splice_structure(JM, F, args.fasta)
    cryptic_exon_transcripts(args.gtf, S["chrom"])
    sp, ju = splicing_by_genotype(JM, S, jg, mapped, bam_case)
    _write(sp, "splicing_genotype_ctsh.tsv")
    _write(ju, "splicing_ctsh_patients.tsv", index=True)
    ea, EI = eisa(jdir, mapped, bam_case, jg, prot, cases)
    _write(ea, "eisa_ctsh.tsv")
    _write(EI, "eisa_ctsh_patients.tsv", index=True)
    fam = driver_family(sp, ea)
    _write(fam, "driver_family_bh.tsv")
    p_bh = dict(zip(fam["measure"], fam["p_bh"]))

    # full-window ISM
    pred_sd = prediction_sd(args.ism_scores_dir)
    meta, d = load_window_ism(args.window_ism)
    _write(window_ism_positions(d, pred_sd, S), "ism_full_window_ctsh.tsv", index=True)

    # figures
    track_exons = gtf_exons(args.gtf, LOCUS_TRACK_GENES)
    plot_locus_15q25(locus, lead["id"], zt, track_exons, F["chrom"], fig_dir)
    plot_window_ism(meta, d, pred_sd, vt, track_exons, S, fig_dir)
    cpm, c0 = sense_coverage(jdir / "coverage_ctsh.npz", bam_case)
    plot_splicing(cpm, c0, ju, JM, S, p_bh, fig_dir)
    plot_levels(ea, p_bh, fig_dir)
    print(f"\nSaved tables to {tab_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
