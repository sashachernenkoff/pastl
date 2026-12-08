"""
Helpers for building variant -> gene-window manifests (gwas/ and qtl/build_variants.py).

A variant belongs to a gene when it lies within 98,304 bp of the TSS, the centre of
the gene's Enformer window in data/sequences_protein.bed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_SIZE = 196_608
HALF_WINDOW = WINDOW_SIZE // 2   # 98,304


# ---------------------------------------------------------------------------
# Gene-window universe
# ---------------------------------------------------------------------------

def load_windows(sequences_bed: str) -> pd.DataFrame:
    """Protein windows with the TSS at the window centre (chrom, tss, strand, symbol, ensembl_gene_id)."""
    bed = pd.read_csv(sequences_bed, sep="\t")
    win = pd.DataFrame({
        "chrom":           bed["chrom"].astype(str),
        "tss":             (bed["start"].astype(int) + HALF_WINDOW),
        "strand":          bed["strand"].astype(str),
        "symbol":          bed["symbol"].astype(str),
        "ensembl_gene_id": bed["ensembl_gene_id"].astype(str).str.split(".").str[0],
    })
    return win


# ---------------------------------------------------------------------------
# Liftover
# ---------------------------------------------------------------------------

def liftover(df: pd.DataFrame, chain_path: str,
             chrom_col: str = "CHROM", pos_col: str = "POS") -> pd.DataFrame:
    """Lift 1-based coordinates with a local chain file, dropping unmapped rows.

    Alleles are unchanged: run align_to_reference() afterwards.
    """
    from pyliftover import LiftOver

    lo = LiftOver(chain_path)
    df = df.copy()
    new_chrom, new_pos = [], []
    for chrom, pos in zip(df[chrom_col].astype(str), df[pos_col].astype(int)):
        res = lo.convert_coordinate(chrom, pos - 1)   # pyliftover is 0-based
        new_chrom.append(res[0][0] if res else None)
        new_pos.append(res[0][1] + 1 if res else np.nan)   # back to 1-based
    n_moved = int(sum(c is not None and c != o for c, o in zip(new_chrom, df[chrom_col].astype(str))))
    df[chrom_col] = new_chrom
    df[pos_col] = new_pos
    n_before = len(df)
    df = df.dropna(subset=[pos_col]).copy()
    df[pos_col] = df[pos_col].astype(int)
    print(f"  liftover: {n_before - len(df):,} of {n_before:,} dropped (unmapped); "
          f"{n_moved:,} moved to another chromosome")
    return df


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def align_to_reference(df: pd.DataFrame, fasta_path: str,
                       chrom_col: str = "CHROM", pos_col: str = "POS") -> pd.DataFrame:
    """Orient REF/ALT to the genome: swap where the genome carries ALT, complement
    opposite-strand SNVs, and drop rows that match neither allele."""
    from pyfaidx import Fasta

    fa = Fasta(fasta_path)
    df = df.copy()
    ref = df["REF"].astype(str).str.upper()
    alt = df["ALT"].astype(str).str.upper()
    genome = pd.Series([str(fa[c][p - 1:p - 1 + len(r)]).upper() if c in fa else ""
                        for c, p, r in zip(df[chrom_col].astype(str), df[pos_col].astype(int), ref)],
                       index=df.index)
    snv = (ref.str.len() == 1) & (alt.str.len() == 1)
    ref_c, alt_c = ref.str.translate(_COMPLEMENT), alt.str.translate(_COMPLEMENT)
    conds = [genome == ref, snv & (genome == alt), snv & (genome == ref_c), snv & (genome == alt_c)]
    labels = ["matched", "swapped", "strand-flipped", "strand-flipped + swapped"]
    cls = pd.Series(np.select(conds, labels, "unresolved"), index=df.index)
    df["REF"] = np.select(conds, [ref, alt, ref_c, alt_c], "")
    df["ALT"] = np.select(conds, [alt, ref, alt_c, ref_c], "")
    counts = cls.value_counts()
    print("  allele alignment: " + ", ".join(f"{counts.get(k, 0):,} {k}" for k in labels + ["unresolved"])
          + " (unresolved dropped)")
    return df[cls != "unresolved"].copy()


# ---------------------------------------------------------------------------
# Variant → window mapping
# ---------------------------------------------------------------------------

def _add_window_columns(mapped: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Attach TSS / STRAND / TARGET_GENE / TARGET_SYMBOL from a windows row join."""
    mapped = mapped.rename(columns={
        "tss": "TSS", "strand": "STRAND",
        "ensembl_gene_id": "TARGET_GENE", "symbol": "TARGET_SYMBOL",
    })
    return mapped


def map_to_target_gene(var_df: pd.DataFrame, windows: pd.DataFrame,
                       var_key: str, window_key: str) -> pd.DataFrame:
    """Map variants that name a target gene (eQTLs; var_key matched to window_key) to its window."""
    merged = var_df.merge(windows, left_on=var_key, right_on=window_key, how="inner",
                          suffixes=("", "_win"))
    win_chrom = merged["chrom"].astype(str)
    var_chrom = merged["CHROM"].astype(str)
    same_chrom = win_chrom.str.replace("chr", "", regex=False) == \
        var_chrom.str.replace("chr", "", regex=False)
    in_window = (merged["POS"].astype(int) - merged["tss"]).abs() <= HALF_WINDOW
    merged = merged[same_chrom & in_window].copy()
    return _add_window_columns(merged, windows)


def map_to_all_windows(var_df: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Map variants with no known target gene (GWAS) to every window that contains them,
    one row per (variant, gene)."""
    def norm(s):
        return s.astype(str).str.replace("chr", "", regex=False)

    var_df = var_df.reset_index(drop=True).copy()
    windows = windows.copy()
    var_df["_chr"] = norm(var_df["CHROM"])
    windows["_chr"] = norm(windows["chrom"])

    out_rows = []
    for chrom, genes in windows.groupby("_chr"):
        vars_c = var_df[var_df["_chr"] == chrom]
        if vars_c.empty:
            continue
        order = np.argsort(vars_c["POS"].astype(int).values)
        pos_sorted = vars_c["POS"].astype(int).values[order]
        vars_idx = vars_c.index.values[order]
        for _, g in genes.iterrows():
            lo = int(g["tss"]) - HALF_WINDOW
            hi = int(g["tss"]) + HALF_WINDOW
            a = np.searchsorted(pos_sorted, lo, side="left")
            b = np.searchsorted(pos_sorted, hi, side="right")
            if b <= a:
                continue
            hit = var_df.loc[vars_idx[a:b]].copy()
            hit["tss"] = int(g["tss"])
            hit["strand"] = g["strand"]
            hit["ensembl_gene_id"] = g["ensembl_gene_id"]
            hit["symbol"] = g["symbol"]
            out_rows.append(hit)

    if not out_rows:
        return pd.DataFrame(columns=list(var_df.columns) +
                            ["TSS", "STRAND", "TARGET_GENE", "TARGET_SYMBOL"])
    mapped = pd.concat(out_rows, ignore_index=True).drop(columns=["_chr"])
    return _add_window_columns(mapped, windows)


def finalize_manifest(mapped: pd.DataFrame, extra_cols: list[str],
                      source: str) -> pd.DataFrame:
    """Select the canonical manifest columns, tag SOURCE, sort and dedup."""
    base = ["CHROM", "POS", "REF", "ALT", "TARGET_GENE", "TARGET_SYMBOL", "TSS", "STRAND"]
    cols = base + [c for c in extra_cols if c in mapped.columns]
    out = mapped[cols].copy()
    out["SOURCE"] = source
    out = out.drop_duplicates().sort_values(["CHROM", "POS"]).reset_index(drop=True)
    return out
