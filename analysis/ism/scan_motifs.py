r"""
Find RBP motifs, miRNA target sites and polyadenylation signals across the scored 3'UTR bases.

Rebuilds the scored 3'UTR sequence from the run_ism.py score files and annotates
FIMO matches (P <= 1e-4) to the ATtRACT human PWMs, TargetScan sites and
AATAAA/ATTAAA hexamers, each on the sense or antisense strand. Needs the MEME
suite (fimo) on the PATH (tested with MEME 5.5.7).

Usage:
  python analysis/ism/scan_motifs.py \
      --scores_dir out/analysis/ism/scores \
      --regions out/analysis/ism/ism_regions.tsv \
      --targetscan_bed out/analysis/ism/targetscan_hg38.bed \
      --attract_meme out/analysis/ism/ATtRACT_human.meme \
      --output_dir out/analysis/ism/motifs
"""
import argparse
import io
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SCAN_REGION    = "utr3"
WINDOW_HALF    = 10      # +- bp around each position -> 21-bp window
FIMO_THRESHOLD = 1e-4
POLYA_PATTERNS = {"PAS_AATAAA": "AATAAA", "PAS_ATTAAA": "ATTAAA"}

SITE_COLUMNS = ["symbol", "chrom", "start", "end", "strand", "motif_type", "motif_name",
                "motif_alt_id", "orientation", "score", "pvalue", "hit_start", "hit_end"]


def _rc(seq: str) -> str:
    """Reverse-complement a DNA string."""
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _decode(arr) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in arr])


def _window_hits(start: int, end: int) -> tuple[int, int]:
    """Positions (half-open) whose 21-bp window contains the site [start, end)."""
    return end - 1 - WINDOW_HALF, start + WINDOW_HALF + 1


def load_gene(h5_path, intervals):
    """Scored sequence around the region intervals of one gene.

    Returns (meta, positions, segments): the sorted scored positions inside the regions and
    the maximal runs of consecutive scored bases (+ strand) covering their 21-bp windows.
    """
    with h5py.File(h5_path, "r") as f:
        meta = {"symbol": str(f.attrs["symbol"]), "chrom": str(f.attrs["chrom"]), "strand": str(f.attrs["strand"])}
        pos = f["position"][:]
        near = np.zeros(len(pos), dtype=bool)
        for s, e in intervals:
            near |= (pos >= s - WINDOW_HALF) & (pos < e + WINDOW_HALF)
        # one reference base per position (a position is a row per alt and per region)
        pos, first = np.unique(pos[near], return_index=True)
        ref = _decode(f["ref_base"][:][near][first])
    if len(pos) == 0:
        return meta, np.array([], dtype=np.int64), []
    breaks = np.where(np.diff(pos) != 1)[0] + 1
    segments = [(int(p[0]), "".join(r)) for p, r in zip(np.split(pos, breaks), np.split(ref, breaks))]
    in_region = np.zeros(len(pos), dtype=bool)
    for s, e in intervals:
        in_region |= (pos >= s) & (pos < e)
    return meta, pos[in_region].astype(np.int64), segments


def load_genes(scores_dir, regions_path) -> dict:
    """{gene: (meta, positions, segments)} over the scored 3'UTRs."""
    regions = pd.read_csv(regions_path, sep="\t")
    regions = regions[regions["region_type"] == SCAN_REGION]
    genes = {}
    for symbol, greg in regions.groupby("symbol", sort=True):
        h5_path = Path(scores_dir) / f"{symbol}.h5"
        if not h5_path.exists():
            continue
        meta, positions, segments = load_gene(h5_path, list(greg[["start", "end"]].itertuples(index=False, name=None)))
        if len(positions):
            genes[symbol] = (meta, positions, segments)
    return genes


def scan(genes: dict, targetscan_bed, attract_meme, tmp_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scanned positions and the PAS, TargetScan and FIMO (ATtRACT) sites that hit them."""
    ts = pd.read_csv(targetscan_bed, sep="\t", header=None, names=["chrom", "start", "end", "name", "score", "strand"])
    ts_by_chrom = {c: d for c, d in ts.groupby("chrom")}
    pos_frames, site_rows, seg_meta = [], [], {}
    fasta_path = Path(tmp_dir) / "segments.fa"
    with open(fasta_path, "w") as fa:
        for symbol, (meta, positions, segments) in genes.items():
            pos_frames.append(pd.DataFrame({"symbol": symbol, "chrom": meta["chrom"], "position": positions,
                                            "strand": meta["strand"], "region_type": SCAN_REGION}))
            # polyA signals, on either strand
            for s, seq in segments:
                for orientation, strand in (("sense", meta["strand"]),
                                            ("antisense", "-" if meta["strand"] == "+" else "+")):
                    target = seq if strand == "+" else _rc(seq)
                    for name, pat in POLYA_PATTERNS.items():
                        for m in re.finditer(f"(?={pat})", target):
                            i = m.start() if strand == "+" else len(seq) - m.start() - len(pat)
                            start, end = s + i, s + i + len(pat)
                            site_rows.append((symbol, meta["chrom"], start, end, meta["strand"], "polyA_signal",
                                              name, "", orientation, np.nan, np.nan, *_window_hits(start, end)))
            # TargetScan sites holding at least one scanned position
            tsc = ts_by_chrom.get(meta["chrom"])
            if tsc is not None:
                tsc = tsc[(tsc["end"] > positions.min()) & (tsc["start"] <= positions.max())]
                for start, end, name, strand in tsc[["start", "end", "name", "strand"]].itertuples(index=False):
                    if ((positions >= start) & (positions < end)).any():
                        orientation = "sense" if strand == meta["strand"] else "antisense"
                        site_rows.append((symbol, meta["chrom"], int(start), int(end), meta["strand"],
                                          "miRNA_targetscan", name, "", orientation, np.nan, np.nan,
                                          int(start), int(end)))
            for s, seq in segments:
                seg_meta[f"{symbol}__{s}"] = (meta, s)
                fa.write(f">{symbol}__{s}\n{seq}\n")
    positions_df = pd.concat(pos_frames, ignore_index=True)
    print(f"Scanned positions: {len(positions_df):,} across {positions_df['symbol'].nunique()} genes "
          f"({SCAN_REGION}; {len(seg_meta):,} segments)")

    # FIMO over the scanned sequence; --text reports every match (no stored-score cap)
    print("Running FIMO ...")
    result = subprocess.run(["fimo", "--thresh", str(FIMO_THRESHOLD), "--text", "--verbosity", "1",
                             str(attract_meme), str(fasta_path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FIMO failed:\n{result.stderr.strip()[:400]}")
    fimo = pd.read_csv(io.StringIO(result.stdout), sep="\t", comment="#").rename(columns={"# motif_id": "motif_id"})
    for mid, alt, name, a, b, strand, score, pval in fimo[
            ["motif_id", "motif_alt_id", "sequence_name", "start", "stop", "strand", "score", "p-value"]
    ].itertuples(index=False):
        meta, s = seg_meta[str(name)]
        start, end = s + min(a, b) - 1, s + max(a, b)   # FIMO coordinates are 1-based inclusive
        orientation = "sense" if strand == meta["strand"] else "antisense"
        site_rows.append((meta["symbol"], meta["chrom"], start, end, meta["strand"], "RBP_fimo",
                          str(mid), str(alt), orientation, score, pval, *_window_hits(start, end)))

    sites_df = pd.DataFrame(site_rows, columns=SITE_COLUMNS)
    # keep the sites that hit at least one scanned position
    n_hit = np.array([np.searchsorted(genes[g][1], he) - np.searchsorted(genes[g][1], hs)
                      for g, hs, he in sites_df[["symbol", "hit_start", "hit_end"]].itertuples(index=False)])
    sites_df = (sites_df[n_hit > 0]
                .sort_values(["symbol", "start", "end", "motif_type", "motif_name", "orientation"])
                .reset_index(drop=True))
    return positions_df, sites_df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", default="out/analysis/ism/scores",
                        help="Per-gene .h5 files from run_ism.py (default: %(default)s)")
    parser.add_argument("--regions", default="out/analysis/ism/ism_regions.tsv",
                        help="ism_regions.tsv from build_ism_regions.py (default: %(default)s)")
    parser.add_argument("--targetscan_bed", default="out/analysis/ism/targetscan_hg38.bed",
                        help="TargetScan sites from convert_targetscan.py (default: %(default)s)")
    parser.add_argument("--attract_meme", default="out/analysis/ism/ATtRACT_human.meme",
                        help="ATtRACT PWMs from convert_attract.py (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/ism/motifs", help="(default: %(default)s)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    genes = load_genes(args.scores_dir, args.regions)
    positions_df, sites_df = scan(genes, args.targetscan_bed, args.attract_meme, tmp_dir)
    positions_df.to_csv(out_dir / "motif_scan_positions.tsv", sep="\t", index=False)
    sites_df.to_csv(out_dir / "motif_scan_sites.tsv", sep="\t", index=False)
    print(f"Saved {len(positions_df):,} positions and {len(sites_df):,} sites to {out_dir}")
    print(sites_df.groupby(["motif_type", "orientation"]).size().to_string())


if __name__ == "__main__":
    main()
