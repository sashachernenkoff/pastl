r"""
Per-base RNA-seq coverage across CTSH exon 3 - cryptic exon - exon 2 in CPTAC LUAD
normal-lung RNA-seq, by fragment strand, for the sashimi plot.

Uses the read filters of count_junctions.py; mates are counted separately (as
samtools depth). The libraries are reverse-stranded, so for CTSH (- strand) the
'+' fragments are sense.

Usage:
  python analysis/ctsh/count_coverage.py \
      --samples /path/to/CPTAC_rnaseq_normal/samples.tsv \
      --output_dir out/analysis/ctsh/junctions
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from count_junctions import fragment_strand, keep_read   # same directory, same read filters

# 0-based half-open: CTSH exon 3 (78,937,317-78,937,423), the cryptic exon
# (78,937,685-78,937,823) and exon 2 (78,939,139-78,939,171), transcript numbering,
# with ~400-500 bp either side
REGION = ("chr15", 78_936_800, 78_939_700)
SENSE = "+"   # fragment strand of CTSH sense reads (reverse-stranded library; CTSH is on -)


def coverage_bam(bam_path):
    import pysam
    chrom, start, end = REGION
    n = end - start
    diff = {"+": np.zeros(n + 1, dtype=np.int64), "-": np.zeros(n + 1, dtype=np.int64)}
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        mapped = sum(s.mapped for s in bam.get_index_statistics())
        contig = chrom if chrom in bam.references else chrom.removeprefix("chr")
        for read in bam.fetch(contig, start, end):
            if not keep_read(read):
                continue
            d = diff[fragment_strand(read)]
            for bs, be in read.get_blocks():
                a, b = max(bs, start) - start, min(be, end) - start
                if a < b:
                    d[a] += 1
                    d[b] -= 1
    cov = {s: np.cumsum(v[:-1]) for s, v in diff.items()}
    return cov, mapped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, help="TSV with columns uuid, bam_path")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(args.samples, sep="\t")
    chrom, start, end = REGION
    print(f"{len(samples)} BAMs in {args.samples}; region {chrom}:{start + 1:,}-{end:,} ({end - start:,} bp)")

    ids, mapped, sense, anti = [], [], [], []
    t0 = time.time()
    for i, r in enumerate(samples.itertuples(index=False)):
        if not Path(r.bam_path).exists():
            print(f"  [{r.uuid}] BAM not found: {r.bam_path}", file=sys.stderr)
            continue
        cov, m = coverage_bam(r.bam_path)
        ids.append(str(r.uuid)); mapped.append(m)
        sense.append(cov[SENSE]); anti.append(cov["+" if SENSE == "-" else "-"])
        if i % 20 == 0:
            print(f"  {i + 1}/{len(samples)}  {r.uuid}  max sense depth {cov[SENSE].max():,}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    sense, anti = np.vstack(sense), np.vstack(anti)
    path = out_dir / "coverage_ctsh.npz"
    np.savez_compressed(path, file_id=np.array(ids), mapped_reads=np.array(mapped), chrom=chrom,
                        start=start, sense=sense, antisense=anti)
    print(f"\n{len(ids)} BAMs x {sense.shape[1]:,} bases -> {path}")
    print(f"  sense share of depth: {sense.sum() / (sense.sum() + anti.sum()):.3f}")
    cpm = sense / np.array(mapped)[:, None] * 1e6
    for name, (a, b) in {"exon 3": (78_937_317, 78_937_423), "cryptic exon": (78_937_685, 78_937_823),
                         "exon 2": (78_939_139, 78_939_171)}.items():
        print(f"  {name:13s} median over BAMs of mean sense depth: {np.median(cpm[:, a - start:b - start].mean(1)):.3f} "
              f"per million mapped reads")


if __name__ == "__main__":
    main()
