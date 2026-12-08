r"""
Spliced-read (junction) counts and exon-intron split (EISA) read classes in CPTAC
LUAD normal-lung RNA-seq, for the regions in REGIONS.

Read filters follow the regtools settings of the GTEx leafcutter pipeline (anchor
>= MIN_ANCHOR bp, intron length MIN_INTRON-MAX_INTRON, unique mappers; secondary,
supplementary, QC-failed and duplicate reads skipped). Junctions are 0-based
half-open introns. For the EISA (Gaidatzis et al. 2015), reads in the transcript
are classed as exon (mature mRNA), intron or boundary (pre-mRNA), masked or other.

Usage:
  # case and sample of each file from the GDC API (needs internet)
  python analysis/ctsh/count_junctions.py --gdc_metadata \
      --samples /path/to/CPTAC_rnaseq_normal/samples.tsv \
      --output_dir out/analysis/ctsh/junctions
  python analysis/ctsh/count_junctions.py \
      --samples /path/to/CPTAC_rnaseq_normal/samples.tsv \
      --output_dir out/analysis/ctsh/junctions
"""
import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

# region name -> (chrom, start, end), 0-based half-open; the transcribed region of
# the gene's target transcript (sequences_protein.bed, first exon start to last exon
# end) with 5 kb either side
REGIONS = {
    "CTSH": ("chr15", 78_916_771, 78_950_005),     # ENST00000525807: 78,921,771-78,945,005
}
# exon-intron split: transcript span (sequences_protein.bed target transcript), the
# canonical introns (the 11 most-used CTSH junctions in junction_counts.tsv, used in
# all 215 BAMs), and minor exonic segments inside those introns, all 0-based half-open
EXON_INTRON = {
    "CTSH": {
        "span": (78_921_771, 78_945_005),
        "introns": [(78_922_205, 78_922_992), (78_923_118, 78_925_333), (78_925_440, 78_927_712),
                    (78_927_781, 78_929_411), (78_929_493, 78_931_450), (78_931_506, 78_932_371),
                    (78_932_458, 78_934_977), (78_935_082, 78_935_679), (78_935_750, 78_937_317),
                    (78_937_423, 78_939_139), (78_939_171, 78_944_890)],
        "mask": [(78_937_685, 78_937_823),    # 138 bp cryptic exon in intron 2 (junctions 78937423-78937685, 78937823-78939139)
                 (78_944_777, 78_944_890),    # exon 1 extension of the alternative donor (junction 78939171-78944777)
                 (78_931_868, 78_932_041)],   # alternative exonic segments of junctions 78931506-78931868 / 78932038|41-78932371
    },
}
MIN_ANCHOR = 8
MIN_INTRON = 50
MAX_INTRON = 500_000
MIN_MAPQ = 255   # STAR unique mappers; used only when a read has no NH tag
SKIP_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800

GDC_FILES = "https://api.gdc.cancer.gov/files"
CIG_M, CIG_I, CIG_D, CIG_N, CIG_S, CIG_H, CIG_P, CIG_EQ, CIG_X = range(9)


def gdc_metadata(file_ids, output_dir):
    rows = []
    for i in range(0, len(file_ids), 200):
        batch = file_ids[i:i + 200]
        body = json.dumps({
            "filters": {"op": "in", "content": {"field": "file_id", "value": batch}},
            "fields": "file_id,cases.submitter_id,cases.samples.sample_type,cases.samples.submitter_id",
            "format": "JSON", "size": len(batch),
        }).encode()
        req = urllib.request.Request(GDC_FILES, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            hits = json.load(r)["data"]["hits"]
        for h in hits:
            for c in h.get("cases", []):
                samples = c.get("samples", [])
                rows.append({"file_id": h["file_id"], "case_id": c.get("submitter_id"),
                             "sample_type": ";".join(s.get("sample_type", "") for s in samples),
                             "sample_submitter_id": ";".join(s.get("submitter_id", "") for s in samples)})
        time.sleep(0.5)
    out = pd.DataFrame(rows)
    missing = sorted(set(file_ids) - set(out["file_id"])) if len(out) else file_ids
    path = Path(output_dir) / "bam_cases.tsv"
    out.to_csv(path, sep="\t", index=False)
    print(f"{len(out)} of {len(file_ids)} file ids mapped -> {path}")
    if missing:
        print(f"  not found in GDC: {len(missing)} (first: {missing[:3]})")
    print(out["sample_type"].value_counts().to_string())
    print(f"  cases: {out['case_id'].nunique()}; files per case > 1: "
          f"{int((out.groupby('case_id').size() > 1).sum())}")


def read_junctions(read):
    # returns a list of (intron_start, intron_end), 0-based half-open, or [] if filtered
    # anchor = aligned bases between a junction and the neighbouring junction or read end
    ops = read.cigartuples
    if not ops or not any(op == CIG_N for op, _ in ops):
        return []
    juncs, segs, pos = [], [0], read.reference_start
    for op, n in ops:
        if op == CIG_N:
            juncs.append((pos, pos + n, n))
            segs.append(0)
        elif op in (CIG_M, CIG_EQ, CIG_X):
            segs[-1] += n
        if op in (CIG_M, CIG_D, CIG_N, CIG_EQ, CIG_X):
            pos += n
    return [(s, e) for k, (s, e, n) in enumerate(juncs)
            if segs[k] >= MIN_ANCHOR and segs[k + 1] >= MIN_ANCHOR and MIN_INTRON <= n <= MAX_INTRON]


def exon_intron_layout(spec):
    s0, s1 = spec["span"]
    introns = sorted(spec["introns"])
    exons, prev = [], s0
    for a, b in introns:
        exons.append((prev, a))
        prev = b
    exons.append((prev, s1))
    return {"span": (s0, s1), "exons": exons, "introns": introns, "mask": spec["mask"]}


def _overlaps(blocks, ivals):
    return any(bs < e and be > s for bs, be in blocks for s, e in ivals)


def _inside(blocks, ivals):
    return all(any(s <= bs and be <= e for s, e in ivals) for bs, be in blocks)


def read_class(read, lay):
    blocks = read.get_blocks()
    if not blocks or blocks[0][0] < lay["span"][0] or blocks[-1][1] > lay["span"][1]:
        return None
    if _overlaps(blocks, lay["mask"]):
        return "masked"
    spliced = any(op == CIG_N for op, _ in read.cigartuples)
    if _inside(blocks, lay["exons"]):
        return "exon"
    if not spliced and _inside(blocks, lay["introns"]):
        return "intron"
    if not spliced and _overlaps(blocks, lay["exons"]) and _overlaps(blocks, lay["introns"]):
        return "boundary"
    return "other"


def fragment_strand(read):
    rev = read.is_reverse != (read.is_paired and read.is_read2)
    return "-" if rev else "+"


def keep_read(read):
    if read.flag & SKIP_FLAGS:
        return False
    if read.has_tag("NH"):
        return read.get_tag("NH") == 1
    return read.mapping_quality >= MIN_MAPQ


def count_bam(file_id, bam_path):
    import pysam
    rows, ei_rows = [], []
    info = {"file_id": file_id, "bam_path": bam_path}
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        rg = bam.header.to_dict().get("RG", [])
        info["rg_sample"] = ";".join(sorted({r.get("SM", "") for r in rg}))
        info["mapped_reads"] = sum(s.mapped for s in bam.get_index_statistics())
        for name, (chrom, start, end) in REGIONS.items():
            contig = chrom if chrom in bam.references else chrom.removeprefix("chr")
            lay = exon_intron_layout(EXON_INTRON[name]) if name in EXON_INTRON else None
            counts, ei, n_reads = Counter(), Counter(), 0
            for read in bam.fetch(contig, start, end):
                if not keep_read(read):
                    continue
                n_reads += 1
                for j in read_junctions(read):
                    counts[j] += 1
                if lay is not None:
                    c = read_class(read, lay)
                    if c is not None:
                        ei[(c, fragment_strand(read))] += 1
            info[f"reads_{name}"] = n_reads
            rows += [{"file_id": file_id, "region": name, "chrom": chrom,
                      "intron_start": s, "intron_end": e, "n_reads": c}
                     for (s, e), c in sorted(counts.items())]
            ei_rows += [{"file_id": file_id, "region": name, "read_class": c, "orientation": o, "n_reads": n}
                        for (c, o), n in sorted(ei.items())]
    return rows, info, ei_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, help="TSV with columns uuid, bam_path")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gdc_metadata", action="store_true",
                        help="Look up case ids for the file ids with the GDC API and exit")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(args.samples, sep="\t")
    print(f"{len(samples)} BAMs in {args.samples}")

    if args.gdc_metadata:
        gdc_metadata(samples["uuid"].astype(str).tolist(), out_dir)
        return

    print("Regions:", {k: f"{c}:{s:,}-{e:,}" for k, (c, s, e) in REGIONS.items()})
    all_rows, infos, all_ei = [], [], []
    t0 = time.time()
    for i, r in enumerate(samples.itertuples(index=False)):
        if not Path(r.bam_path).exists():
            print(f"  [{r.uuid}] BAM not found: {r.bam_path}", file=sys.stderr)
            continue
        rows, info, ei_rows = count_bam(str(r.uuid), r.bam_path)
        all_rows += rows
        infos.append(info)
        all_ei += ei_rows
        if i % 20 == 0:
            print(f"  {i + 1}/{len(samples)}  {r.uuid}  SM={info['rg_sample']}  "
                  + "  ".join(f"{k}={info[f'reads_{k}']:,}" for k in REGIONS)
                  + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    jc = pd.DataFrame(all_rows)
    jc.to_csv(out_dir / "junction_counts.tsv", sep="\t", index=False)
    pd.DataFrame(infos).to_csv(out_dir / "bam_info.tsv", sep="\t", index=False)
    ei = pd.DataFrame(all_ei)
    ei.to_csv(out_dir / "exon_intron_counts.tsv", sep="\t", index=False)
    print(f"\n{len(infos)} BAMs, {len(jc):,} junction x BAM rows -> {out_dir / 'junction_counts.tsv'}")
    if len(ei):
        print(f"Exon-intron split -> {out_dir / 'exon_intron_counts.tsv'}; reads summed over BAMs:")
        print(ei.pivot_table(index=["region", "read_class"], columns="orientation", values="n_reads",
                             aggfunc="sum", fill_value=0).to_string())
    for name in REGIONS:
        top = (jc[jc["region"] == name].groupby(["intron_start", "intron_end"])["n_reads"]
                 .agg(["sum", "count"]).sort_values("sum", ascending=False).head(15))
        print(f"\n{name}: most-used junctions (0-based half-open; reads summed over BAMs; BAMs with >=1 read)")
        print(top.to_string())


if __name__ == "__main__":
    main()
