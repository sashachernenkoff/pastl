r"""
Base Enformer reference prediction of every gene window (log2(1 + lung CAGE) over
the 4 TSS bins), used to express variant effects in SDs of each model's reference
predictions. PASTL's references are already in its GWAS predictions. Needs a GPU.

Usage:
  python analysis/pwas/enformer_reference.py \
      --config model/configs/config.yaml \
      --fasta /path/to/GRCh38.d1.vd1.fa \
      --enformer_gwas out/predictions/enformer/variants/gwas.tsv \
      --output out/analysis/pwas/enformer_reference.tsv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

from config import load_config   # reads sequences_bed and max_workers
from dataset import CPTACDataset
from analysis.variant_common import load_windows
from analysis.predict_variants import _loader, _model_forward, load_enformer

OUT_COLUMNS = ["TARGET_GENE", "TARGET_SYMBOL", "CHROM", "TSS", "STRAND", "REF_CAGE", "REF_LOG2"]


def reference_predictions(cfg, fasta: str, batch_size: int) -> pd.DataFrame:
    """REF_CAGE and REF_LOG2 of every gene window in cfg.sequences_bed."""
    genes = load_windows(cfg.sequences_bed).rename(columns={
        "chrom": "CHROM", "tss": "TSS", "strand": "STRAND",
        "symbol": "TARGET_SYMBOL", "ensembl_gene_id": "TARGET_GENE"})
    print(f"[data] {len(genes):,} gene windows from {cfg.sequences_bed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = load_enformer(device)
    cpt = CPTACDataset(sequences_bed=cfg.sequences_bed, fasta_path=None, cache_dir=None)
    rows = []
    with torch.no_grad():
        for batch in tqdm(_loader(genes, cpt, "enformer", fasta, False, batch_size, cfg.max_workers), desc="reference"):
            cage = _model_forward(model, batch["dna"].to(device, non_blocking=True), None, "enformer", False).float().cpu()
            ref_cage, ref_log2 = cage.sum(dim=1).numpy(), torch.log2(1 + cage).sum(dim=1).numpy()
            for k, meta in enumerate(batch["metadata"]):
                rows.append({**meta, "REF_CAGE": ref_cage[k], "REF_LOG2": ref_log2[k]})
    return pd.DataFrame(rows)[OUT_COLUMNS]


def check_against_gwas(ref: pd.DataFrame, enformer_gwas: str):
    """Compare REF_CAGE with the WT_CAGE stored by the GWAS scoring."""
    wt = pd.read_csv(enformer_gwas, sep="\t", usecols=["TARGET_GENE", "WT_CAGE"]).drop_duplicates("TARGET_GENE")
    chk = wt.merge(ref, on="TARGET_GENE", how="left")
    rel = (chk["REF_CAGE"] - chk["WT_CAGE"]).abs() / chk["WT_CAGE"].abs().clip(lower=1e-6)
    print(f"[check] {len(chk):,} genes in the GWAS table, {int(chk['REF_CAGE'].isna().sum())} not scored here")
    print(f"[check] REF_CAGE vs WT_CAGE, relative difference: median {rel.median():.2e}, max {rel.max():.2e}")
    print(f"[check] SD of REF_LOG2 across the GWAS genes: {chk['REF_LOG2'].std(ddof=1):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Model config (sequences_bed, max_workers)")
    parser.add_argument("--fasta", required=True, help="hg38 reference genome")
    parser.add_argument("--enformer_gwas", default=None,
                        help="Enformer GWAS predictions, read only to check REF_CAGE against WT_CAGE")
    parser.add_argument("--batch_size", type=int, default=8, help="(default: %(default)s)")
    parser.add_argument("--output", default="out/analysis/pwas/enformer_reference.tsv", help="(default: %(default)s)")
    args = parser.parse_args()

    ref = reference_predictions(load_config(args.config), args.fasta, args.batch_size)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(args.output, sep="\t", index=False)
    print(f"[out] {len(ref):,} genes -> {args.output}")
    print(f"[out] SD of REF_LOG2 across all {len(ref):,} genes: {ref['REF_LOG2'].std(ddof=1):.4f}")
    if args.enformer_gwas:
        check_against_gwas(ref, args.enformer_gwas)


if __name__ == "__main__":
    main()
