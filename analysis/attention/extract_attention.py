r"""
Extract PASTL attention weights and annotate each gene's output window.

Captures the attention head's per-bin weights (896 bins, oriented 5'->3') without
the gene-locus mask, and annotates each window with the target transcript's
5'UTR/CDS/3'UTR (GENCODE) and ENCODE cCREs (PLS, ELS, CTCF). Both outputs are
cached and reused. The model must have been trained with --attention_head.

Usage:
  python analysis/attention/extract_attention.py \
      --wandb_run_id <run_id> --checkpoint best.pt \
      --config model/configs/config.yaml \
      --gtf /path/to/gencode.v36.annotation.gtf.gz \
      --encode /path/to/ENCFF252OTD.bed.gz \
      --output_dir out/analysis/attention
"""

import argparse
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "model"))

from config import load_config
from dataset import CPTACDataset, build_collate_fn
from model import PASTLFinetune
from utils import ensure_dir

_CHECKPOINTS_DIR = "out/model/checkpoints"

SEQ_HALF = 196_608 // 2   # 98,304 bp, half the Enformer input window


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def _fmt_intervals(intervals):
    if not intervals:
        return pd.NA, pd.NA
    intervals = sorted(intervals)
    return ",".join(str(x[0]) for x in intervals), ",".join(str(x[1]) for x in intervals)


def _fmt_intervals_df(df_subset):
    if df_subset.empty:
        return pd.NA, pd.NA
    return ",".join(df_subset['start'].astype(str)), ",".join(df_subset['end'].astype(str))


def build_annotation(bed_df: pd.DataFrame, gtf_path: str, encode_path: str) -> pd.DataFrame:
    """UTR/CDS (GTF, the bed's txid transcript) and cCRE (ENCODE) intervals in each gene's sequence window."""
    target_tx_map = dict(zip(bed_df['Symbol'], bed_df['TxID']))

    # --- GTF: separate 5UTR / CDS / 3UTR ---
    print(f"Parsing GTF: {gtf_path} ...")
    transcript_features: dict = defaultdict(lambda: {'UTR': [], 'CDS': []})
    with gzip.open(gtf_path, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            fields = line.split('\t')
            feature = fields[2]
            if feature not in ('UTR', 'CDS'):
                continue
            attr = {item.strip().split(' ')[0]: item.strip().split(' ')[1].strip('"')
                    for item in fields[8].strip().split(';')
                    if len(item.strip().split(' ')) == 2}
            symbol = attr.get('gene_name')
            tx_id  = attr.get('transcript_id', '').split('.')[0]
            if symbol not in target_tx_map or tx_id != target_tx_map[symbol]:
                continue
            transcript_features[symbol][feature].append((int(fields[3]), int(fields[4])))

    feat_cols: dict[str, list] = {k: [] for k in
                                   ('5UTRStarts', '5UTREnds', 'CDSStarts', 'CDSEnds',
                                    '3UTRStarts', '3UTREnds')}
    for _, row in bed_df.iterrows():
        symbol = row['Symbol']
        strand = row['Strand']
        f_dict = transcript_features.get(symbol, {'UTR': [], 'CDS': []})
        cds_ivals = f_dict['CDS']
        utr_ivals = f_dict['UTR']
        all_5utr: set = set()
        all_3utr: set = set()
        if cds_ivals and utr_ivals:
            cds_min = min(x[0] for x in cds_ivals)
            cds_max = max(x[1] for x in cds_ivals)
            for u_s, u_e in utr_ivals:
                if strand == '+':
                    (all_5utr if u_e <= cds_min else all_3utr).add((u_s, u_e))
                else:
                    (all_5utr if u_s >= cds_max else all_3utr).add((u_s, u_e))
        s5, e5 = _fmt_intervals(all_5utr)
        sc, ec = _fmt_intervals(set(cds_ivals))
        s3, e3 = _fmt_intervals(all_3utr)
        feat_cols['5UTRStarts'].append(s5);  feat_cols['5UTREnds'].append(e5)
        feat_cols['CDSStarts'].append(sc);   feat_cols['CDSEnds'].append(ec)
        feat_cols['3UTRStarts'].append(s3);  feat_cols['3UTREnds'].append(e3)

    for col, data in feat_cols.items():
        bed_df[col] = data

    # --- ENCODE: PLS / ELS / CTCF ---
    print(f"Parsing ENCODE cCREs: {encode_path} ...")
    encode_df = pd.read_csv(encode_path, sep='\t', header=None,
                             usecols=[0, 1, 2, 9],
                             names=['chrom', 'start', 'end', 'cCRE_group'])
    pls_df  = encode_df[encode_df['cCRE_group'] == 'PLS']
    els_df  = encode_df[encode_df['cCRE_group'].isin(['pELS', 'dELS'])]
    ctcf_df = encode_df[encode_df['cCRE_group'].str.contains('CTCF', na=False)]

    enc_cols: dict[str, list] = {k: [] for k in
                                  ('PLS_Starts', 'PLS_Ends', 'ELS_Starts', 'ELS_Ends',
                                   'CTCF_Starts', 'CTCF_Ends')}
    for _, row in tqdm(bed_df.iterrows(), total=len(bed_df), desc="Mapping cCREs"):
        chrom  = row['Chrom']
        tss    = row['TSS']
        strand = row['Strand']
        seq_start = tss - (SEQ_HALF - 1) if strand == '-' else tss - SEQ_HALF
        seq_end   = seq_start + 196_608

        def _map(src: pd.DataFrame):
            sub = src[(src['chrom'] == chrom) &
                      (src['start'] >= seq_start) &
                      (src['end']   <= seq_end)]
            return _fmt_intervals_df(sub)

        sp, ep = _map(pls_df);   enc_cols['PLS_Starts'].append(sp);  enc_cols['PLS_Ends'].append(ep)
        se, ee = _map(els_df);   enc_cols['ELS_Starts'].append(se);  enc_cols['ELS_Ends'].append(ee)
        sc2, ec2 = _map(ctcf_df); enc_cols['CTCF_Starts'].append(sc2); enc_cols['CTCF_Ends'].append(ec2)

    for col, data in enc_cols.items():
        bed_df[col] = data

    return bed_df


# ---------------------------------------------------------------------------
# Spatial-weight extraction
# ---------------------------------------------------------------------------

def extract_spatial_weights(cfg, checkpoint_path: str, ds: CPTACDataset,
                             batch_size: int, splits: list[str]) -> dict[str, np.ndarray]:
    """{symbol: (NUM_BINS,) attention weights}, captured from model.softmax with a forward hook."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {checkpoint_path} on {device}")

    model = PASTLFinetune(cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if not cfg.attention_head:
        raise ValueError(
            "This analysis requires a model trained with --attention_head. "
            "The loaded checkpoint uses the simple linear head (no spatial weights)."
        )

    captured_weights: list[np.ndarray] = []
    captured_prots:   list[str]        = []

    base_model = model._orig_mod if hasattr(model, '_orig_mod') else model

    def _hook(module, input, output):
        # output: [B, 896, 1] -> extend list with [B, 896] arrays
        captured_weights.extend(output.detach().cpu().numpy().squeeze(-1))

    handle = base_model.softmax.register_forward_hook(_hook)

    idx = [i for i, s in enumerate(ds.instances) if ds.split_of[s] in splits]
    print(f"Extracting weights for {len(idx)} genes (splits: {splits}) ...")
    loader = DataLoader(
        Subset(ds, idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(4, cfg.max_workers),
        pin_memory=torch.cuda.is_available(),
        collate_fn=build_collate_fn(ds, use_gene_mask=cfg.use_gene_mask, mode="test"),
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting weights"):
            dna = batch['dna'].to(device)
            captured_prots.extend(batch['prots'])
            model(dna, gene_mask=None)  # no mask: capture unmasked spatial weights

    handle.remove()
    return dict(zip(captured_prots, captured_weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wandb_run_id",      required=True,
                        help="WandB run ID; locates the checkpoint directory")
    parser.add_argument("--checkpoint",        default="best.pt",
                        help="Checkpoint filename within the run directory (default: best.pt)")
    parser.add_argument("--config",            required=True,
                        help="Path to model YAML config")
    parser.add_argument("--gtf",               required=True,
                        help="GENCODE GTF file (gzipped) for CDS/UTR annotation")
    parser.add_argument("--encode",            required=True,
                        help="ENCODE cCRE BED file (gzipped) for PLS/ELS/CTCF annotation")
    parser.add_argument("--sequences_bed",     default=None,
                        help="Override the sequences_protein.bed path from the config")
    parser.add_argument("--output_dir",        default="out/analysis/attention",
                        help="Root output directory; tables/ created inside (default: %(default)s)")
    parser.add_argument("--batch_size",        type=int, default=8)
    parser.add_argument("--splits",            nargs='+',
                        default=["train", "valid", "test"],
                        help="Dataset splits to extract weights from (default: all)")
    parser.add_argument("--checkpoints_dir",   default=_CHECKPOINTS_DIR,
                        help="Base directory containing model checkpoints (default: %(default)s)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.sequences_bed:
        cfg.sequences_bed = args.sequences_bed

    checkpoint_path = str(Path(args.checkpoints_dir) / args.wandb_run_id / args.checkpoint)
    tables_dir = Path(args.output_dir) / "tables"
    ensure_dir(str(tables_dir))

    # ── Gene metadata from sequences_protein.bed ──────────────────────────
    print(f"Loading gene metadata from {cfg.sequences_bed} ...")
    bed_raw = pd.read_csv(cfg.sequences_bed, sep='\t')
    bed_df  = pd.DataFrame({
        'Symbol': bed_raw['symbol'],
        'Chrom':  bed_raw['chrom'],
        'Strand': bed_raw['strand'],
        'TxID':   bed_raw['txid'].astype(str).str.split('.').str[0],  # strip version suffix
        'TSS':    ((bed_raw['start'] + bed_raw['end']) // 2).astype(int),
    })

    # ── Annotation (cached) ────────────────────────────────────────────────
    ann_path = tables_dir / "feature_annotation.tsv"
    if ann_path.exists():
        print(f"Loading cached annotation from {ann_path}")
    else:
        ann_df = build_annotation(bed_df.copy(), args.gtf, args.encode)
        ann_df.to_csv(str(ann_path), sep='\t', index=False)
        print(f"Saved annotation -> {ann_path}")

    # ── Extract spatial weights from checkpoint (cached) ──────────────────
    weights_path = tables_dir / "spatial_weights.pkl"
    if weights_path.exists():
        print(f"Loading cached spatial weights from {weights_path}")
    else:
        ds = CPTACDataset(
            sequences_bed=cfg.sequences_bed,
            fasta_path=cfg.fasta,
            cache_dir=cfg.cache_dir,
        )
        weights_map = extract_spatial_weights(cfg, checkpoint_path, ds,
                                              args.batch_size, args.splits)
        pd.to_pickle(weights_map, weights_path)
        print(f"Saved spatial weights -> {weights_path}")


if __name__ == "__main__":
    main()
