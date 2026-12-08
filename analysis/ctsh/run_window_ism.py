r"""
Full-window ISM: score every substitution of a gene's 196,608 bp input window with
PASTL and base Enformer, as analysis/ism/run_ism.py. The whole window is mutated
because the PWAS models use variants anywhere in it.

The window is cut into --chunk_size position chunks spread over --n_splits tasks;
finished chunks are skipped, so a task that hits its time limit resumes when
resubmitted. --merge joins a gene's chunks into one file.

Usage (on SLURM, spread one gene over an array, e.g. #SBATCH --array=0-7 with
--n_splits 8 --split_idx $SLURM_ARRAY_TASK_ID):
  python analysis/ctsh/run_window_ism.py --config model/configs/config.yaml \
      --wandb_run_id <run_id> --checkpoint_name best.pt --attention_head \
      --gene CTSH --n_splits 8 --split_idx 0 \
      --output_dir out/analysis/ctsh/window_ism

  python analysis/ctsh/run_window_ism.py --gene CTSH --merge \
      --output_dir out/analysis/ctsh/window_ism
"""
import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WINDOW_SIZE = 196_608
HALF_WINDOW = WINDOW_SIZE // 2
CHUNK_SIZE = 4096
BASES = ["A", "C", "G", "T"]
DATASETS = ["position", "ref_base", "alt_base", "pastl_delta", "enformer_delta"]
GENE_ATTRS = ["symbol", "chrom", "strand", "tss", "seq_start", "seq_end"]


def window_chunks(chunk_size: int, n_splits: int, split_idx: int) -> list:
    """Chunk indices of the input window that belong to this split."""
    n_chunks = -(-WINDOW_SIZE // chunk_size)
    return [i for i in range(n_chunks) if i % n_splits == split_idx]


def gene_row(symbol: str, sequences_bed) -> pd.DataFrame:
    """chrom, strand and TSS of a gene (TSS = window start + 98,304, so the window is the training window)."""
    bed = pd.read_csv(sequences_bed, sep="\t").drop_duplicates("symbol").set_index("symbol")
    b = bed.loc[symbol]
    return pd.DataFrame([{"symbol": symbol, "chrom": str(b["chrom"]), "strand": str(b["strand"]),
                          "tss": int(b["start"]) + HALF_WINDOW}])


def run_gene_window(symbol, gene_rows, fasta_path, pastl_model, enformer_model, cpt, device, amp, batch_size,
                    output_dir, chunk_size, n_splits, split_idx, wandb_run, limit_positions=None):
    """Score this split's chunks of the gene's input window; one h5 per chunk."""
    from tqdm import tqdm
    from analysis.ism import run_ism

    chrom = str(gene_rows["chrom"].iloc[0])
    strand = str(gene_rows["strand"].iloc[0])
    tss = int(gene_rows["tss"].iloc[0])
    seq_start, seq_end = tss - HALF_WINDOW, tss + HALF_WINDOW

    gene_dir = Path(output_dir) / symbol
    gene_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".smoke.h5" if limit_positions is not None else ".h5"
    todo = [i for i in window_chunks(chunk_size, n_splits, split_idx)
            if not (gene_dir / f"chunk_{i:04d}{suffix}").exists()]
    if not todo:
        print(f"  [{symbol}] split {split_idx}/{n_splits}: all chunks already exist - skipping")
        return
    print(f"  [{symbol}] split {split_idx}/{n_splits}: {len(todo)} chunks of {chunk_size:,} positions to score")

    seq_ref = run_ism.fetch_window(fasta_path, chrom, seq_start, seq_end)[:WINDOW_SIZE]
    dna_plus = run_ism.one_hot(seq_ref)
    dna_pastl_ref = run_ism.rc_one_hot(dna_plus) if strand == "-" else dna_plus
    gene_mask = cpt._create_gene_body_mask(symbol, seq_start, strand)
    ref_pastl, ref_enformer = run_ism.score_reference(
        pastl_model, enformer_model, dna_plus, dna_pastl_ref, gene_mask, device, amp)
    print(f"  [{symbol}] ref: pastl={ref_pastl:.4f}  enformer={ref_enformer:.4f}")

    n_done, t0 = 0, time.time()
    pbar = tqdm(desc=f"{symbol} s{split_idx}", unit="mut")
    for i in todo:
        rel_positions = range(i * chunk_size, min((i + 1) * chunk_size, WINDOW_SIZE))
        if limit_positions is not None:
            rel_positions = rel_positions[:limit_positions]
        muts = []   # (gpos, rel_pos, ref_idx, alt_idx), in output order
        for rel_pos in rel_positions:
            ref_vec = dna_plus[rel_pos]
            ref_idx = int(ref_vec.argmax().item())
            if ref_vec.max().item() < 0.5:
                continue   # N base
            muts += [(seq_start + rel_pos, rel_pos, ref_idx, a) for a in range(4) if a != ref_idx]

        pas = np.empty(len(muts), dtype=np.float32)
        enf = np.empty(len(muts), dtype=np.float32)
        for b in range(0, len(muts), batch_size):
            batch = muts[b:b + batch_size]
            pas[b:b + len(batch)], enf[b:b + len(batch)] = run_ism._flush_batch(
                batch, dna_plus, dna_pastl_ref, gene_mask, strand,
                pastl_model, enformer_model, ref_pastl, ref_enformer, device, amp)
            n_done += len(batch)
            pbar.update(len(batch))

        out_path = gene_dir / f"chunk_{i:04d}{suffix}"
        tmp_path = gene_dir / f"chunk_{i:04d}{suffix}.partial"
        with h5py.File(tmp_path, "w") as f:
            for k, v in {"symbol": symbol, "chrom": chrom, "strand": strand, "tss": tss,
                         "seq_start": seq_start, "seq_end": seq_end, "ref_pastl": ref_pastl,
                         "ref_enformer": ref_enformer, "chunk_idx": i, "chunk_size": chunk_size}.items():
                f.attrs[k] = str(v)
            kw = dict(compression="gzip", shuffle=True) if muts else {}
            f.create_dataset("position", data=np.array([m[0] for m in muts], dtype=np.int32), **kw)
            f.create_dataset("ref_base", data=np.array([BASES[m[2]] for m in muts], dtype="S1"), **kw)
            f.create_dataset("alt_base", data=np.array([BASES[m[3]] for m in muts], dtype="S1"), **kw)
            f.create_dataset("pastl_delta", data=pas, **kw)
            f.create_dataset("enformer_delta", data=enf, **kw)
        os.replace(tmp_path, out_path)
        elapsed = time.time() - t0
        print(f"  [{symbol}] chunk {i:04d}: {len(muts):,} mutations -> {out_path}  "
              f"({n_done / elapsed if elapsed > 0 else 0.0:.1f} mut/s so far)", flush=True)
    pbar.close()
    elapsed = time.time() - t0
    throughput = n_done / elapsed if elapsed > 0 else 0.0
    print(f"  [{symbol}] split {split_idx}/{n_splits}: {n_done:,} mutations in {elapsed / 60:.1f} min "
          f"({throughput:.1f} mut/s)")
    wandb_run.log({"gene": symbol, "split_idx": split_idx, "n_chunks": len(todo), "n_mutations": n_done,
                   "throughput_mut_per_s": throughput, "elapsed_min": elapsed / 60,
                   "ref_pastl": ref_pastl, "ref_enformer": ref_enformer})


def merge_gene(symbol: str, output_dir, chunk_size: int):
    """Join one gene's chunks in window order into {output_dir}/{symbol}.h5; None if chunks are missing."""
    n_chunks = -(-WINDOW_SIZE // chunk_size)
    gene_dir = Path(output_dir) / symbol
    paths = [gene_dir / f"chunk_{i:04d}.h5" for i in range(n_chunks)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"  [{symbol}] {len(missing)} of {n_chunks} chunks missing - not merged")
        return None
    data, attrs, refs = {k: [] for k in DATASETS}, None, []
    for i, p in enumerate(paths):
        with h5py.File(p, "r") as f:
            if int(f.attrs["chunk_idx"]) != i or int(f.attrs["chunk_size"]) != chunk_size:
                raise ValueError(f"{p}: chunk_idx / chunk_size do not match --chunk_size {chunk_size}")
            if attrs is None:
                attrs = {k: f.attrs[k] for k in GENE_ATTRS + ["ref_pastl", "ref_enformer"]}
            elif any(f.attrs[k] != attrs[k] for k in GENE_ATTRS):
                raise ValueError(f"{p}: gene attributes differ from chunk_0000")
            refs.append((float(f.attrs["ref_pastl"]), float(f.attrs["ref_enformer"])))
            for k in DATASETS:
                data[k].append(f[k][:])
    data = {k: np.concatenate(v) for k, v in data.items()}
    pos, counts = np.unique(data["position"], return_counts=True)
    if not (np.all(np.diff(data["position"]) >= 0) and np.all(counts == 3)):
        raise ValueError(f"[{symbol}] positions are not sorted with three substitutions each")
    seq_start = int(attrs["seq_start"])
    if pos.min() < seq_start or pos.max() >= seq_start + WINDOW_SIZE:
        raise ValueError(f"[{symbol}] positions fall outside the input window")
    spread = np.ptp(np.array(refs), axis=0)
    if spread.max() > 1e-3:
        print(f"  [{symbol}] WARNING reference scores differ across chunks: pastl {spread[0]:.2e}, "
              f"enformer {spread[1]:.2e}")
    out_path, tmp_path = Path(output_dir) / f"{symbol}.h5", Path(output_dir) / f"{symbol}.h5.partial"
    with h5py.File(tmp_path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        f.attrs["chunk_size"], f.attrs["n_chunks"], f.attrs["n_positions"] = str(chunk_size), str(n_chunks), str(len(pos))
        for k in DATASETS:
            f.create_dataset(k, data=data[k], compression="gzip", shuffle=True)
    os.replace(tmp_path, out_path)
    print(f"  [{symbol}] {len(pos):,} positions, {len(data['position']):,} rows -> {out_path}")
    return len(data["position"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gene", default="CTSH", help="Gene symbol (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/ctsh/window_ism", help="(default: %(default)s)")
    parser.add_argument("--merge", action="store_true", help="Join the gene's chunks into {gene}.h5 and exit")
    parser.add_argument("--config", help="Model YAML config")
    parser.add_argument("--wandb_run_id", help="PASTL W&B run ID; locates the checkpoint directory")
    parser.add_argument("--checkpoint_name", default="best.pt", help="(default: %(default)s)")
    parser.add_argument("--checkpoints_dir", default="out/model/checkpoints", help="(default: %(default)s)")
    parser.add_argument("--attention_head", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n_splits", type=int, default=1, help="Array tasks the window is spread over (default: 1)")
    parser.add_argument("--split_idx", type=int, default=0, help="This task's share (= $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--chunk_size", type=int, default=CHUNK_SIZE, help="Positions per chunk file (default: %(default)s)")
    parser.add_argument("--batch_size", type=int, default=4, help="Mutations per forward pass (default: %(default)s)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                        help="bf16 autocast (default: off = full fp32)")
    parser.add_argument("--limit_positions", type=int, default=None,
                        help="Smoke test: cap positions per chunk; writes *.smoke.h5, never a chunk file")
    args = parser.parse_args()

    if args.merge:
        merge_gene(args.gene, args.output_dir, args.chunk_size)
        return
    if not (args.config and args.wandb_run_id):
        parser.error("scoring needs --config and --wandb_run_id")
    if not 0 <= args.split_idx < args.n_splits:
        parser.error(f"--split_idx must be in [0, {args.n_splits})")

    import torch
    import wandb
    import yaml
    from analysis.ism import run_ism   # puts model/ on sys.path
    from config import PASTLConfig
    from dataset import CPTACDataset

    cfg = PASTLConfig()
    with open(args.config) as f:
        for k, v in (yaml.safe_load(f) or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    cfg.use_gene_mask = True
    cfg.attention_head = args.attention_head

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False      # deterministic convolutions
    torch.backends.cudnn.deterministic = True
    checkpoint = Path(args.checkpoints_dir) / args.wandb_run_id / args.checkpoint_name
    pastl_model = run_ism.load_pastl(cfg, checkpoint, device)
    enformer_model = run_ism.load_enformer(device)
    cpt = CPTACDataset(sequences_bed=cfg.sequences_bed, fasta_path=None, cache_dir=None)

    wandb_run = wandb.init(project="pastl-ism", name=f"window_ism_{args.gene}_s{args.split_idx}", group="window_ism",
                           config={"wandb_run_id": args.wandb_run_id, "checkpoint": args.checkpoint_name,
                                   "symbol": args.gene, "batch_size": args.batch_size, "amp": args.amp,
                                   "chunk_size": args.chunk_size, "n_splits": args.n_splits,
                                   "split_idx": args.split_idx})
    run_gene_window(args.gene, gene_row(args.gene, cfg.sequences_bed), cfg.fasta, pastl_model, enformer_model, cpt,
                    device, args.amp and torch.cuda.is_available(), args.batch_size, args.output_dir,
                    args.chunk_size, args.n_splits, args.split_idx, wandb_run, args.limit_positions)
    wandb_run.finish()


if __name__ == "__main__":
    main()
