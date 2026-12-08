r"""
Zero-shot QTL discrimination: fine-mapped causal (PIP > 0.9) vs non-causal (PIP < 0.01)
variants, scored by each model's absolute predicted effect. Reports AUROC and AUPRC
per dataset.

Usage:
  python analysis/qtl/qtl.py \
      --pastl_dir out/predictions/<run_id>_best/variants \
      --enformer_dir out/predictions/enformer/variants \
      --output_dir out/analysis/qtl
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import palette
from analysis.shared import plotting as pl

MODELS = ["pastl", "enformer"]
MODEL_SCORE = {"pastl": "DELTA_Z", "enformer": "LOG2FC"}
MODEL_LABEL = {"pastl": "PASTL", "enformer": "Enformer"}
MODEL_COLORS = {"pastl": palette.PASTL, "enformer": palette.ENFORMER}
DATASETS = {"eqtl_gtex": "GTEx v10 lung eQTL", "eqtl_sqtl": "GTEx v10 lung sQTL",
            "eqtl_pancan": "PancanQTL LUAD eQTL"}
PIP_CAUSAL, PIP_NULL = 0.9, 0.01
LW_CURVE = 0.6


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def available_datasets(pred_dirs: dict) -> list:
    """Datasets with prediction tables from every model."""
    return [d for d in DATASETS if all((Path(pred_dirs[m]) / f"{d}.tsv").exists() for m in MODELS)]


def benchmark_labels(pred_dir, dataset: str, score_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Causal (1) / non-causal (0) labels and absolute effect scores for one model and dataset."""
    df = pd.read_csv(Path(pred_dir) / f"{dataset}.tsv", sep="\t", usecols=["PIP", score_col]).dropna(subset=["PIP"])
    df = df[(df["PIP"] > PIP_CAUSAL) | (df["PIP"] < PIP_NULL)]
    return (df["PIP"] > PIP_CAUSAL).astype(int).to_numpy(), df[score_col].abs().to_numpy()


def discrimination(pred_dirs: dict, datasets: list) -> tuple[pd.DataFrame, dict]:
    """AUROC / AUPRC table and the ROC and PR curves, per dataset and model."""
    curves, rows = {}, []
    for ds in datasets:
        for m in MODELS:
            y, s = benchmark_labels(pred_dirs[m], ds, MODEL_SCORE[m])
            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            curves[ds, m] = (fpr, tpr, rec, prec)
            rows.append({"dataset": ds, "model": m, "n_causal": int(y.sum()), "n_noncausal": int((1 - y).sum()),
                         "causal_fraction": y.mean(), "auroc": roc_auc_score(y, s),
                         "auprc": average_precision_score(y, s)})
    return pd.DataFrame(rows), curves


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_qtl_curves(qtl: pd.DataFrame, curves: dict, fig_dir):
    """ROC (top) and precision-recall (bottom) curves per dataset."""
    datasets = list(dict.fromkeys(qtl["dataset"]))
    W, H, PW, PH, DX, X0 = 6.0, 4.05, 1.25, 1.25, 1.85, 0.55
    fig = pl.canvas(W, H)
    for i, ds in enumerate(datasets):
        q = qtl[qtl["dataset"] == ds].set_index("model")
        x = X0 + i * DX
        fig.text((x + PW / 2) / W, (2.15 + PH + 0.20) / H,
                 f"{DATASETS[ds]}\n{q['n_causal'].iloc[0]:,} causal / {q['n_noncausal'].iloc[0]:,} non-causal",
                 ha="center", va="bottom", fontsize=palette.FS_SMALL)

        ax = pl.axes(fig, x, 2.15, PW, PH)   # ROC
        ax.plot([0, 1], [0, 1], color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW, zorder=1)
        for k, m in enumerate(MODELS):
            fpr, tpr, _, _ = curves[ds, m]
            ax.plot(fpr, tpr, color=MODEL_COLORS[m], linewidth=LW_CURVE, zorder=2)
            ax.text(0.97, 0.04 + (len(MODELS) - 1 - k) * 0.095, f"AUROC {q.at[m, 'auroc']:.3f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=palette.FS_SMALL, color=MODEL_COLORS[m])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("False positive rate")
        if i == 0:
            ax.set_ylabel("True positive rate")

        ax = pl.axes(fig, x, 0.40, PW, PH)   # PR
        ax.axhline(q["causal_fraction"].iloc[0], color=palette.REF_GREY, linestyle="--", linewidth=palette.REF_LW,
                   zorder=1)
        ymax = 0
        for k, m in enumerate(MODELS):
            _, _, rec, prec = curves[ds, m]
            ax.plot(rec, prec, color=MODEL_COLORS[m], linewidth=LW_CURVE, zorder=2, drawstyle="steps-post")
            ymax = max(ymax, prec[rec >= 0.02].max())
            ax.text(0.97, 0.96 - k * 0.095, f"AUPRC {q.at[m, 'auprc']:.3f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=palette.FS_SMALL, color=MODEL_COLORS[m])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, min(1, ymax * 1.15))
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("Recall")
        if i == 0:
            ax.set_ylabel("Precision")

    handles = [Line2D([], [], color=MODEL_COLORS[m], linewidth=LW_CURVE * 1.5, label=MODEL_LABEL[m]) for m in MODELS]
    lax = pl.axes(fig, W / 2 - 1.5, H - 0.15, 3.0, 0.10)
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, fontsize=palette.FS_TICK,
               borderaxespad=0, handletextpad=0.4, handlelength=1.2, columnspacing=1.5)
    pl.save(fig, fig_dir, "qtl_curves")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pastl_dir", required=True,
                        help="PASTL variant predictions, {dataset}.tsv from predict_variants.py")
    parser.add_argument("--enformer_dir", default="out/predictions/enformer/variants",
                        help="Base Enformer variant predictions (default: %(default)s)")
    parser.add_argument("--output_dir", default="out/analysis/qtl", help="(default: %(default)s)")
    args = parser.parse_args()

    palette.use_style()
    tab_dir, fig_dir = Path(args.output_dir) / "tables", Path(args.output_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_dirs = {"pastl": args.pastl_dir, "enformer": args.enformer_dir}

    datasets = available_datasets(pred_dirs)
    qtl, curves = discrimination(pred_dirs, datasets)
    qtl.to_csv(tab_dir / "qtl_discrimination.tsv", sep="\t", index=False)
    print(qtl.round(4).to_string(index=False))
    plot_qtl_curves(qtl, curves, fig_dir)
    print(f"\nSaved the QTL curves to {fig_dir}")


if __name__ == "__main__":
    main()
