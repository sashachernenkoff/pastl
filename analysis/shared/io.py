"""
Loaders shared across the analysis sections.

Prediction tables are the pickles written by analysis/predict.py and
analysis/performance/fit_elastic_net.py.
"""
from pathlib import Path

import pandas as pd


def load_predictions(path: str | Path) -> pd.DataFrame:
    """Prediction table indexed by gene: true_label, prediction (and split, if present)."""
    df = pd.read_pickle(path).rename(columns={"protein_id": "gene"})
    cols = [c for c in ("gene", "split", "true_label", "prediction") if c in df.columns]
    return df[cols].dropna(subset=["true_label", "prediction"]).set_index("gene")


def load_matrix(path: str | Path) -> pd.DataFrame:
    """Genes x patients matrix written by harmonize_rna_prot.py."""
    return pd.read_csv(path, index_col=0)
