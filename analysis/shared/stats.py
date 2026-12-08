"""
Statistics shared across the analysis sections: residuals, partial correlations,
bootstrap confidence intervals and Benjamini-Hochberg adjustment.
"""
import numpy as np
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests


def residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Residual of y after a least-squares line on x."""
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)


def partial_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson correlation of x and y controlling for z."""
    r_xy, r_xz, r_yz = np.corrcoef(x, y)[0, 1], np.corrcoef(x, z)[0, 1], np.corrcoef(y, z)[0, 1]
    return (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2))


def bootstrap_mean_ci(v: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean of v and its percentile 95% CI over n_boot resamples."""
    v = np.asarray(v, float)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_r2_ci(y: np.ndarray, pred: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Percentile 95% CI of R^2 over n_boot gene resamples."""
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    return np.percentile([r2_score(y[i], pred[i]) for i in idx], [2.5, 97.5])


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted P values."""
    return multipletests(np.asarray(p, float), method="fdr_bh")[1]
