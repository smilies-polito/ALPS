"""Median-absolute-deviation outlier rule (scverse single-cell best practice)."""
from __future__ import annotations

import numpy as np
from scipy.stats import median_abs_deviation


def detect_outliers_mad(adata, metric: str, n_mads: float, verbose: bool = True) -> np.ndarray:
    """True for cells whose adata.obs[metric] lies outside median +/- n_mads * MAD (unscaled MAD)."""
    x = adata.obs[metric]
    med = np.median(x)
    mad = median_abs_deviation(x)
    lo, hi = med - n_mads * mad, med + n_mads * mad
    out = (x < lo) | (x > hi)
    if verbose:
        print(f"  {metric}: median {med:.2f}, MAD {mad:.2f}, bounds [{lo:.2f}, {hi:.2f}], "
              f"outliers {int(out.sum())} ({100 * out.mean():.2f} %)")
    return out
