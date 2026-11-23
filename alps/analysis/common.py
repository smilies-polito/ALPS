"""
Shared inputs and linear-algebra helpers for the within-type analyses (stage 08).

Reads the outputs of stages 04-07; cells are joined by specimen_id (= ephys_session_id).

Within-type component of a variable y: the residual of y ~ group + era, with
groups of at least MIN_TTYPE cells (rarer groups and "NA" are dropped). The
group is the t-type (default) or the type (Allen subclass): WT_GROUP=subclass, written to
output/analysis/subclass/.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from ..paths import ANALYSIS_DIR, CLUSTERS_DIR, DYN_DIR, METADATA_CSV, TAG

DYN = DYN_DIR / TAG
CLU = CLUSTERS_DIR
OUT_ROOT = ANALYSIS_DIR
GROUP = os.environ.get("WT_GROUP", "t_type")
OUT = OUT_ROOT if GROUP == "t_type" else OUT_ROOT / GROUP
SIGNALS = ("ls_rheo", "ls_rheo40", "ramp")
ALL_SIGNALS = SIGNALS + ("joint",)
NAMES = {"ls_rheo": "LS rheobase", "ls_rheo40": "LS rheo+40", "ramp": "Ramp", "joint": "Joint"}
FAMILIES = ("F1", "F2hj", "F2sp", "F3", "F3vec")
MIN_TTYPE = 10
SEED = 0

# Readable features carried to the gene step (skipped if absent after QC).
CURATED = {
    "ls_rheo": ["F3__latency_s", "F3__n_spikes", "F2sp__thr_v_first", "F2sp__dvdt_max_first",
                "F2sp__dvdt_min_first", "F2sp__rapidity_first", "F2hj__onset__mobility"],
    "ls_rheo40": ["F3__rate_hz", "F3__latency_s", "F3__first_isi_ms", "F3__isi_cv", "F3__adapt",
                  "F2sp__dvdt_max_slope", "F2sp__dvdt_min_slope", "F2sp__thr_v_slope",
                  "F1__early__v_PI_2ms", "F1__d_late_early__v_r_2ms", "F2hj__d_late_early__mobility"],
    "ramp": ["F3__i_at_first_spike_pA", "F3__isi_1_ms", "F3__adapt", "F3__isi_cv",
             "F2sp__dvdt_max_slope", "F2sp__thr_v_slope"],
}


def family(c: str) -> str:
    return c.split("__")[0]


def rank_gauss(x: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=x.index)
    ok = x.notna()
    n = ok.sum()
    if n:
        out[ok] = norm.ppf((rankdata(x[ok]) - 0.5) / n)
    return out


def load_meta() -> pd.DataFrame:
    """t-type, subclass and era per ephys specimen, from the dynamics assignments."""
    m = pd.concat([pd.read_csv(CLU / s / "assignments.csv")[["specimen_id", "era", "subclass", "t_type"]]
                   for s in SIGNALS]).drop_duplicates("specimen_id").set_index("specimen_id")
    m["t_type"] = m.t_type.fillna("NA").astype(str)
    m["subclass"] = m.subclass.fillna("NA").astype(str)
    m["group"] = m[GROUP]
    return m


def load_pcs(signal: str) -> pd.DataFrame:
    return pd.read_csv(CLU / signal / "pc_scores.csv").set_index("specimen_id")


def load_features(signal: str, max_missing: float = 0.30) -> pd.DataFrame:
    """Rank-Gauss features of one signal (same cleaning as dynamics_v2, without pruning)."""
    df = pd.read_csv(DYN / f"features_{signal}.csv").set_index("specimen_id")
    cols = [c for c in df.columns if family(c) in FAMILIES]
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.isna().mean() <= max_missing]
    mode = X.apply(lambda s: s.value_counts(normalize=True).iloc[0] if s.notna().any() else 1.0)
    X = X.loc[:, mode <= 0.95]
    return X.apply(rank_gauss)


def keep_ttypes(tt: pd.Series, min_n: int = MIN_TTYPE) -> pd.Series:
    vc = tt[tt != "NA"].value_counts()
    return tt.isin(vc[vc >= min_n].index)


def dummies(s: pd.Series) -> np.ndarray:
    return pd.get_dummies(s.astype(str), drop_first=True).values.astype(float)


def design(meta: pd.DataFrame, extra: np.ndarray | None = None) -> np.ndarray:
    """Intercept + group + era (+ extra numeric columns)."""
    parts = [np.ones((len(meta), 1)), dummies(meta.group), dummies(meta.era)]
    if extra is not None:
        parts.append(extra)
    return np.column_stack(parts)


def residualise(Y: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Residuals of each column of Y on D (columns of Y may be 2-D, no missing values)."""
    Q, _ = np.linalg.qr(D)
    R = Y - Q @ (Q.T @ Y)
    check_blas(R)
    return R


def check_blas(R: np.ndarray) -> None:
    """Residuals on a design with an intercept have zero column means; OpenBLAS 0.3.20 on
    Sapphire Rapids (Cooperlake kernels) breaks this. Run with OPENBLAS_CORETYPE=Haswell."""
    if np.abs(R.mean(0)).max() > 1e-6 * max(1.0, float(np.abs(R).max())):
        raise RuntimeError("BLAS self-check failed (residual means not zero): set OPENBLAS_CORETYPE=Haswell")


def eta2_adj(y: np.ndarray, g: np.ndarray) -> float:
    """Adjusted R^2 of a one-way grouping (ANOVA eta^2 with degrees-of-freedom correction)."""
    ok = ~np.isnan(y)
    y, g = y[ok], g[ok]
    n, levels = len(y), pd.unique(g)
    k = len(levels)
    sst = ((y - y.mean()) ** 2).sum()
    ssw = sum(((y[g == l] - y[g == l].mean()) ** 2).sum() for l in levels)
    if n - k <= 0 or sst == 0:
        return np.nan
    return 1 - (ssw / (n - k)) / (sst / (n - 1))


def permute_within(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Index permutation that shuffles cells only within their group."""
    idx = np.arange(len(groups))
    out = idx.copy()
    for g in pd.unique(groups):
        m = idx[groups == g]
        out[m] = rng.permutation(m)
    return out


def within_type_residuals(Y: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Residual of every column on group + era; NaNs are handled column by column."""
    R = pd.DataFrame(np.nan, index=Y.index, columns=Y.columns)
    full = Y.notna().all(1)
    if full.any():
        D = design(meta.loc[full])
        R.loc[full] = residualise(Y.loc[full].values, D)
    for c in Y.columns[Y.loc[~full].notna().any()]:
        ok = Y[c].notna()
        R.loc[ok, c] = residualise(Y.loc[ok, [c]].values, design(meta.loc[ok]))[:, 0]
    return R


def cells_for(index: pd.Index, meta: pd.DataFrame) -> pd.Index:
    """Cells of index with a group of >= MIN_TTYPE cells within index."""
    m = meta.loc[meta.index.intersection(index)]
    return m.index[keep_ttypes(m.group)]


def cv_canonical_corr(A: np.ndarray, B: np.ndarray, groups: np.ndarray, n_comp: int = 3,
                      n_folds: int = 5, ridge: float = 1e-3) -> np.ndarray:
    """Held-out canonical correlations of two blocks (folds stratified by group)."""
    rng = np.random.default_rng(SEED)
    fold = np.empty(len(A), int)
    for g in pd.unique(groups):
        m = np.flatnonzero(groups == g)
        fold[m] = rng.permutation(len(m)) % n_folds
    sa, sb = np.zeros((len(A), n_comp)), np.zeros((len(A), n_comp))
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        a0, b0 = A[tr].mean(0), B[tr].mean(0)
        Ca = np.cov(A[tr].T) + ridge * np.eye(A.shape[1])
        Cb = np.cov(B[tr].T) + ridge * np.eye(B.shape[1])
        Cab = (A[tr] - a0).T @ (B[tr] - b0) / (tr.sum() - 1)
        Wa = np.linalg.inv(np.linalg.cholesky(Ca)).T
        Wb = np.linalg.inv(np.linalg.cholesky(Cb)).T
        U, _, Vt = np.linalg.svd(Wa.T @ Cab @ Wb)
        sa[te] = (A[te] - a0) @ Wa @ U[:, :n_comp]
        sb[te] = (B[te] - b0) @ Wb @ Vt.T[:, :n_comp]
    return np.array([np.corrcoef(sa[:, i], sb[:, i])[0, 1] for i in range(n_comp)])


def top_corr(x: np.ndarray, F: pd.DataFrame, n: int = 8) -> List[Tuple[str, float]]:
    """Features most correlated with x (pairwise complete)."""
    r = F.apply(lambda c: pd.Series(x, index=F.index).corr(c))
    r = r.dropna()
    return [(k, float(v)) for k, v in r.reindex(r.abs().sort_values(ascending=False).index).head(n).items()]


def save_json(obj: Dict, path: Path) -> None:
    import json
    path.write_text(json.dumps(obj, indent=1, default=float))
