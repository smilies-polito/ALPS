"""
F1 — lagged Poincaré features (docs/features.md).

For a segment x (mV, baseline-subtracted, not z-scored) and a lag of m samples,
the Poincaré plot is the cloud of points (x[n], x[n+m]).

Kept per lag (independent of each other given the segment std):
  r      autocorrelation at lag m
  PI     Porta's index: % of off-line points below the identity line (x[n+m] < x[n])
  GI     Guzik's index: % of the summed distance to the identity line carried by
         points above it (x[n+m] > x[n])
  CCM    complex correlation measure (Karmakar et al. 2009), generalised so the
         three points of each triangle are m samples apart
Not kept (functions of std and r): SD1(m) = std*sqrt(1-r), SD2(m) = std*sqrt(1+r)
up to end effects; their exact values are computed in check mode for the pilot.

Per segment also: mean and std (mV). The same set is computed on the increment
signal d[n] = x[n+k] - x[n], k = 0.1 ms.
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

LAGS_MS = (0.1, 0.5, 2.0, 10.0)
INCREMENT_MS = 0.1


def poincare_lag(x: np.ndarray, m: int, with_sd: bool = False) -> Dict[str, float]:
    nan = dict(r=np.nan, PI=np.nan, GI=np.nan, CCM=np.nan)
    if with_sd:
        nan.update(SD1=np.nan, SD2=np.nan)
    if m < 1 or len(x) < 2 * m + 3:
        return nan
    x1, x2 = x[:-m], x[m:]
    d = x2 - x1
    sd1 = np.std(d) / np.sqrt(2.0)
    sd2 = np.std(x2 + x1) / np.sqrt(2.0)
    s1, s2 = np.std(x1), np.std(x2)
    r = float(np.mean((x1 - x1.mean()) * (x2 - x2.mean())) / (s1 * s2)) if s1 > 0 and s2 > 0 else np.nan

    off = d != 0
    n_off = int(off.sum())
    pi = 100.0 * np.count_nonzero(d < 0) / n_off if n_off else np.nan
    tot = np.abs(d).sum()
    gi = 100.0 * d[d > 0].sum() / tot if tot > 0 else np.nan

    # CCM: triangles of Poincaré points P_n, P_{n+m}, P_{n+2m}, P_n = (x[n], x[n+m]).
    n = len(x) - 3 * m
    if n > 0 and sd1 > 0 and sd2 > 0:
        x0, xa, xb, xc = x[:n], x[m:m + n], x[2 * m:2 * m + n], x[3 * m:3 * m + n]
        # points (x0, xa), (xa, xb), (xb, xc)
        area = 0.5 * np.abs((xa - x0) * (xc - xa) - (xb - x0) * (xb - xa))
        ccm = float(area.mean() / (np.pi * sd1 * sd2))
    else:
        ccm = np.nan
    out = dict(r=r, PI=pi, GI=gi, CCM=ccm)
    if with_sd:
        out.update(SD1=float(sd1), SD2=float(sd2))
    return out


def poincare_features(x: np.ndarray, fs: float, lags_ms: Iterable[float] = LAGS_MS,
                      with_sd: bool = False) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if x is None or len(x) < 3:
        return out
    out["mean"] = float(np.mean(x))
    out["std"] = float(np.std(x))
    for lag in lags_ms:
        m = max(1, int(round(lag * 1e-3 * fs)))
        for k, v in poincare_lag(x, m, with_sd).items():
            out[f"{k}_{lag:g}ms"] = v
    return out


def increment(x: np.ndarray, fs: float, k_ms: float = INCREMENT_MS) -> np.ndarray:
    k = max(1, int(round(k_ms * 1e-3 * fs)))
    return x[k:] - x[:-k] if len(x) > k else np.array([])


def f1_segment(x: np.ndarray, fs: float, with_sd: bool = False) -> Dict[str, float]:
    out = {f"v_{k}": v for k, v in poincare_features(x, fs, with_sd=with_sd).items()}
    d = increment(x, fs)
    out.update({f"dv_{k}": v for k, v in poincare_features(d, fs, with_sd=with_sd).items()
                if k != "mean"})  # mean increment ~ drift / window length, not kept
    return out
