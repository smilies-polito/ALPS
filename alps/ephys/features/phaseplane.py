"""
F2 — phase-plane features (docs/features.md).

Derivatives use a spike-matched Savitzky-Golay filter (order 3, 0.25 ms window,
13 samples at 50 kHz) instead of the thesis 3 ms window.

Per spike (IPFX indices on the same 50 kHz array):
  dvdt_max     max dV/dt between threshold and peak (V/s)
  dvdt_min     min dV/dt between peak and fast trough (V/s)
  thr_v        IPFX threshold (mV, absolute)
  rapidity     onset rapidity: d(dV/dt)/dV at the first rising crossing of 20 V/s,
               computed as (d2V/dt2)/(dV/dt) there (1/ms)
  loop_area    area enclosed by the (V, dV/dt) trajectory from threshold to fast
               trough, closed by a straight line (mV * V/s)
Summaries over spikes in order: first, median, last, and slope per spike index.

Per window: Hjorth activity (mV^2), mobility (1/ms), complexity (dimensionless),
from the matched first and second derivatives.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from ..common import savgol_derivative

SG_WINDOW_MS = 0.25
RAPIDITY_DVDT = 20.0
PER_SPIKE = ("dvdt_max", "dvdt_min", "thr_v", "rapidity", "loop_area")


def derivatives(v: np.ndarray, fs: float):
    d1 = savgol_derivative(v, fs, SG_WINDOW_MS, deriv=1)              # mV/ms
    d2 = savgol_derivative(v, fs, SG_WINDOW_MS, deriv=2)              # mV/ms^2
    return d1, d2


def _idx(row, key) -> int:
    x = row.get(key, np.nan)
    return int(x) if pd.notna(x) else -1


def per_spike_table(v_abs: np.ndarray, d1: np.ndarray, d2: np.ndarray, spikes: pd.DataFrame,
                    fs: float) -> pd.DataFrame:
    rows = []
    n = len(v_abs)
    for _, s in spikes.iterrows():
        th, pk, tr = _idx(s, "threshold_index"), _idx(s, "peak_index"), _idx(s, "fast_trough_index")
        if th < 0 or pk <= th:
            rows.append({k: np.nan for k in PER_SPIKE})
            continue
        if tr <= pk:
            tr = min(n - 1, pk + int(2e-3 * fs))
        up = d1[th:pk + 1]
        down = d1[pk:tr + 1]
        rise = np.arange(th, pk + 1)
        above = np.flatnonzero(d1[rise] >= RAPIDITY_DVDT)
        rap = np.nan
        if len(above) and above[0] > 0:
            k = rise[above[0]]
            # linear interpolation of d2/d1 to the exact crossing
            f = (RAPIDITY_DVDT - d1[k - 1]) / (d1[k] - d1[k - 1])
            dd2 = d2[k - 1] + f * (d2[k] - d2[k - 1])
            rap = float(dd2 / RAPIDITY_DVDT)
        seg_v, seg_d = v_abs[th:tr + 1], d1[th:tr + 1]
        area = 0.5 * abs(np.dot(seg_v, np.roll(seg_d, -1)) - np.dot(seg_d, np.roll(seg_v, -1)))
        rows.append(dict(dvdt_max=float(up.max()), dvdt_min=float(down.min()),
                         thr_v=float(s.get("threshold_v", np.nan)), rapidity=rap,
                         loop_area=float(area)))
    return pd.DataFrame(rows, columns=list(PER_SPIKE))


def summarise_spikes(tab: pd.DataFrame, prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    n = len(tab)
    for c in PER_SPIKE:
        x = tab[c].values.astype(float) if n else np.array([])
        ok = np.isfinite(x)
        out[f"{prefix}{c}_first"] = x[0] if n and ok[0] else np.nan
        out[f"{prefix}{c}_median"] = float(np.median(x[ok])) if ok.any() else np.nan
        out[f"{prefix}{c}_last"] = x[ok][-1] if ok.any() else np.nan
        out[f"{prefix}{c}_slope"] = (float(np.polyfit(np.flatnonzero(ok), x[ok], 1)[0])
                                     if ok.sum() >= 3 else np.nan)
    return out


def hjorth(x: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> Dict[str, float]:
    if x is None or len(x) < 3:
        return dict(activity=np.nan, mobility=np.nan, complexity=np.nan)
    v0, v1, v2 = np.var(x), np.var(d1), np.var(d2)
    mob = np.sqrt(v1 / v0) if v0 > 0 else np.nan
    mob1 = np.sqrt(v2 / v1) if v1 > 0 else np.nan
    return dict(activity=float(v0), mobility=float(mob),
                complexity=float(mob1 / mob) if mob and np.isfinite(mob) and mob > 0 else np.nan)
