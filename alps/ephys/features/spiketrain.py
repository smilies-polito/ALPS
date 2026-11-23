"""
F3 — spike-train time course (docs/features.md).

Binned vectors from ipfx.feature_vectors (Allen / Gouwens et al. 2019), all with
50 ms bins over a 1 s interval (20 bins): LS from step onset, ramp from the first
spike. Allen's defaults are 50 ms for the PSTH and 20 ms for the others; 50 ms is
used throughout to keep the column count comparable to the other families.

Scalars: latency, spike count per window, mean rate, ISI CV, adaptation index
(Allen definition: mean of (ISI[n+1] - ISI[n]) / (ISI[n+1] + ISI[n])), first ISI.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import binned_statistic

BIN_MS = 50
VECTOR_FEATURES = ("upstroke", "downstroke", "peak_v", "fast_trough_v", "threshold_v", "width")


def _spike_feature_vector(spikes: pd.DataFrame, f: str, start: float, end: float, nbin: int) -> np.ndarray:
    """Same as ipfx.feature_vectors.spike_feature_vector for one sweep (bin means of
    unclipped spikes, empty bins interpolated from neighbours), except that spikes
    with a NaN value are dropped first and an all-empty sweep returns NaN instead of
    raising (IPFX fails on np.interp with no populated bin)."""
    if f not in spikes.columns:
        return np.full(nbin, np.nan)
    keep = spikes[f].notna().values
    if "clipped" in spikes.columns:
        keep &= ~spikes["clipped"].astype(bool).values
    t, x = spikes["threshold_t"].values[keep], spikes[f].values[keep].astype(float)
    if len(t) == 0:
        return np.full(nbin, np.nan)
    edges = np.linspace(start, end, nbin + 1)
    out = binned_statistic(t, x, bins=edges)[0]
    nan = np.isnan(out)
    if nan.all():
        return out
    k = np.arange(nbin)
    out[nan] = np.interp(k[nan], k[~nan], out[~nan])
    return out


def binned_vectors(spikes: pd.DataFrame, start: float, end: float) -> Dict[str, float]:
    from ipfx import feature_vectors as fv
    logging.getLogger().setLevel(logging.ERROR)
    nbin = int(round((end - start) * 1000 / BIN_MS))
    out: Dict[str, float] = {}
    if spikes.empty:
        vecs = {"psth": np.zeros(nbin), "inst_freq": np.zeros(nbin)}
        vecs.update({f: np.full(nbin, np.nan) for f in VECTOR_FEATURES})
    else:
        sl = [spikes]
        vecs = {"psth": fv.psth_vector(sl, start, end, width=BIN_MS),
                "inst_freq": fv.inst_freq_vector(sl, start, end, width=BIN_MS)}
        for f in VECTOR_FEATURES:
            vecs[f] = _spike_feature_vector(spikes, f, start, end, nbin)
    for name, vec in vecs.items():
        for b, x in enumerate(np.asarray(vec, dtype=float)[:nbin]):
            out[f"{name}_b{b:02d}"] = x
    return out


def train_scalars(spikes: pd.DataFrame, start: float, end: float) -> Dict[str, float]:
    t = spikes["threshold_t"].values if not spikes.empty else np.array([])
    t = t[(t >= start) & (t < end)]
    isi = np.diff(t)
    out = dict(n_spikes=float(len(t)), rate_hz=len(t) / (end - start),
               latency_s=float(t[0] - start) if len(t) else np.nan,
               first_isi_ms=float(isi[0] * 1e3) if len(isi) else np.nan,
               isi_cv=float(np.std(isi) / np.mean(isi)) if len(isi) >= 2 else np.nan,
               adapt=(float(np.mean(np.diff(isi) / (isi[1:] + isi[:-1]))) if len(isi) >= 2 else np.nan))
    return out


def counts_in_windows(spikes: pd.DataFrame, windows_s: Dict[str, tuple]) -> Dict[str, float]:
    t = spikes["threshold_t"].values if not spikes.empty else np.array([])
    return {f"count_{w}": float(((t >= a) & (t < b)).sum()) for w, (a, b) in windows_s.items()}
