#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 06: first-spike (NSS) features of the ramp, used only to compare the excitability
regimes with the Neuronal Spike Shapes (NSS) partitions (Martini et al. 2024).

Per neuron, every QC-passing ramp sweep (stage 02) goes through IPFX spike detection;
NSS per-spike features are computed, and one EP row per neuron is exported from the
reference sweep (the one with the lowest current at the first spike).

Trimmed from the NSS_plus first-spike pipeline (Patch-seq ramp path, IPFX backend only).

    python -m alps.nss.first_spike --shard 0 --n-shards 32     # one shard
    python -m alps.nss.first_spike --merge                      # PatchSeq_EP_features_mouse.csv
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from ipfx.feature_extractor import SpikeFeatureExtractor
except Exception:
    SpikeFeatureExtractor = None


def safe_mkdir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _read_csv_safe(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df if df is not None else pd.DataFrame()


def load_npz(npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    d = np.load(npz_path, allow_pickle=True)
    t = np.asarray(d["t_s"], dtype=float)
    v = np.asarray(d["v_mV"], dtype=float)
    i = np.asarray(d["i_pA"], dtype=float) if "i_pA" in d.files else np.full_like(v, np.nan)

    meta: Dict[str, Any] = {}
    if "meta_json" in d.files:
        mj = d["meta_json"]
        if isinstance(mj, np.ndarray):
            mj = mj.item()
        if isinstance(mj, (bytes, bytearray)):
            mj = mj.decode("utf-8", errors="ignore")
        try:
            meta = json.loads(mj) if mj else {}
        except Exception:
            meta = {}
    return t, v, i, meta


def infer_fs(t: np.ndarray, meta: Dict[str, Any]) -> float:
    if "fs_hz" in meta and meta["fs_hz"]:
        try:
            return float(meta["fs_hz"])
        except Exception:
            pass
    if t.size > 2:
        dt = np.median(np.diff(t))
        if np.isfinite(dt) and dt > 0:
            return float(1.0 / dt)
    return float("nan")


def safe_mean(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan")
    return float(np.nanmean(x))


def _adaptation_index_from_threshold_times_s(threshold_t_s: np.ndarray) -> float:
    if threshold_t_s is None:
        return float("nan")
    threshold_t_s = np.asarray(threshold_t_s, dtype=float)
    threshold_t_s = threshold_t_s[np.isfinite(threshold_t_s)]
    if threshold_t_s.size < 3:
        return float("nan")
    isis = np.diff(threshold_t_s)
    if isis.size < 2:
        return float("nan")
    isi_first = float(isis[0])
    isi_last = float(isis[-1])
    if isi_last <= 1e-12:
        return float("nan")
    return float((isi_last - isi_first) / isi_last)


def _np_idx(t_s: np.ndarray, t_val: float, side: str = "left") -> int:
    return int(np.searchsorted(t_s, t_val, side=side))


def add_derived_features(
    spikes_df: pd.DataFrame,
    t_s: np.ndarray,
    v_mV: np.ndarray,
    stim_start_idx: int,
    stim_end_idx: int,
    *,
    stro_after_peak_ms: float = 5.0,
    vrest_pre_thr_ms: float = 2.0,
    vrest_delta_after_stro_ms: float = 2.0,
) -> pd.DataFrame:
    """
    Same enrichment you used (STRO, v_rest_stim, exact AP/AHP areas, amp_thr_to_peak).
    """
    df = spikes_df.copy()
    n = len(df)

    for c in (
        "slow_trough_t", "slow_trough_v",
        "ahp_slope_ft_to_stro_mV_per_s", "v_rest_stim_mV",
        "AP_area_mV_s", "AHP_area_mV_s",
        "amp_thr_to_peak_mV",
    ):
        if c not in df.columns:
            df[c] = np.nan

    if n == 0:
        return df
    if "threshold_t" not in df.columns or "peak_t" not in df.columns:
        return df

    thr_t = pd.to_numeric(df["threshold_t"], errors="coerce").to_numpy(dtype=float)
    peak_t = pd.to_numeric(df["peak_t"], errors="coerce").to_numpy(dtype=float)

    thr_v = (
        pd.to_numeric(df["threshold_v"], errors="coerce").to_numpy(dtype=float)
        if "threshold_v" in df.columns else np.full(n, np.nan)
    )
    peak_v = (
        pd.to_numeric(df["peak_v"], errors="coerce").to_numpy(dtype=float)
        if "peak_v" in df.columns else np.full(n, np.nan)
    )

    stim_start_idx = int(stim_start_idx)
    stim_end_idx = int(stim_end_idx)

    stim_start_t = float(t_s[stim_start_idx]) if 0 <= stim_start_idx < len(t_s) else float(t_s[0])
    stim_end_t = float(t_s[stim_end_idx]) if 0 <= stim_end_idx < len(t_s) else float(t_s[-1])

    stro_t = np.full(n, np.nan, dtype=float)
    stro_v = np.full(n, np.nan, dtype=float)

    # STRO per spike
    for k in range(n):
        if not np.isfinite(peak_t[k]):
            continue
        next_thr = thr_t[k + 1] if (k + 1 < n and np.isfinite(thr_t[k + 1])) else stim_end_t
        a = peak_t[k] + (stro_after_peak_ms / 1000.0)
        b = next_thr
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue

        i0 = _np_idx(t_s, a, side="left")
        i1 = _np_idx(t_s, b, side="right") - 1
        i0 = max(i0, stim_start_idx)
        i1 = min(i1, stim_end_idx)
        if i1 <= i0:
            continue

        seg = v_mV[i0:i1 + 1]
        j = int(np.argmin(seg))
        idx = i0 + j
        stro_t[k] = float(t_s[idx])
        stro_v[k] = float(v_mV[idx])

    df["slow_trough_t"] = stro_t
    df["slow_trough_v"] = stro_v

    # AHP slope FT->STRO (if FT exists)
    if "fast_trough_t" in df.columns and "fast_trough_v" in df.columns:
        ft_t = pd.to_numeric(df["fast_trough_t"], errors="coerce").to_numpy(dtype=float)
        ft_v = pd.to_numeric(df["fast_trough_v"], errors="coerce").to_numpy(dtype=float)
        denom = (stro_t - ft_t)
        with np.errstate(divide="ignore", invalid="ignore"):
            ahp_slope = (stro_v - ft_v) / denom
        ahp_slope[~np.isfinite(ahp_slope)] = np.nan
        df["ahp_slope_ft_to_stro_mV_per_s"] = ahp_slope

    # Vrest during stim: exclude [thr-pre, stro+delta] windows
    if stim_end_idx <= stim_start_idx:
        df["v_rest_stim_mV"] = np.nan
        return df

    t_stim = t_s[stim_start_idx:stim_end_idx + 1]
    v_stim = v_mV[stim_start_idx:stim_end_idx + 1]
    mask = np.ones_like(v_stim, dtype=bool)

    pre_s = vrest_pre_thr_ms / 1000.0
    delta_s = vrest_delta_after_stro_ms / 1000.0

    for k in range(n):
        if not np.isfinite(thr_t[k]):
            continue
        start_excl = thr_t[k] - pre_s
        if np.isfinite(stro_t[k]):
            end_excl = stro_t[k] + delta_s
        else:
            if np.isfinite(peak_t[k]):
                end_excl = peak_t[k] + 0.010
            else:
                continue

        ia = int(np.searchsorted(t_stim, start_excl, side="left"))
        ib = int(np.searchsorted(t_stim, end_excl, side="right"))
        ia = max(0, ia)
        ib = min(len(mask), ib)
        if ib > ia:
            mask[ia:ib] = False

    v_rest_stim = float("nan")
    if np.any(mask):
        v_rest_stim = float(np.median(v_stim[mask]))
    df["v_rest_stim_mV"] = v_rest_stim

    # exact areas + amp
    ap_area = np.full(n, np.nan, dtype=float)
    ahp_area = np.full(n, np.nan, dtype=float)
    amp_thr_to_peak = np.full(n, np.nan, dtype=float)

    ok_amp = np.isfinite(peak_v) & np.isfinite(thr_v)
    amp_thr_to_peak[ok_amp] = peak_v[ok_amp] - thr_v[ok_amp]
    df["amp_thr_to_peak_mV"] = amp_thr_to_peak

    if "fast_trough_t" in df.columns:
        ft_t = pd.to_numeric(df["fast_trough_t"], errors="coerce").to_numpy(dtype=float)
    else:
        ft_t = np.full(n, np.nan, dtype=float)

    for k in range(n):
        if not np.isfinite(v_rest_stim):
            continue

        # AP area: [thr, ft] above vrest
        if np.isfinite(thr_t[k]) and np.isfinite(ft_t[k]) and ft_t[k] > thr_t[k]:
            a = max(thr_t[k], stim_start_t)
            b = min(ft_t[k], stim_end_t)
            if b > a:
                i0 = _np_idx(t_s, a, side="left")
                i1 = _np_idx(t_s, b, side="right") - 1
                i0 = max(i0, stim_start_idx)
                i1 = min(i1, stim_end_idx)
                if i1 > i0:
                    tt = t_s[i0:i1 + 1]
                    vv = v_mV[i0:i1 + 1]
                    y = np.maximum(vv - float(v_rest_stim), 0.0)
                    ap_area[k] = float(np.trapz(y, tt))

        # AHP area: [ft, next_thr] below vrest
        if np.isfinite(ft_t[k]):
            next_thr = thr_t[k + 1] if (k + 1 < n and np.isfinite(thr_t[k + 1])) else stim_end_t
            a = max(ft_t[k], stim_start_t)
            b = min(next_thr, stim_end_t)
            if b > a:
                i0 = _np_idx(t_s, a, side="left")
                i1 = _np_idx(t_s, b, side="right") - 1
                i0 = max(i0, stim_start_idx)
                i1 = min(i1, stim_end_idx)
                if i1 > i0:
                    tt = t_s[i0:i1 + 1]
                    vv = v_mV[i0:i1 + 1]
                    y = np.maximum(float(v_rest_stim) - vv, 0.0)
                    ahp_area[k] = float(np.trapz(y, tt))

    df["AP_area_mV_s"] = ap_area
    df["AHP_area_mV_s"] = ahp_area
    return df


def compute_sweep_features_ipfx(
    t_s: np.ndarray,
    v_mV: np.ndarray,
    i_pA: np.ndarray,
    stim_start_idx: int,
    stim_end_idx: int,
    onset_idx: int,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    if SpikeFeatureExtractor is None:
        raise RuntimeError("ipfx not importable.")

    start_t = float(t_s[int(stim_start_idx)])
    end_t = float(t_s[int(stim_end_idx)])
    onset_t = float(t_s[int(onset_idx)])

    # defaults consistent with your previous script
    sfx = SpikeFeatureExtractor(
        start=start_t,
        end=end_t,
        dv_cutoff=20.0,
        thresh_frac=0.05,
        reject_at_stim_start_interval=0.0,
        min_peak=-30.0,
        filter=10.0,
    )

    spikes_df = sfx.process(t_s, v_mV, i_pA)
    if spikes_df is None:
        spikes_df = pd.DataFrame()

    if len(spikes_df) > 0:
        spikes_df = add_derived_features(
            spikes_df=spikes_df,
            t_s=t_s,
            v_mV=v_mV,
            stim_start_idx=int(stim_start_idx),
            stim_end_idx=int(stim_end_idx),
        )
    else:
        for c in (
            "slow_trough_t", "slow_trough_v",
            "ahp_slope_ft_to_stro_mV_per_s", "v_rest_stim_mV",
            "AP_area_mV_s", "AHP_area_mV_s",
            "amp_thr_to_peak_mV",
        ):
            spikes_df[c] = np.nan

    n_spikes = int(len(spikes_df))
    stim_dur_s = max(1e-12, end_t - start_t)
    firing_rate_hz = float(n_spikes / stim_dur_s)

    first_latency_ms = float("nan")
    first_spike_i_pA = float("nan")

    mean_isi_ms = isi_first_ms = isi_last_ms = adaptation_index = float("nan")
    mean_thr_v = mean_width_ms = mean_ud_ratio = float("nan")

    if n_spikes > 0:
        thr_t = spikes_df["threshold_t"].to_numpy(dtype=float) if "threshold_t" in spikes_df.columns else np.array([])
        thr_v = spikes_df["threshold_v"].to_numpy(dtype=float) if "threshold_v" in spikes_df.columns else np.array([])
        if thr_t.size > 0 and np.isfinite(thr_t[0]):
            first_latency_ms = float((thr_t[0] - onset_t) * 1e3)

        if "threshold_index" in spikes_df.columns and len(spikes_df["threshold_index"]) > 0:
            k = spikes_df["threshold_index"].iloc[0]
            if np.isfinite(k):
                kk = int(k)
                if 0 <= kk < len(i_pA):
                    first_spike_i_pA = float(i_pA[kk])

        thr_t = thr_t[np.isfinite(thr_t)]
        if thr_t.size >= 2:
            isis_s = np.diff(thr_t)
            isi_ms = isis_s * 1e3
            mean_isi_ms = float(np.mean(isi_ms)) if isi_ms.size else float("nan")
            isi_first_ms = float(isi_ms[0]) if isi_ms.size else float("nan")
            isi_last_ms = float(isi_ms[-1]) if isi_ms.size else float("nan")
            adaptation_index = float(_adaptation_index_from_threshold_times_s(thr_t))

        mean_thr_v = float(np.nanmean(thr_v)) if thr_v.size else float("nan")
        if "width" in spikes_df.columns:
            w = spikes_df["width"].to_numpy(dtype=float)
            mean_width_ms = float(np.nanmean(w) * 1e3) if w.size else float("nan")
        if "upstroke_downstroke_ratio" in spikes_df.columns:
            r = spikes_df["upstroke_downstroke_ratio"].to_numpy(dtype=float)
            mean_ud_ratio = float(np.nanmean(r)) if r.size else float("nan")

    feats = dict(
        n_spikes=n_spikes,
        stim_dur_s=stim_dur_s,
        firing_rate_hz=firing_rate_hz,
        first_spike_latency_ms=first_latency_ms,
        first_spike_i_pA=first_spike_i_pA,
        mean_isi_ms=mean_isi_ms,
        isi_first_ms=isi_first_ms,
        isi_last_ms=isi_last_ms,
        adaptation_index=adaptation_index,
        mean_threshold_v_mV=mean_thr_v,
        mean_width_ms=mean_width_ms,
        mean_upstroke_downstroke_ratio=mean_ud_ratio,
    )
    return feats, spikes_df


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _safe_div(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    if isinstance(out, pd.Series):
        out = out.replace([np.inf, -np.inf], np.nan)
    return out


def compute_nss_per_spike(spikes: pd.DataFrame) -> pd.DataFrame:
    df = spikes.copy()

    thr_t = _col(df, "threshold_t")
    thr_v = _col(df, "threshold_v")
    peak_t = _col(df, "peak_t")
    peak_v = _col(df, "peak_v")
    ft_t = _col(df, "fast_trough_t")
    ft_v = _col(df, "fast_trough_v")
    ud_ratio = _col(df, "upstroke_downstroke_ratio")

    stro_t = _col(df, "slow_trough_t")
    stro_v = _col(df, "slow_trough_v")
    ahp_slope = _col(df, "ahp_slope_ft_to_stro_mV_per_s")
    vrest_stim = _col(df, "v_rest_stim_mV")

    ap_area = _col(df, "AP_area_mV_s")
    ahp_area = _col(df, "AHP_area_mV_s")
    amp_thr_to_peak = _col(df, "amp_thr_to_peak_mV")

    ap_halfwidth = (peak_t - thr_t) / 2.0
    down_width = (ft_t - peak_t)
    updown_width = (ft_t - thr_t)

    width = (thr_t + ap_halfwidth) - (peak_t + ((peak_t - ft_t) / 2.0))
    width = width.abs()

    height = (peak_v - ft_v).abs()
    dV_deep = (thr_v - ft_v).abs()

    denom = (peak_v - ft_v).abs()
    num = (peak_v - thr_v).abs()
    dV_ratio = _safe_div(num, denom)

    slope_deep = _safe_div((ft_v - thr_v).abs(), (ft_t - thr_t).abs())
    dV_thrp = (thr_v - peak_v).abs()

    ahp_depth = (vrest_stim - stro_v)

    out = pd.DataFrame({
        "threshold_t": thr_t,
        "threshold_v": thr_v,
        "peak_t": peak_t,
        "peak_v": peak_v,
        "fast_trough_t": ft_t,
        "fast_trough_v": ft_v,
        "upstroke_downstroke_ratio": ud_ratio,

        "AP_halfwidth": ap_halfwidth,
        "Down_width": down_width,
        "UpDown_width": updown_width,
        "Width": width,
        "Height": height,
        "dV_deep": dV_deep,
        "dV_ratio": dV_ratio,
        "Slope_deep": slope_deep,
        "dV_thrp": dV_thrp,
        "UpDown_ratio": ud_ratio,

        "slow_trough_t": stro_t,
        "slow_trough_v": stro_v,
        "AHP_slope_mV_per_s": ahp_slope,
        "Vrest_stim_mV": vrest_stim,
        "AHP_depth_mV": ahp_depth,

        "AP_area_mV_s": ap_area,
        "AHP_area_mV_s": ahp_area,
        "amp_thr_to_peak_mV": amp_thr_to_peak,
    })
    return out


def add_spike_index_within_sweep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "threshold_t" in df.columns:
        df = df.sort_values(["specimen_id", "sweep_id", "threshold_t"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.sort_values(["specimen_id", "sweep_id"], kind="mergesort").reset_index(drop=True)
    df["spike_idx"] = df.groupby(["specimen_id", "sweep_id"]).cumcount()
    df["spike_idx_1based"] = df["spike_idx"] + 1
    return df


# -----------------------------
# EP row export (Ramp only for PatchSeq; PatchClamp uses your existing exporter)
# -----------------------------
def pick_reference_sweep_ramp(sweep_df: pd.DataFrame) -> pd.Series:
    df = sweep_df.copy()
    for c in ["n_spikes", "sweep_id"]:
        if c not in df.columns:
            # RuntimeError, not SystemExit: this runs per-specimen inside a try/except
            # Exception loop in main(). SystemExit does not subclass Exception, so it
            # was never caught here -- it killed the whole batch on the first specimen
            # that hit this condition instead of being skipped and counted as a failure.
            raise RuntimeError(f"sweep_features.csv missing '{c}' (Ramp reference selection).")
    df["n_spikes"] = pd.to_numeric(df["n_spikes"], errors="coerce")
    df["sweep_id"] = pd.to_numeric(df["sweep_id"], errors="coerce")

    fired = df[df["n_spikes"] > 0].copy()
    if fired.empty:
        # see note above pick_reference_sweep_ramp's other raise: must be an Exception
        # subclass to be caught by the per-specimen try/except in main().
        raise RuntimeError("Ramp: no sweeps with n_spikes>0 (cannot pick reference sweep).")

    if "ramp_level_pA_at_first_spike" in fired.columns:
        fired["ramp_level_pA_at_first_spike"] = pd.to_numeric(fired["ramp_level_pA_at_first_spike"], errors="coerce")
        fired2 = fired[np.isfinite(fired["ramp_level_pA_at_first_spike"])].copy()
        if not fired2.empty:
            return fired2.sort_values(["ramp_level_pA_at_first_spike", "sweep_id"]).iloc[0]
    return fired.sort_values(["sweep_id"]).iloc[0]


def pick_first_spike_in_sweep(spike_df: pd.DataFrame, sweep_id: int) -> pd.Series:
    df = spike_df.copy()
    df["sweep_id"] = pd.to_numeric(df["sweep_id"], errors="coerce")
    sub = df[df["sweep_id"] == int(sweep_id)].copy()
    if sub.empty:
        # must be an Exception subclass -- see note above pick_reference_sweep_ramp.
        raise RuntimeError(f"No spikes for sweep_id={sweep_id}.")
    if "threshold_t" in sub.columns:
        sub["threshold_t"] = pd.to_numeric(sub["threshold_t"], errors="coerce")
        sub = sub.sort_values("threshold_t", kind="mergesort")
    return sub.iloc[0]


def pick_first_nss_spike_in_sweep(nss_spike_df: pd.DataFrame, sweep_id: int) -> Optional[pd.Series]:
    df = nss_spike_df.copy()
    if "sweep_id" not in df.columns:
        return None
    df["sweep_id"] = pd.to_numeric(df["sweep_id"], errors="coerce")
    sub = df[df["sweep_id"] == int(sweep_id)].copy()
    if sub.empty:
        return None
    if "spike_idx" in sub.columns:
        sub["spike_idx"] = pd.to_numeric(sub["spike_idx"], errors="coerce")
        s0 = sub[sub["spike_idx"] == 0].copy()
        if not s0.empty:
            if "threshold_t" in s0.columns:
                s0["threshold_t"] = pd.to_numeric(s0["threshold_t"], errors="coerce")
                s0 = s0.sort_values("threshold_t", kind="mergesort")
            return s0.iloc[0]
    if "threshold_t" in sub.columns:
        sub["threshold_t"] = pd.to_numeric(sub["threshold_t"], errors="coerce")
        sub = sub.sort_values("threshold_t", kind="mergesort")
    return sub.iloc[0]


def export_patchseq_ep_row(
    specimen_id: int,
    feat_dir: str,
    stim_suffix: str = "ramp",
) -> str:
    """
    Write ep_row.csv in feat_dir (Ramp only).
    Returns path to ep_row.csv.
    """
    sweep_csv = os.path.join(feat_dir, "sweep_features.csv")
    spike_csv = os.path.join(feat_dir, "spike_table.csv")
    nss_csv = os.path.join(feat_dir, "nss_spike_features.csv")

    if not os.path.exists(sweep_csv) or not os.path.exists(spike_csv):
        # must be an Exception subclass -- see note above pick_reference_sweep_ramp.
        raise RuntimeError(f"Missing sweep_features.csv or spike_table.csv in {feat_dir}")

    sweep_df = pd.read_csv(sweep_csv)

    # Pick the reference sweep BEFORE reading spike_table.csv. A specimen whose
    # QC-passing sweep(s) all have n_spikes==0 is a normal, common outcome (a
    # near-threshold ramp that never crosses spike threshold) -- when that happens,
    # spike_table.csv was written as a literally empty file (no header) by
    # patchseq_process_one_specimen, and reading it unconditionally here raised a
    # bare pandas.errors.EmptyDataError instead of the informative "no sweeps with
    # n_spikes>0" error that pick_reference_sweep_ramp already gives. Checking the
    # sweep-level spike count first means that case fails with the right message.
    ref = pick_reference_sweep_ramp(sweep_df)
    ref_sweep_id = int(pd.to_numeric(ref["sweep_id"], errors="coerce"))

    try:
        spike_df = pd.read_csv(spike_csv)
    except pd.errors.EmptyDataError:
        spike_df = pd.DataFrame()

    spk = pick_first_spike_in_sweep(spike_df, ref_sweep_id)

    suf = "_" + stim_suffix  # "_ramp"

    def num(series, k):
        return pd.to_numeric(series.get(k, np.nan), errors="coerce")

    row: Dict[str, Any] = {"specimen_id": int(specimen_id)}

    # CRE (if present)
    row["cre_line"] = str(ref.get("cre_line", spk.get("cre_line", "")))
    row["cre_type"] = str(ref.get("cre_type", spk.get("cre_type", "Unsure")))

    # Reference sweep meta
    row[f"latency{suf}"] = num(ref, "first_spike_latency_ms") / 1000.0
    row[f"ref_sweep_id{suf}"] = ref_sweep_id
    row[f"ramp_level_pA_at_first_spike{suf}"] = num(ref, "ramp_level_pA_at_first_spike")

    # Core first-spike markers (best effort)
    core_keys = [
        "threshold_t", "threshold_v",
        "peak_t", "peak_v",
        "fast_trough_t", "fast_trough_v",
        "slow_trough_t", "slow_trough_v",
        "upstroke_downstroke_ratio",
        "v_rest_stim_mV",
        "AP_area_mV_s", "AHP_area_mV_s", "amp_thr_to_peak_mV",
        "ahp_slope_ft_to_stro_mV_per_s",
    ]
    for k in core_keys:
        row[f"{k}{suf}" if k not in ("v_rest_stim_mV",) else f"vrest{suf}"] = num(spk, k)

    # NSS exports (rheo_first_*) + firstspkmean_* across sweeps
    if os.path.exists(nss_csv):
        nss = pd.read_csv(nss_csv)
        if not nss.empty:
            # rheo_first_*
            s = pick_first_nss_spike_in_sweep(nss, ref_sweep_id)
            if s is not None:
                nss_keys = [
                    "Width", "Height", "dV_deep", "dV_ratio", "Slope_deep", "UpDown_ratio",
                    "AHP_depth_mV", "AHP_slope_mV_per_s", "Vrest_stim_mV",
                    "AP_area_mV_s", "AHP_area_mV_s", "amp_thr_to_peak_mV",
                ]
                for k in nss_keys:
                    if k in s.index:
                        row[f"rheo_first_{k}{suf}"] = pd.to_numeric(s.get(k, np.nan), errors="coerce")

            # firstspkmean_*: mean across sweeps of spike_idx==0
            if "specimen_id" in nss.columns:
                nss2 = nss.copy()
                nss2["specimen_id"] = pd.to_numeric(nss2["specimen_id"], errors="coerce")
                sub = nss2[nss2["specimen_id"] == int(specimen_id)].copy()
                if "spike_idx" in sub.columns:
                    sub["spike_idx"] = pd.to_numeric(sub["spike_idx"], errors="coerce")
                    sub = sub[sub["spike_idx"] == 0].copy()
                if not sub.empty:
                    for k in [
                        "Width", "Height", "dV_deep", "dV_ratio", "Slope_deep", "UpDown_ratio",
                        "AHP_depth_mV", "AHP_slope_mV_per_s", "Vrest_stim_mV",
                        "AP_area_mV_s", "AHP_area_mV_s", "amp_thr_to_peak_mV",
                    ]:
                        if k in sub.columns:
                            row[f"firstspkmean_{k}{suf}"] = float(pd.to_numeric(sub[k], errors="coerce").mean())

    out_csv = os.path.join(feat_dir, "ep_row.csv")
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    return out_csv


def estimate_ramp_stim_window(t_s: np.ndarray, onset_idx: int) -> Tuple[int, int]:
    n = len(t_s)
    s0 = max(0, int(onset_idx))
    e0 = n - 1
    if e0 <= s0:
        s0, e0 = 0, n - 1
    return s0, e0


def patchseq_process_one_specimen(
    specimen_id: int,
    df_idx: pd.DataFrame,
    out_root: str,
    backend: str = "ipfx",
    save_spike_table: bool = True,
) -> Tuple[str, Optional[str]]:
    """
    df_idx: the QC-passing ramp sweeps of the specimen (rows of its index_npz.csv).
    Returns (feat_dir, ep_row_csv_or_none).
    """
    if df_idx.empty:
        raise RuntimeError(f"{specimen_id}: no QC-pass ramp sweeps")

    feat_dir = os.path.join(out_root, "features", str(specimen_id))
    safe_mkdir(feat_dir)

    sweep_rows: List[Dict[str, Any]] = []
    spike_tables: List[pd.DataFrame] = []

    def run_backend(t_s, v_mV, i_pA, stim_start_idx, stim_end_idx, onset_idx):
        return compute_sweep_features_ipfx(t_s, v_mV, i_pA, stim_start_idx, stim_end_idx, onset_idx)

    for _, r in df_idx.iterrows():
        npz_path = str(r.get("npz_crop_path", "")).strip()
        if not npz_path or not os.path.exists(npz_path):
            continue

        t_s, v_mV, i_pA, meta = load_npz(npz_path)
        onset_idx = int(meta.get("onset_idx", 0) or 0)
        stim_start_idx, stim_end_idx = estimate_ramp_stim_window(t_s, onset_idx)

        feats, spikes_df = run_backend(t_s, v_mV, i_pA, stim_start_idx, stim_end_idx, onset_idx)

        # ramp level = current at first spike threshold (NaN if no spikes)
        ramp_level = float(feats.get("first_spike_i_pA", float("nan")))

        sweep_id = r.get("sweep_id", meta.get("sweep_id", os.path.basename(npz_path)))
        try:
            sweep_id_int = int(pd.to_numeric(sweep_id, errors="coerce"))
        except Exception:
            sweep_id_int = -1

        cre_line = str(r.get("cre_line", meta.get("cre_line", "")) or "")
        cre_type = str(r.get("cre_type", meta.get("cre_type", "Unsure")) or "Unsure")

        sweep_rows.append({
            "specimen_id": int(pd.to_numeric(meta.get("specimen_id", specimen_id), errors="coerce")) if str(meta.get("specimen_id", "")).strip() else int(specimen_id),
            "stimulus": "Ramp",
            "backend": backend,
            "sweep_id": sweep_id_int,
            "npz_crop_path": npz_path,
            "onset_idx_crop": int(onset_idx),
            "stim_start_idx": int(stim_start_idx),
            "stim_end_idx": int(stim_end_idx),
            "ramp_level_pA_at_first_spike": ramp_level if np.isfinite(ramp_level) else float("nan"),
            "cre_line": cre_line,
            "cre_type": cre_type,
            **feats,
        })

        if save_spike_table and spikes_df is not None and len(spikes_df) > 0:
            sdf = spikes_df.copy()
            sdf["specimen_id"] = int(specimen_id)
            sdf["stimulus"] = "Ramp"
            sdf["backend"] = backend
            sdf["sweep_id"] = sweep_id_int
            sdf["npz_crop_path"] = npz_path
            sdf["stim_start_idx"] = int(stim_start_idx)
            sdf["stim_end_idx"] = int(stim_end_idx)
            sdf["onset_idx"] = int(onset_idx)
            sdf["cre_line"] = cre_line
            sdf["cre_type"] = cre_type
            spike_tables.append(sdf)

    df_sweep = pd.DataFrame(sweep_rows)
    if df_sweep.empty:
        # must be an Exception subclass -- see note above pick_reference_sweep_ramp.
        raise RuntimeError(f"{specimen_id}: no sweeps processed (missing NPZ paths?)")

    # minimal cell_features.csv (Ramp-only)
    df_cell = pd.DataFrame([{
        "specimen_id": int(specimen_id),
        "stimulus": "Ramp",
        "backend": backend,
        "cre_line": str(df_sweep["cre_line"].dropna().iloc[0]) if df_sweep["cre_line"].notna().any() else "",
        "cre_type": str(df_sweep["cre_type"].dropna().iloc[0]) if df_sweep["cre_type"].notna().any() else "Unsure",
        "n_sweeps": int(df_sweep.shape[0]),
        "n_spiking_sweeps": int((pd.to_numeric(df_sweep["n_spikes"], errors="coerce") > 0).sum()),
        "mean_n_spikes": float(pd.to_numeric(df_sweep["n_spikes"], errors="coerce").mean()),
        "mean_firing_rate_hz": float(pd.to_numeric(df_sweep["firing_rate_hz"], errors="coerce").mean()),
        "mean_first_spike_latency_ms": float(pd.to_numeric(df_sweep["first_spike_latency_ms"], errors="coerce").mean()),
        "mean_threshold_v_mV": float(pd.to_numeric(df_sweep["mean_threshold_v_mV"], errors="coerce").mean()),
        "mean_width_ms": float(pd.to_numeric(df_sweep["mean_width_ms"], errors="coerce").mean()),
        "mean_upstroke_downstroke_ratio": float(pd.to_numeric(df_sweep["mean_upstroke_downstroke_ratio"], errors="coerce").mean()),
        "mean_adaptation_index": float(pd.to_numeric(df_sweep["adaptation_index"], errors="coerce").mean()),
        "mean_ramp_level_pA_at_first_spike": float(pd.to_numeric(df_sweep["ramp_level_pA_at_first_spike"], errors="coerce").mean()),
    }])

    out_sweep_csv = os.path.join(feat_dir, "sweep_features.csv")
    out_cell_csv = os.path.join(feat_dir, "cell_features.csv")
    df_sweep.sort_values(["sweep_id"]).to_csv(out_sweep_csv, index=False)
    df_cell.to_csv(out_cell_csv, index=False)

    out_spike_csv = os.path.join(feat_dir, "spike_table.csv")
    if save_spike_table:
        if spike_tables:
            pd.concat(spike_tables, ignore_index=True).to_csv(out_spike_csv, index=False)
        else:
            pd.DataFrame().to_csv(out_spike_csv, index=False)

    # NSS per spike -> nss_spike_features.csv
    nss_out_csv = os.path.join(feat_dir, "nss_spike_features.csv")
    if save_spike_table and os.path.exists(out_spike_csv):
        # out_spike_csv was just written above as a literally empty file (no header)
        # whenever every processed sweep had zero detected spikes -- a normal outcome
        # for a near-threshold ramp, not an error. Reading it back unconditionally
        # raised a bare pandas.errors.EmptyDataError here instead of falling through
        # to the "no spikes" path below. This is the actual crash site for that case;
        # see the matching comment in export_patchseq_ep_row for the same failure mode.
        try:
            spikes = pd.read_csv(out_spike_csv)
        except pd.errors.EmptyDataError:
            spikes = pd.DataFrame()
        if spikes is not None and not spikes.empty:
            nss = compute_nss_per_spike(spikes)
            keep_cols = ["specimen_id", "stimulus", "backend", "sweep_id", "npz_crop_path", "cre_line", "cre_type"]
            keep_cols = [c for c in keep_cols if c in spikes.columns]
            out_spk = pd.concat([spikes[keep_cols].reset_index(drop=True), nss.reset_index(drop=True)], axis=1)
            out_spk = add_spike_index_within_sweep(out_spk)
            out_spk.to_csv(nss_out_csv, index=False)
        else:
            pd.DataFrame().to_csv(nss_out_csv, index=False)
    else:
        pd.DataFrame().to_csv(nss_out_csv, index=False)

    # EP row (Ramp only)
    ep_row_csv = export_patchseq_ep_row(int(specimen_id), feat_dir, stim_suffix="ramp")
    return feat_dir, ep_row_csv


def main() -> None:
    from ..ephys.common import resolve_npz
    from ..paths import NPZ_DIR, NSS_DIR, RAMP_QC_CSV, ensure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    shard_dir = ensure(NSS_DIR / "shards")
    if a.merge:
        parts = sorted(shard_dir.glob("ep_s*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts if os.path.getsize(p) > 0], ignore_index=True)
        # specimens in lexicographic order of the id string, as in the published run
        df = df.drop_duplicates(subset=["specimen_id"], keep="last")
        df = df.iloc[np.argsort(df["specimen_id"].astype(str).values, kind="stable")]
        df.to_csv(NSS_DIR / "PatchSeq_EP_features_mouse.csv", index=False)
        print(f"MERGED {len(parts)} shards -> {len(df)} neurons x {df.shape[1]} cols")
        return

    qc = pd.read_csv(RAMP_QC_CSV)
    qc = qc[qc["qc_pass"].astype(str).str.lower().isin(["true", "1"])]
    ids = sorted(qc["specimen_id"].astype(str).unique())[a.shard::a.n_shards]
    out_csv = shard_dir / f"ep_s{a.shard:03d}.csv"
    if out_csv.exists():
        out_csv.unlink()
    failures = 0
    for k, sid in enumerate(ids, 1):
        d = NPZ_DIR / "ramp" / sid
        try:
            idx = pd.read_csv(d / "index_npz.csv")
            idx["npz_crop_path"] = idx["npz_crop_path"].map(lambda p: resolve_npz(str(p), d))
            keep = set(qc.loc[qc.specimen_id.astype(str) == sid, "npz_crop_path"].astype(str))
            idx = idx[idx["npz_crop_path"].astype(str).isin(keep)]
            _, ep_row_csv = patchseq_process_one_specimen(int(sid), idx, str(NSS_DIR))
            row = pd.read_csv(ep_row_csv)
            if row.empty:
                raise RuntimeError(f"ep_row.csv empty for specimen {sid}")
            row["dataset"] = "PatchSeq"
            row["species"] = "mouse"
            row.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        except Exception as e:  # noqa: BLE001  (a neuron without a usable ramp is skipped)
            failures += 1
            print(f"[FAIL] {sid}: {e!r}", file=sys.stderr)
        if k % 50 == 0:
            print(f"[{k}/{len(ids)}]", flush=True)
    print(f"done shard {a.shard}: {len(ids) - failures} neurons, {failures} failures -> {out_csv}")


if __name__ == "__main__":
    main()
