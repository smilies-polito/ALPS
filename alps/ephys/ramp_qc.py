#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 02: quality control of the ramp sweeps.

Same metrics and decision rules as the QC used for the paper (thresholds in QCParams;
only the ramp sweeps are tested in the Patch-seq dataset):
  reject if dur_post_onset_s < 0.20                      (ramp_too_short)
  reject if v_range_p95_p5_mV < 6.0                      (ramp_flat_global)
  reject if win_last_act_mV < 2.0 and win_last_first_ratio < 0.30   (ramp_dies_late)
Metrics are computed on the baseline-removed voltage after stimulus onset, after trimming
the constant padding that NWB appends to the commanded stimulus length.

Unlike the original script, nothing is moved or deleted: the result is one table,
output/ephys/ramp_qc.csv, with one row per ramp sweep and the columns qc_pass,
qc_fail_reason and the metrics. Stage 03 (best_ramp) reads it.

    python -m alps.ephys.ramp_qc --jobs 16
"""

import os
import json
import time
import argparse
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd


# -----------------------------
# IO helpers
# -----------------------------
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


def trailing_fill_start(v: np.ndarray, fs: float, min_fill_ms: float = 50.0) -> int:
    """
    Index where the trailing constant-fill run begins, or len(v) if there is none.

    MIES/NWB stores the *commanded* stimulus waveform at the full stimulus-set length
    and pads the *acquired response* to match it. For ramp-to-rheobase sets such as
    C1RP25PR1S (34 s set length) acquisition stops ~1 s after the cell fires, so the
    response carries a long run of a single repeated value (0.0 in the DANDI
    conversion; NaN in Allen's own convention, which is what ipfx.epochs
    .get_recording_epoch keys off).

    That padding is NOT signal. Measuring windowed activity over it makes the late
    window perfectly flat, which is what the ramp "dies late" rule then rejects --
    i.e. the rule fires because the protocol terminated correctly, not because the
    neuron died. Verified on real data: the padded run is bit-exact (zero variance
    across >1.5e6 samples) while the live region has std ~15 mV; no analog recording
    produces that.

    Detection is on the raw trace, before baseline subtraction, and is value-agnostic
    (works for 0.0-fill, NaN-fill, or any constant), so it does not assume a fill value.
    """
    n = len(v)
    if n < 2 or not (np.isfinite(fs) and fs > 0):
        return n

    # NaN-fill (Allen convention): recording ends at the last finite sample.
    finite = np.isfinite(v)
    if not finite.all():
        if not finite.any():
            return n
        last_finite = int(np.flatnonzero(finite)[-1])
        if (n - 1 - last_finite) * (1000.0 / fs) >= min_fill_ms:
            return last_finite + 1

    # Constant-value fill (DANDI convention): find the trailing run equal to v[-1].
    last = v[-1]
    if not np.isfinite(last):
        return n
    differs = np.flatnonzero(v != last)
    if differs.size == 0:
        return n  # entire trace constant -- leave it; range-based rules will reject it
    start = int(differs[-1]) + 1

    run_ms = (n - start) * (1000.0 / fs)
    if run_ms < min_fill_ms:
        return n  # too short to be padding; could be genuine flat signal
    return start


def infer_fs(t: np.ndarray, meta: Dict[str, Any]) -> float:
    # Prefer meta fs_hz
    fs_meta = meta.get("fs_hz", None)
    if fs_meta is not None and fs_meta != "" and fs_meta != 0:
        try:
            return float(fs_meta)
        except Exception:
            pass
    # Infer from time axis
    if len(t) > 2:
        dt = np.median(np.diff(t))
        if np.isfinite(dt) and dt > 0:
            return float(1.0 / dt)
    return float("nan")


def robust_baseline(x: np.ndarray, n0: int) -> float:
    n0 = max(10, min(n0, len(x)))
    return float(np.median(x[:n0]))


# -----------------------------
# Metrics
# -----------------------------
def robust_range_p95_p5(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        return float("nan")
    p5, p95 = np.percentile(x, [5, 95])
    return float(p95 - p5)


def safe_std(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        return float("nan")
    return float(np.std(x))


def window_activity(v: np.ndarray, k: int = 4) -> Tuple[float, float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 200:
        return (float("nan"), float("nan"), float("nan"))

    edges = np.linspace(0, v.size, k + 1).astype(int)
    acts: List[float] = []
    for j in range(k):
        a, b = int(edges[j]), int(edges[j + 1])
        seg = v[a:b]
        acts.append(robust_range_p95_p5(seg))

    first_act = acts[0]
    last_act = acts[-1]
    if np.isfinite(first_act) and first_act > 1e-12 and np.isfinite(last_act):
        ratio = float(last_act / first_act)
    else:
        ratio = float("nan")
    return float(first_act), float(last_act), ratio


def window_medians(v: np.ndarray, k: int = 4) -> Tuple[float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 200:
        return (float("nan"), float("nan"))
    edges = np.linspace(0, v.size, k + 1).astype(int)
    a0, b0 = int(edges[0]), int(edges[1])
    aL, bL = int(edges[-2]), int(edges[-1])
    first = v[a0:b0]
    last = v[aL:bL]
    if first.size < 10 or last.size < 10:
        return (float("nan"), float("nan"))
    return float(np.median(first)), float(np.median(last))


def tail_dropout_metrics(v: np.ndarray, fs: float, tail_s: float, near0_eps_mV: float) -> Tuple[float, float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 50:
        return (float("nan"), float("nan"), float("nan"))

    n = v.size
    if np.isfinite(fs) and fs > 0 and np.isfinite(tail_s) and tail_s > 0:
        n_tail = int(round(tail_s * fs))
        n_tail = int(np.clip(n_tail, max(10, n // 50), n))
    else:
        n_tail = max(10, n // 10)

    tail = v[-n_tail:]
    frac0 = float(np.mean(np.abs(tail) < float(near0_eps_mV))) if tail.size else float("nan")
    std = float(np.std(tail)) if tail.size else float("nan")
    mean = float(np.mean(tail)) if tail.size else float("nan")
    return frac0, std, mean


def mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        return float("nan")
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def detect_spike_evidence(
    v: np.ndarray,
    fs: float,
    v_thr_mV: float = -10.0,
    dvdt_min_mV_s: float = 20000.0,
    refractory_ms: float = 2.0,
    min_events: int = 3,
) -> Dict[str, Any]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 50 or not np.isfinite(fs) or fs <= 0:
        return {
            "spike_present": False,
            "spike_vmax_mV": float("nan"),
            "spike_n_slope_events": 0,
            "spike_dvdt_thr_mV_s": float("nan"),
        }

    vmax = float(np.max(v)) if v.size else float("nan")
    peak_hit = np.isfinite(vmax) and (vmax > float(v_thr_mV))

    dvdt = np.gradient(v) * float(fs)  # mV/s
    dvdt = dvdt[np.isfinite(dvdt)]
    if dvdt.size < 50:
        return {
            "spike_present": bool(peak_hit),
            "spike_vmax_mV": vmax,
            "spike_n_slope_events": 0,
            "spike_dvdt_thr_mV_s": float(dvdt_min_mV_s),
        }

    dvdt_mad = mad(dvdt)
    thr = float(dvdt_min_mV_s)
    if np.isfinite(dvdt_mad) and dvdt_mad > 0:
        thr = max(thr, 6.0 * dvdt_mad)

    refractory = int(round((refractory_ms / 1000.0) * fs))
    refractory = max(1, refractory)

    crossings = np.where(dvdt > thr)[0]
    n_events = 0
    last_idx = -10**9
    for idx in crossings:
        if idx - last_idx >= refractory:
            n_events += 1
            last_idx = idx

    slope_hit = n_events >= int(min_events)
    spike_present = bool(peak_hit or slope_hit)

    return {
        "spike_present": spike_present,
        "spike_vmax_mV": vmax,
        "spike_n_slope_events": int(n_events),
        "spike_dvdt_thr_mV_s": float(thr),
    }


def detect_spike_train_by_crossings(
    v: np.ndarray,
    fs: float,
    peak_thr_mV: float = 10.0,
    reset_thr_mV: float = 0.0,
    refractory_ms: float = 2.0,
    min_spikes: int = 5,
    min_windows: int = 2,
    win_s: float = 5.0,
) -> Dict[str, Any]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]

    if v.size < 50 or not np.isfinite(fs) or fs <= 0:
        return {"spike_train_present": False, "spike_train_n_spikes": 0, "spike_train_n_windows": 0}

    peak_thr = float(peak_thr_mV)
    reset_thr = float(reset_thr_mV)

    refractory = int(round((refractory_ms / 1000.0) * float(fs)))
    refractory = max(1, refractory)

    armed = True
    waiting_reset = False
    last_event = -10**12
    n_spikes = 0
    spike_sample_idx: List[int] = []

    for idx, vv in enumerate(v):
        if idx - last_event < refractory:
            continue

        if armed and (vv >= peak_thr):
            waiting_reset = True
            armed = False

        elif waiting_reset and (vv <= reset_thr):
            n_spikes += 1
            spike_sample_idx.append(idx)
            last_event = idx
            waiting_reset = False
            armed = True

        elif (not armed) and (not waiting_reset):
            armed = (vv <= reset_thr)

    if n_spikes <= 0:
        return {"spike_train_present": False, "spike_train_n_spikes": 0, "spike_train_n_windows": 0}

    win_s = float(win_s) if np.isfinite(win_s) and win_s > 0 else 5.0
    win_n = int(round(win_s * float(fs)))
    win_n = max(1, win_n)

    win_ids = set(int(si // win_n) for si in spike_sample_idx)
    n_windows = len(win_ids)

    present = (n_spikes >= int(min_spikes)) and (n_windows >= int(min_windows))
    return {
        "spike_train_present": bool(present),
        "spike_train_n_spikes": int(n_spikes),
        "spike_train_n_windows": int(n_windows),
    }


# -----------------------------
# QC policy
# -----------------------------
@dataclass
class QCParams:
    baseline_ms: float = 50.0

    # Trailing stimulus-set padding (see trailing_fill_start)
    trim_trailing_fill: bool = True
    trim_fill_min_ms: float = 50.0

    # Ramp
    ramp_min_post_onset_s: float = 0.20
    ramp_flat_range_mV: float = 6.00
    ramp_dies_last_act_mV: float = 2.00
    ramp_dies_last_first_ratio: float = 0.30

    # Tail (optional)
    ramp_tail_s: float = 3.0
    ramp_tail_near0_eps_mV: float = 1.0
    ramp_tail_dead_enable: bool = False
    ramp_tail_std_min_mV: float = 0.50
    ramp_tail_mean_abs_max_mV: float = 1.0

    # Drift (optional)
    ramp_drift_enable: bool = False
    ramp_drift_rate_max_mV_s: float = 2.0

    # Onset missing heuristic (optional)
    ramp_onset_missing_enable: bool = False
    ramp_onset_missing_min_dur_s: float = 20.0
    ramp_onset_missing_min_range_mV: float = 30.0

    # Spike evidence (reporting)
    spike_v_thr_mV: float = -10.0
    spike_dvdt_min_mV_s: float = 20000.0
    spike_refractory_ms: float = 2.0
    spike_min_events: int = 3

    # TRUE spike train
    spike_train_peak_thr_mV: float = 10.0
    spike_train_reset_thr_mV: float = 0.0
    spike_train_refractory_ms: float = 2.0
    spike_train_min_spikes: int = 5
    spike_train_min_windows: int = 2
    spike_train_win_s: float = 5.0

    # Long Square
    ls_min_post_onset_s: float = 0.10


def normalize_stim_label(stimulus_dir: str) -> str:
    s = (stimulus_dir or "").strip().lower()
    if s in ("ramp",):
        return "Ramp"
    if s in ("long_square", "long square", "longsquare"):
        return "Long_Square"
    # fallback: keep original-ish
    return stimulus_dir


def qc_decision(stimulus_dir: str, m: Dict[str, Any], p: QCParams) -> Tuple[bool, str, str]:
    stim_norm = normalize_stim_label(stimulus_dir)

    fail: List[str] = []
    warn: List[str] = []

    dur_post = m.get("dur_post_onset_s", np.nan)
    rrob = m.get("v_range_p95_p5_mV", np.nan)
    last_act = m.get("win_last_act_mV", np.nan)
    ratio = m.get("win_last_first_ratio", np.nan)

    drift_rate = m.get("drift_rate_mV_s", np.nan)
    spike_train_present = bool(m.get("spike_train_present", False))

    if stim_norm == "Ramp":
        if np.isfinite(dur_post) and dur_post < p.ramp_min_post_onset_s:
            fail.append("ramp_too_short")
        if np.isfinite(rrob) and rrob < p.ramp_flat_range_mV:
            fail.append("ramp_flat_global")
        if (np.isfinite(last_act) and np.isfinite(ratio)
                and last_act < p.ramp_dies_last_act_mV
                and ratio < p.ramp_dies_last_first_ratio):
            fail.append("ramp_dies_late")

        if p.ramp_tail_dead_enable:
            tail_std = m.get("tail_std_mV", np.nan)
            tail_mean = m.get("tail_mean_mV", np.nan)
            if (np.isfinite(tail_std) and np.isfinite(tail_mean)
                    and tail_std < p.ramp_tail_std_min_mV
                    and abs(tail_mean) < p.ramp_tail_mean_abs_max_mV):
                if spike_train_present:
                    warn.append("ramp_tail_dead_flat_with_spike_train")
                else:
                    fail.append("ramp_tail_dead_flat")

        if p.ramp_drift_enable:
            if np.isfinite(drift_rate) and abs(drift_rate) > p.ramp_drift_rate_max_mV_s:
                if spike_train_present:
                    warn.append("ramp_drift_with_spike_train")
                else:
                    fail.append("ramp_drift_too_strong")

        if p.ramp_onset_missing_enable:
            onset_idx = m.get("onset_idx", np.nan)
            if (np.isfinite(onset_idx) and int(onset_idx) == 0
                    and np.isfinite(dur_post) and dur_post >= p.ramp_onset_missing_min_dur_s
                    and np.isfinite(rrob) and rrob >= p.ramp_onset_missing_min_range_mV):
                if spike_train_present:
                    warn.append("ramp_onset_missing_suspicious_with_spike_train")
                else:
                    fail.append("ramp_onset_missing_suspicious")

    else:
        if np.isfinite(dur_post) and dur_post < p.ls_min_post_onset_s:
            fail.append("longsquare_too_short_post_onset")

    return (len(fail) == 0), "|".join(fail), "|".join(warn)


def compute_metrics_for_npz(npz_path: str, p: QCParams) -> Dict[str, Any]:
    t, v, i, meta = load_npz(npz_path)
    fs = infer_fs(t, meta)

    # Drop the zero/NaN-padded tail that MIES/NWB appends to the response so it
    # matches the full commanded stimulus-set length. Without this, windowed
    # activity is measured over padding and the ramp "dies late" rule rejects
    # sweeps that simply terminated on schedule after the cell fired.
    n_raw = len(v)
    rec_end = n_raw
    if p.trim_trailing_fill:
        rec_end = trailing_fill_start(v, fs, min_fill_ms=p.trim_fill_min_ms)
        if rec_end >= 2:
            t, v, i = t[:rec_end], v[:rec_end], i[:rec_end]
    n_fill_trimmed = int(n_raw - rec_end)

    onset = int(meta.get("onset_idx", 0) or 0)
    onset = max(0, min(onset, len(v) - 1))

    n0 = int(round((p.baseline_ms / 1000.0) * fs)) if np.isfinite(fs) and fs > 0 else 1000
    base = robust_baseline(v, n0=n0)
    v0 = v - base

    v_use = v0[onset:]
    t_use = t[onset:] - t[onset] if len(t) > onset else np.array([])

    dur_total = float(t[-1] - t[0]) if len(t) > 1 else np.nan
    dur_post = float(t_use[-1] - t_use[0]) if len(t_use) > 1 else np.nan

    rrob = robust_range_p95_p5(v_use)
    sd = safe_std(v_use)
    first_act, last_act, ratio = window_activity(v_use, k=4)

    first_med, last_med = window_medians(v_use, k=4)
    drift_mV = (last_med - first_med) if (np.isfinite(first_med) and np.isfinite(last_med)) else float("nan")
    drift_rate = drift_mV / dur_post if (np.isfinite(drift_mV) and np.isfinite(dur_post) and dur_post > 1e-9) else float("nan")

    tail_frac0, tail_std, tail_mean = tail_dropout_metrics(
        v=v_use,
        fs=fs,
        tail_s=p.ramp_tail_s,
        near0_eps_mV=p.ramp_tail_near0_eps_mV,
    )

    spk = detect_spike_evidence(
        v=v_use,
        fs=fs,
        v_thr_mV=p.spike_v_thr_mV,
        dvdt_min_mV_s=p.spike_dvdt_min_mV_s,
        refractory_ms=p.spike_refractory_ms,
        min_events=p.spike_min_events,
    )

    st = detect_spike_train_by_crossings(
        v=v_use,
        fs=fs,
        peak_thr_mV=p.spike_train_peak_thr_mV,
        reset_thr_mV=p.spike_train_reset_thr_mV,
        refractory_ms=p.spike_train_refractory_ms,
        min_spikes=p.spike_train_min_spikes,
        min_windows=p.spike_train_min_windows,
        win_s=p.spike_train_win_s,
    )

    out = dict(
        fs_hz=fs,
        onset_idx=onset,
        baseline_mV=base,
        n_fill_trimmed=n_fill_trimmed,
        dur_fill_trimmed_s=(float(n_fill_trimmed) / fs) if (n_fill_trimmed and np.isfinite(fs) and fs > 0) else 0.0,
        dur_total_s=dur_total,
        dur_post_onset_s=dur_post,
        v_range_p95_p5_mV=rrob,
        v_std_mV=sd,
        win_first_act_mV=first_act,
        win_last_act_mV=last_act,
        win_last_first_ratio=ratio,

        win_first_med_mV=first_med,
        win_last_med_mV=last_med,
        drift_mV=drift_mV,
        drift_rate_mV_s=drift_rate,
        tail_frac_near0=tail_frac0,
        tail_std_mV=tail_std,
        tail_mean_mV=tail_mean,

        spike_present=bool(spk["spike_present"]),
        spike_vmax_mV=float(spk["spike_vmax_mV"]),
        spike_n_slope_events=int(spk["spike_n_slope_events"]),
        spike_dvdt_thr_mV_s=float(spk["spike_dvdt_thr_mV_s"]),

        spike_train_present=bool(st["spike_train_present"]),
        spike_train_n_spikes=int(st["spike_train_n_spikes"]),
        spike_train_n_windows=int(st["spike_train_n_windows"]),
    )

    # Carry through some meta if present
    for k in ["specimen_id", "sweep_id", "stimulus", "kind", "cre_type", "cre_line", "rheobase_pA", "dataset_tag", "species", "crop_ok", "extract_method"]:
        if k in meta:
            out[k] = meta[k]
    return out


# -----------------------------
# Discovery helpers
# -----------------------------
def _qc_one(item: Dict[str, Any]) -> Dict[str, Any]:
    p = QCParams()
    row = dict(item)
    try:
        if not row["npz_crop_path"] or not os.path.exists(row["npz_crop_path"]):
            raise FileNotFoundError(f"missing npz_crop_path: {row['npz_crop_path']}")
        row.update(compute_metrics_for_npz(row["npz_crop_path"], p))
        ok, reason, warn = qc_decision("Ramp", row, p)
        row.update(qc_pass=bool(ok), qc_fail_reason=reason, qc_warn=warn)
    except Exception as e:  # noqa: BLE001  (recorded, the sweep fails QC)
        row.update(qc_pass=False, qc_fail_reason="load_error", qc_warn="", error=repr(e))
    return row


def main():
    from multiprocessing import Pool

    from ..paths import NPZ_DIR, RAMP_QC_CSV, ensure
    from .common import resolve_npz

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    items: List[Dict[str, Any]] = []
    for d in sorted((NPZ_DIR / "ramp").iterdir(), key=lambda q: q.name):
        idx = d / "index_npz.csv"
        if not (d.is_dir() and idx.exists()):
            continue
        for _, r in pd.read_csv(idx).iterrows():
            items.append(dict(specimen_id=r.get("specimen_id", d.name), sweep_id=r.get("sweep_id"),
                              stimulus=r.get("stimulus"),
                              npz_crop_path=resolve_npz(str(r.get("npz_crop_path", "")), d)))
    print(f"[ramp_qc] {len(items)} ramp sweeps in {NPZ_DIR / 'ramp'}", flush=True)
    t0 = time.time()
    with Pool(args.jobs) as pool:
        rows = pool.map(_qc_one, items, chunksize=16)
    df = pd.DataFrame(rows)
    ensure(RAMP_QC_CSV.parent)
    df.to_csv(RAMP_QC_CSV, index=False)
    print(f"[ramp_qc] pass {int(df.qc_pass.sum())} / {len(df)}; reasons "
          f"{df.loc[~df.qc_pass, 'qc_fail_reason'].value_counts().to_dict()}; {time.time() - t0:.0f}s -> {RAMP_QC_CSV}")


if __name__ == "__main__":
    main()
