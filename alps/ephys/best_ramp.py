#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 03: choose one representative ramp sweep per neuron.

Selection (unchanged from the analysis in the paper):
1) only sweeps that pass the ramp QC (stage 02, output/ephys/ramp_qc.csv);
2) among them, the sweep with the LOWEST current at the first spike
   ("rheobase-like"), the current being read from the .npz at the first upward
   crossing of 0 mV with dV/dt > 20 mV/ms after stimulus onset;
3) ties, and neurons where no spike is found, are resolved by a QC score
   (z-scored duration, voltage range and late activity, minus a penalty for sweeps
   that die late), then by the longer post-onset duration.

Output: output/ephys/best_ramp_sweeps_per_neuron.csv (one row per neuron), read by
stage 04 (alps.ephys.build_tables).

    python -m alps.ephys.best_ramp --jobs 16
"""

import os
import json
import argparse
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd


# -----------------------------
# Utilities
# -----------------------------
def norm_path(p: str) -> str:
    if not isinstance(p, str):
        return ""
    p = p.strip()
    if not p:
        return ""
    return os.path.normpath(os.path.abspath(p))


def parse_bool_qc_pass(x) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return bool(int(x))
    s = str(x).strip().lower()
    return s in ("true", "1", "yes", "y", "t")


def zscore_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    mu = x.mean(skipna=True)
    sd = x.std(skipna=True, ddof=0)
    if not np.isfinite(sd) or sd <= 1e-12:
        return x * 0.0
    return (x - mu) / sd


# -----------------------------
# NPZ helpers: compute ramp_level from NPZ
# -----------------------------
def load_npz(npz_path: str):
    d = np.load(npz_path, allow_pickle=True)
    t = np.asarray(d["t_s"], dtype=float)
    v = np.asarray(d["v_mV"], dtype=float)
    i = np.asarray(d["i_pA"], dtype=float) if "i_pA" in d.files else None

    meta = {}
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


def infer_fs(t: np.ndarray, meta: dict) -> float:
    if isinstance(meta, dict) and meta.get("fs_hz"):
        try:
            return float(meta["fs_hz"])
        except Exception:
            pass
    if len(t) > 2:
        dt = np.median(np.diff(t))
        if np.isfinite(dt) and dt > 0:
            return float(1.0 / dt)
    return float("nan")


def detect_first_spike_index(
    t: np.ndarray,
    v_mV: np.ndarray,
    onset_idx: int,
    *,
    v_thresh_mV: float = 0.0,
    dvdt_thresh_mV_per_ms: float = 20.0,
    refractory_ms: float = 2.0,
    fs_hz: float = float("nan"),
) -> Optional[int]:
    """
    Conservative "first spike" detector:
    - look after onset
    - require dv/dt > threshold and V crosses v_thresh (0mV default)
    Returns index of first candidate spike (near threshold crossing).
    """
    n = len(v_mV)
    if n < 5:
        return None
    onset_idx = int(max(0, min(onset_idx, n - 1)))

    if not np.isfinite(fs_hz) or fs_hz <= 0:
        fs_hz = infer_fs(t, {})
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        return None

    # dv/dt in mV/ms
    dv = np.diff(v_mV)
    dvdt = dv * (fs_hz / 1000.0)

    start = max(onset_idx + 1, 1)
    ref_samp = max(1, int(round((refractory_ms / 1000.0) * fs_hz)))

    # candidate where dvdt large and v crosses threshold upwards
    # cross at k means v[k-1] < thr and v[k] >= thr
    thr = float(v_thresh_mV)
    for k in range(start, n - 1):
        if k - 1 < 0:
            continue
        if v_mV[k - 1] < thr and v_mV[k] >= thr:
            # check dvdt around k-1
            j = k - 1
            if j < 0 or j >= len(dvdt):
                continue
            if dvdt[j] >= dvdt_thresh_mV_per_ms:
                return k

        # fallback: if spike doesn't cross 0mV (some cells), still allow very steep upstroke
        j = k - 1
        if 0 <= j < len(dvdt) and dvdt[j] >= (dvdt_thresh_mV_per_ms * 1.5):
            # require local rise for a short window
            k2 = min(n - 1, k + ref_samp)
            if np.nanmax(v_mV[k:k2]) - np.nanmin(v_mV[k-1:k2]) > 20.0:
                return k

    return None


def compute_ramp_level_from_npz(npz_path: str) -> float:
    """
    ramp_level_pA_at_first_spike = i_pA at first detected spike (post onset).
    Returns NaN if cannot compute.
    """
    try:
        t, v, i, meta = load_npz(npz_path)
    except Exception:
        return float("nan")

    if i is None or len(i) != len(v):
        return float("nan")

    onset_idx = int(meta.get("onset_idx", 0) or 0)
    onset_idx = max(0, min(onset_idx, len(v) - 1))
    fs = infer_fs(t, meta)

    k = detect_first_spike_index(
        t, v, onset_idx,
        v_thresh_mV=0.0,
        dvdt_thresh_mV_per_ms=20.0,
        refractory_ms=2.0,
        fs_hz=fs,
    )
    if k is None:
        return float("nan")

    val = float(i[k])
    return val if np.isfinite(val) else float("nan")


# -----------------------------
# QC-driven best Ramp selection
# -----------------------------
def _extract_ramp_level_from_row(row: pd.Series) -> float:
    aliases = [
        "ramp_level_pA_at_first_spike",
        "ramp_level_pA",
        "first_spike_i_pA",
        "first_spike_i_pA_at_first_spike",
    ]
    for k in aliases:
        if k in row.index:
            v = pd.to_numeric(row.get(k, np.nan), errors="coerce")
            if np.isfinite(v):
                return float(v)
    return float("nan")


def _compute_qc_score(
    df_qc_pass: pd.DataFrame,
    *,
    dies_last_act_mV: float,
    dies_ratio: float,
) -> pd.DataFrame:
    cand = df_qc_pass.copy()
    for col in ["dur_post_onset_s", "v_range_p95_p5_mV", "win_last_act_mV", "win_last_first_ratio"]:
        if col not in cand.columns:
            cand[col] = np.nan

    z_dur = zscore_series(cand["dur_post_onset_s"])
    z_rng = zscore_series(cand["v_range_p95_p5_mV"])
    z_last = zscore_series(cand["win_last_act_mV"])

    ratio = pd.to_numeric(cand["win_last_first_ratio"], errors="coerce")
    last_act = pd.to_numeric(cand["win_last_act_mV"], errors="coerce")
    dies = (np.isfinite(ratio) & np.isfinite(last_act) & (last_act < dies_last_act_mV) & (ratio < dies_ratio))
    penalty = dies.astype(float) * 3.0

    cand["__score"] = (z_dur.fillna(0.0) + z_rng.fillna(0.0) + z_last.fillna(0.0)) - penalty
    return cand


def pick_best_sweep_qc_pass_then_rheobase(
    df_qc: pd.DataFrame,
    sub_features: pd.DataFrame,
    sweep_col_features: Optional[str],
    *,
    avoid_first_if_many: bool,
    dies_last_act_mV: float,
    dies_ratio: float,
    pick_mode: str,  # "rheobase" or "qc_score"
    npz_fallback: bool,
) -> Tuple[Optional[pd.Series], pd.DataFrame]:
    if "qc_pass" not in df_qc.columns:
        return None, df_qc.iloc[0:0].copy()

    df = df_qc.copy()
    df["qc_pass_bool"] = df["qc_pass"].apply(parse_bool_qc_pass)
    cand = df[df["qc_pass_bool"]].copy()
    if cand.empty:
        return None, cand

    if avoid_first_if_many and len(cand) >= 3:
        cand = cand.iloc[1:].copy()

    if "npz_crop_path" not in cand.columns:
        cand["npz_crop_path"] = ""
    cand["__qc_npz_norm"] = cand["npz_crop_path"].astype(str).map(norm_path)

    sub = sub_features.copy()
    if "npz_path" in sub.columns:
        sub["__feat_npz_norm"] = sub["npz_path"].astype(str).map(norm_path)
    else:
        sub["__feat_npz_norm"] = ""

    ramp_levels = []
    ramp_sources = []  # "qc" / "features" / "npz" / ""
    matched_ok = []

    for rr in cand.itertuples(index=False):
        r = pd.Series(rr._asdict())

        # 1) from QC row
        rl = _extract_ramp_level_from_row(r)
        source = "qc" if np.isfinite(rl) else ""

        # match to features row
        mrow = None
        qc_npz = norm_path(str(r.get("npz_crop_path", "")))
        if qc_npz and "__feat_npz_norm" in sub.columns:
            m = sub[sub["__feat_npz_norm"] == qc_npz]
            if not m.empty:
                mrow = m.iloc[0]

        if mrow is None and sweep_col_features and ("sweep_id" in cand.columns):
            qc_sweep = str(r.get("sweep_id", "")).strip()
            if qc_sweep:
                m2 = sub[sub[sweep_col_features].astype(str) == qc_sweep]
                if not m2.empty:
                    mrow = m2.iloc[0]

        if (not np.isfinite(rl)) and (mrow is not None):
            rl2 = _extract_ramp_level_from_row(mrow)
            if np.isfinite(rl2):
                rl = rl2
                source = "features"

        # 3) fallback: compute from npz
        if (not np.isfinite(rl)) and npz_fallback:
            # prefer qc crop npz, else feature npz
            npz_try = qc_npz
            if (not npz_try) and (mrow is not None) and ("npz_path" in mrow.index):
                npz_try = norm_path(str(mrow.get("npz_path", "")))
            if npz_try and os.path.exists(npz_try):
                rl3 = compute_ramp_level_from_npz(npz_try)
                if np.isfinite(rl3):
                    rl = rl3
                    source = "npz"

        ramp_levels.append(float(rl) if np.isfinite(rl) else np.nan)
        ramp_sources.append(source)
        matched_ok.append(bool(mrow is not None))

    cand["__ramp_level_pA"] = ramp_levels
    cand["__ramp_level_source"] = ramp_sources
    cand["__matched_to_features"] = matched_ok

    # always compute qc score (tie-break/fallback)
    cand = _compute_qc_score(cand, dies_last_act_mV=dies_last_act_mV, dies_ratio=dies_ratio)

    pick_mode = (pick_mode or "rheobase").lower()
    if pick_mode == "qc_score":
        cand_sorted = cand.sort_values(
            by=["__score", "dur_post_onset_s", "v_range_p95_p5_mV"],
            ascending=[False, False, False],
            kind="mergesort",
        )
        return cand_sorted.iloc[0], cand_sorted

    finite = cand[np.isfinite(pd.to_numeric(cand["__ramp_level_pA"], errors="coerce"))].copy()
    if not finite.empty:
        finite_sorted = finite.sort_values(
            by=["__ramp_level_pA", "__score", "dur_post_onset_s"],
            ascending=[True, False, False],
            kind="mergesort",
        )
        cand_sorted = pd.concat([finite_sorted, cand[~cand.index.isin(finite_sorted.index)]], axis=0)
        return finite_sorted.iloc[0], cand_sorted

    # fallback: qc_score
    cand_sorted = cand.sort_values(
        by=["__score", "dur_post_onset_s", "v_range_p95_p5_mV"],
        ascending=[False, False, False],
        kind="mergesort",
    )
    return cand_sorted.iloc[0], cand_sorted


# -----------------------------
# Main
# -----------------------------

def _pick_one(group: pd.DataFrame) -> Optional[dict]:
    best, _ = pick_best_sweep_qc_pass_then_rheobase(
        group.reset_index(drop=True), pd.DataFrame({"npz_path": []}), None,
        avoid_first_if_many=False, dies_last_act_mV=2.0, dies_ratio=0.30,
        pick_mode="rheobase", npz_fallback=True)
    if best is None:
        return None
    npz = norm_path(str(best.get("npz_crop_path", "")))
    level = pd.to_numeric(best.get("__ramp_level_pA"), errors="coerce")
    return {
        "specimen_id": int(best["specimen_id"]),
        "npz_crop_path_qc": npz,
        "npz_used_for_clustering": npz,
        "sweep_id": str(best.get("sweep_id", "")),
        "qc_pass": best.get("qc_pass", ""),
        "qc_fail_reason": best.get("qc_fail_reason", ""),
        "dur_post_onset_s": best.get("dur_post_onset_s", np.nan),
        "v_range_p95_p5_mV": best.get("v_range_p95_p5_mV", np.nan),
        "win_last_act_mV": best.get("win_last_act_mV", np.nan),
        "win_last_first_ratio": best.get("win_last_first_ratio", np.nan),
        "score": float(best.get("__score", np.nan)),
        "picked_mode": "rheobase",
        "ramp_level_pA_at_first_spike_used": float(level) if np.isfinite(level) else np.nan,
        "ramp_level_source": best.get("__ramp_level_source", "") or "",
    }


def main():
    from multiprocessing import Pool

    from ..paths import BEST_RAMP_CSV, RAMP_QC_CSV, ensure

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    qc = pd.read_csv(RAMP_QC_CSV)
    groups = [g for _, g in qc.groupby("specimen_id", sort=True) if g["qc_pass"].map(parse_bool_qc_pass).any()]
    print(f"[best_ramp] {qc.specimen_id.nunique()} neurons with ramp sweeps, {len(groups)} with >= 1 QC-pass sweep",
          flush=True)
    with Pool(args.jobs) as pool:
        rows = [r for r in pool.map(_pick_one, groups, chunksize=8) if r is not None]
    df = pd.DataFrame(rows)
    ensure(BEST_RAMP_CSV.parent)
    df.to_csv(BEST_RAMP_CSV, index=False)
    print(f"[best_ramp] {len(df)} neurons; current source {df.ramp_level_source.value_counts(dropna=False).to_dict()}"
          f" -> {BEST_RAMP_CSV}")


if __name__ == "__main__":
    main()
