#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 01: extract per-sweep .npz crops from the NWB (icephys) files.

    python -m alps.ephys.nwb_to_npz --in_root data/dandi/000020/0.210913.1639/sub-XXXX --skip_existing

(workflow/01_nwb_to_npz.sh runs it over every subject folder in parallel.)

Robust sweep extraction cascade:
  1) nwb.sweep_table using unit/type-based V/I pick (new, strict-ish)
  2) nwb.sweep_table using legacy name/description heuristics (old, permissive)
  3) nwb.intracellular_recordings (NWB2 intracellular ephys table)
  4) fallback: scan acquisition+stimulus, group by sweep_number

Outputs:
  <out_root>/<species>/<group>/<specimen_id>/      (out_root: output/npz, or $ALPS_NPZ)
    - sweep_XXXX_crop.npz
    - sweep_XXXX_full.npz (optional)
    - index_npz.csv
    - _debug/*.png (optional)

Notes:
- Uses conversion fields to scale to SI, then outputs i_pA and v_mV.
- Crop is based on detecting stim window from current trace (robust MAD threshold).
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

from ..paths import DANDISET, DANDISET_VERSION, NPZ_ROOT

# Debug plotting is optional (only used if --debug)
import matplotlib

matplotlib.use("Agg")  # safe on headless
import matplotlib.pyplot as plt


# ----------------------------
# Helpers
# ----------------------------
def safe_get(obj, attr: str, default=None):
    try:
        return getattr(obj, attr)
    except Exception:
        return default


def extract_ids_from_path(nwb_relpath: str) -> Dict[str, Optional[str]]:
    out = {"sub_id": None, "ses_id": None}
    m = re.search(r"sub-(\d+)", nwb_relpath)
    if m:
        out["sub_id"] = m.group(1)
    m = re.search(r"ses-(\d+)", nwb_relpath)
    if m:
        out["ses_id"] = m.group(1)
    return out


def is_stimulus_series(ts) -> bool:
    """
    Best-effort: StimulusSeries classes usually contain 'Stimulus' in class name.
    """
    if ts is None:
        return False
    cls = ts.__class__.__name__.lower()
    if "stimulus" in cls:
        return True
    nm = str(safe_get(ts, "name", "") or "").lower()
    return ("stimulus" in nm) or nm.endswith("_stim") or ("command" in nm)


def ts_unit_lower(ts) -> str:
    return str(safe_get(ts, "unit", "") or "").strip().lower()


def ts_rate(ts) -> float:
    r = safe_get(ts, "rate", np.nan)
    try:
        r = float(r)
    except Exception:
        r = np.nan
    return r


def get_ts_data_si(ts) -> Tuple[np.ndarray, float]:
    """
    Return (data, fs_hz). `data` is raw data scaled by conversion to SI units (as per NWB).
    """
    data = np.asarray(ts.data[:], dtype=float)
    conv = float(safe_get(ts, "conversion", 1.0) or 1.0)
    data_si = data * conv
    fs = ts_rate(ts)
    return data_si, fs


def unit_kind(u: str) -> str:
    """
    Classify unit string as current ('i'), voltage ('v'), or ''.
    Handles common variations (A/ampere/pA/nA/uA/mA and V/volt/mV/uV).
    """
    u = (u or "").strip().lower()
    u = u.replace("μ", "u")
    # current
    if any(tok in u for tok in ["ampere", "amp", " pa", "pa", "na", "ua", "ma", " a"]):
        # avoid false positives where 'a' appears in words; the above is still permissive.
        # but most NWB unit strings are short, so this is OK.
        return "i"
    # voltage
    if any(tok in u for tok in ["volt", " mv", "mv", "uv", " v"]):
        return "v"
    return ""


def pick_vi_timeseries_for_sweep(series_list: List[Any]) -> Tuple[Optional[Any], Optional[Any], Dict[str, Any]]:
    """
    Select which timeseries to use for:
      - current (I): prefer StimulusSeries with current-like units, else non-stim current-like
      - voltage (V): prefer non-stim voltage-like units, else stim voltage-like

    Returns (i_ts, v_ts, info_dict).
    """
    if not series_list:
        return None, None, {}

    i_stim, i_resp, v_resp, v_stim = [], [], [], []
    for ts in series_list:
        u = ts_unit_lower(ts)
        kind = unit_kind(u)
        stim = is_stimulus_series(ts)
        if kind == "i":
            (i_stim if stim else i_resp).append(ts)
        elif kind == "v":
            (v_stim if stim else v_resp).append(ts)

    i_ts = i_stim[0] if i_stim else (i_resp[0] if i_resp else None)
    v_ts = v_resp[0] if v_resp else (v_stim[0] if v_stim else None)

    if i_ts is not None and v_ts is not None and i_ts is v_ts:
        if len(v_resp) > 1:
            v_ts = v_resp[1]
        elif len(v_stim) > 1:
            v_ts = v_stim[1]

    info = {
        "picked_i_is_stimulus": bool(is_stimulus_series(i_ts)) if i_ts is not None else None,
        "picked_v_is_stimulus": bool(is_stimulus_series(v_ts)) if v_ts is not None else None,
        "picked_i_unit": ts_unit_lower(i_ts) if i_ts is not None else "",
        "picked_v_unit": ts_unit_lower(v_ts) if v_ts is not None else "",
        "picked_i_name": str(safe_get(i_ts, "name", "") or "") if i_ts is not None else "",
        "picked_v_name": str(safe_get(v_ts, "name", "") or "") if v_ts is not None else "",
        "picked_i_class": i_ts.__class__.__name__ if i_ts is not None else "",
        "picked_v_class": v_ts.__class__.__name__ if v_ts is not None else "",
    }
    return i_ts, v_ts, info


# ----------------------------
# Detection / cropping
# ----------------------------
def detect_onset_idx_from_current(
    i_pA: np.ndarray,
    fs: float,
    baseline_ms: float = 20.0,
    thr_mad_mult: float = 8.0,
    min_ms: float = 2.0,
) -> int:
    i = np.asarray(i_pA, dtype=float)
    n = len(i)
    if n < 10 or not np.isfinite(fs) or fs <= 0:
        return 0

    n0 = int((baseline_ms / 1000.0) * fs)
    n0 = max(10, min(n0, max(10, n // 5)))

    base = np.median(i[:n0])
    dev = i - base
    mad = np.median(np.abs(dev[:n0] - np.median(dev[:n0]))) + 1e-12
    thr = max(thr_mad_mult * mad, 1.0)

    mask = np.abs(dev) > thr
    idx = np.where(mask)[0]
    if idx.size == 0:
        return 0

    min_len = max(1, int((min_ms / 1000.0) * fs))
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    runs = [r for r in runs if len(r) >= min_len]
    if not runs:
        return int(idx[0])
    return int(runs[0][0])


def detect_stim_window_from_current(
    i_pA: np.ndarray,
    fs: float,
    baseline_ms: float = 50.0,
    thr_mad_mult: float = 8.0,
    min_ms: float = 20.0,
) -> Tuple[Optional[int], Optional[int]]:
    i = np.asarray(i_pA, dtype=float)
    n = len(i)
    if n < 10 or not np.isfinite(fs) or fs <= 0:
        return None, None

    n0 = max(10, int((baseline_ms / 1000.0) * fs))
    n0 = min(n0, n // 5) if n // 5 >= 10 else min(n0, n)

    base = np.median(i[:n0])
    dev = i - base

    mad = np.median(np.abs(dev[:n0] - np.median(dev[:n0]))) + 1e-12
    thr = max(thr_mad_mult * mad, 1.0)

    mask = np.abs(dev) > thr
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None, None

    min_len = max(1, int((min_ms / 1000.0) * fs))
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    runs = [r for r in runs if len(r) >= min_len]
    if not runs:
        return int(idx[0]), int(idx[-1])

    r = max(runs, key=len)
    return int(r[0]), int(r[-1])


def crop_around_window(
    t_s: np.ndarray,
    v_mV: np.ndarray,
    i_pA: np.ndarray,
    onset_idx: int,
    offset_idx: int,
    pad_frac: float = 0.10,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[int], Optional[int], Optional[int]]:
    t = np.asarray(t_s, float)
    v = np.asarray(v_mV, float)
    i = np.asarray(i_pA, float)
    n = min(len(t), len(v), len(i))
    if n < 2:
        return None, None, None, None, None, None

    onset_idx = int(max(0, min(onset_idx, n - 1)))
    offset_idx = int(max(0, min(offset_idx, n - 1)))
    if offset_idx <= onset_idx:
        return None, None, None, None, None, None

    t_start = t[onset_idx]
    t_end = t[offset_idx]
    dur = max(0.0, float(t_end - t_start))
    pad = dur * float(pad_frac)

    t0 = t_start - pad
    t1 = t_end + pad

    s = int(np.searchsorted(t, t0, side="left"))
    e = int(np.searchsorted(t, t1, side="right")) - 1
    s = max(0, s)
    e = min(n - 1, e)
    if e <= s:
        return None, None, None, None, None, None

    t_cut = t[s : e + 1] - t[s]  # re-zero to crop start
    v_cut = v[s : e + 1]
    i_cut = i[s : e + 1]
    onset_in_crop = onset_idx - s

    return t_cut, v_cut, i_cut, int(s), int(e), int(onset_in_crop)


# ----------------------------
# Sweep extraction (4 methods)
# ----------------------------
def sweeps_from_sweep_table_unit_type(nwb) -> List[Dict[str, Any]]:
    st = safe_get(nwb, "sweep_table", None)
    if st is None:
        return []

    try:
        df = st.to_dataframe()
    except Exception:
        return []

    items: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        series_cell = row.get("series", None)
        if series_cell is None:
            continue
        try:
            ts = series_cell[0]   # IMPORTANT: same as legacy; one TS per row
        except Exception:
            continue

        try:
            sweep_number = int(getattr(ts, "sweep_number", idx))
        except Exception:
            sweep_number = int(idx)

        items.append(
            dict(
                idx=int(idx),
                sweep_number=sweep_number,
                ts=ts,
                name=str(safe_get(ts, "name", "") or ""),
                unit=ts_unit_lower(ts),
                cls=ts.__class__.__name__,
            )
        )

    # group by sweep_number
    by_sw: Dict[int, List[Dict[str, Any]]] = {}
    for it in items:
        by_sw.setdefault(it["sweep_number"], []).append(it)

    def score_current(it):
        u = (it["unit"] or "").strip().lower()
        cls = (it["cls"] or "").lower()
        s = 0
        if "stimulus" in cls:
            s += 3
        if unit_kind(u) == "i":
            s += 3
        return s

    def score_voltage(it):
        u = (it["unit"] or "").strip().lower()
        cls = (it["cls"] or "").lower()
        s = 0
        if "stimulus" not in cls:
            s += 1
        if unit_kind(u) == "v":
            s += 3
        return s

    out: List[Dict[str, Any]] = []
    for sw, group in sorted(by_sw.items()):
        if not group:
            continue

        stim_it = max(group, key=score_current)   # pick current stimulus
        resp_it = max(group, key=score_voltage)   # pick voltage response

        i_ts = stim_it["ts"]
        v_ts = resp_it["ts"]

        # sanity: avoid same object
        if i_ts is v_ts:
            continue

        # Extract data SI
        try:
            i_si, fs_i = get_ts_data_si(i_ts)  # amperes
            v_si, fs_v = get_ts_data_si(v_ts)  # volts
        except Exception:
            continue

        fs = fs_v if np.isfinite(fs_v) and fs_v > 0 else fs_i
        fs = float(fs) if np.isfinite(fs) and fs > 0 else np.nan

        n = min(len(i_si), len(v_si))
        if n <= 1:
            continue
        i_si = i_si[:n]
        v_si = v_si[:n]

        t_s = np.arange(n, dtype=float) / fs if np.isfinite(fs) and fs > 0 else np.arange(n, dtype=float)

        stim_descr = str(safe_get(i_ts, "stimulus_description", "") or "").strip()
        stim_name = str(safe_get(i_ts, "name", "") or "").strip()

        out.append(
            dict(
                sweep_id=int(sw),
                stim_name=stim_name,
                stim_descr=stim_descr,
                fs_hz=fs,
                t_s=t_s,
                i_pA=i_si * 1e12,
                v_mV=v_si * 1e3,
                pick_info={
                    "i_name": stim_it["name"],
                    "v_name": resp_it["name"],
                    "i_unit": stim_it["unit"],
                    "v_unit": resp_it["unit"],
                    "i_class": stim_it["cls"],
                    "v_class": resp_it["cls"],
                },
                extract_method="sweep_table_unit_type_rowwise",
            )
        )

    return out

def sweeps_from_sweep_table_legacy_pairs(nwb) -> List[Dict[str, Any]]:
    """
    Method 2 (legacy): Uses naming/stimulus_description heuristics within sweep_table.
    Very permissive; often works when units are nonstandard.
    """
    st = safe_get(nwb, "sweep_table", None)
    if st is None:
        return []

    try:
        df = st.to_dataframe()
    except Exception:
        return []

    items: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        series_cell = row.get("series", None)
        if series_cell is None:
            continue
        try:
            ts = series_cell[0]
        except Exception:
            continue

        items.append(
            dict(
                idx=int(idx),
                sweep_number=int(getattr(ts, "sweep_number", idx)),
                name=str(safe_get(ts, "name", "") or ""),
                stimulus_description=str(safe_get(ts, "stimulus_description", "") or ""),
                ts=ts,
            )
        )

    by_sw: Dict[int, List[Dict[str, Any]]] = {}
    for it in items:
        by_sw.setdefault(it["sweep_number"], []).append(it)

    def stim_score(it):
        score = 0
        if it["stimulus_description"]:
            score += 2
        nm = it["name"].lower()
        if "stimulus" in nm:
            score += 2
        if "stim" in nm:
            score += 1
        return score

    def resp_score(it):
        score = 0
        if not it["stimulus_description"]:
            score += 1
        nm = it["name"].lower()
        if "series" in nm:
            score += 1
        if "response" in nm:
            score += 1
        return score

    out: List[Dict[str, Any]] = []
    for sw, group in sorted(by_sw.items()):
        if not group:
            continue

        stim = max(group, key=stim_score)
        resp = max(group, key=resp_score)

        try:
            i_raw = np.asarray(stim["ts"].data[:], dtype=float)
            v_raw = np.asarray(resp["ts"].data[:], dtype=float)
            fs = float(getattr(resp["ts"], "rate", np.nan))
        except Exception:
            continue

        n = min(len(i_raw), len(v_raw))
        if n <= 1:
            continue
        i_raw = i_raw[:n]
        v_raw = v_raw[:n]

        i_conv = float(getattr(stim["ts"], "conversion", 1.0) or 1.0)
        v_conv = float(getattr(resp["ts"], "conversion", 1.0) or 1.0)

        i_pA = i_raw * i_conv * 1e12
        v_mV = v_raw * v_conv * 1e3

        t_s = np.arange(n, dtype=float) / fs if np.isfinite(fs) and fs > 0 else np.arange(n, dtype=float)

        stim_descr = (stim["stimulus_description"] or "").strip()
        stim_name = (stim["name"] or "").strip()

        out.append(
            dict(
                sweep_id=int(sw),
                stim_name=stim_name,
                stim_descr=stim_descr,
                fs_hz=float(fs) if np.isfinite(fs) else np.nan,
                t_s=t_s,
                i_pA=i_pA,
                v_mV=v_mV,
                pick_info={"legacy": True},
                extract_method="sweep_table_legacy_pairs",
            )
        )

    return out


def sweeps_from_intracellular_recordings(nwb) -> List[Dict[str, Any]]:
    """
    Method 3: NWB2 intracellular ephys table.
    Tries to pull timeseries references from common columns and pick I/V.
    """
    tbl = safe_get(nwb, "intracellular_recordings", None)
    if tbl is None:
        return []

    try:
        df = tbl.to_dataframe()
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        candidates: List[Any] = []
        for key in ["stimulus", "response", "stimulus_series", "response_series", "series"]:
            val = row.get(key, None)
            if val is None:
                continue
            try:
                candidates.extend(list(val))
            except Exception:
                candidates.append(val)

        series_list = [ts for ts in candidates if ts is not None and safe_get(ts, "data", None) is not None]
        if not series_list:
            continue

        sweep_number = None
        for ts in series_list:
            sn = safe_get(ts, "sweep_number", None)
            if sn is not None:
                try:
                    sweep_number = int(sn)
                    break
                except Exception:
                    pass
        if sweep_number is None:
            sweep_number = int(idx)

        i_ts, v_ts, pick_info = pick_vi_timeseries_for_sweep(series_list)
        if i_ts is None or v_ts is None:
            continue

        stim_descr = str(safe_get(i_ts, "stimulus_description", "") or "").strip()
        if not stim_descr:
            stim_descr = str(safe_get(v_ts, "stimulus_description", "") or "").strip()
        stim_name = str(safe_get(i_ts, "name", "") or "").strip()

        i_si, fs_i = get_ts_data_si(i_ts)
        v_si, fs_v = get_ts_data_si(v_ts)

        fs = fs_v if np.isfinite(fs_v) and fs_v > 0 else fs_i
        fs = float(fs) if np.isfinite(fs) and fs > 0 else np.nan

        n = min(len(i_si), len(v_si))
        if n <= 1:
            continue
        i_si = i_si[:n]
        v_si = v_si[:n]

        t_s = np.arange(n, dtype=float) / fs if np.isfinite(fs) and fs > 0 else np.arange(n, dtype=float)

        out.append(
            dict(
                sweep_id=int(sweep_number),
                stim_name=stim_name,
                stim_descr=stim_descr,
                fs_hz=fs,
                t_s=t_s,
                i_pA=i_si * 1e12,
                v_mV=v_si * 1e3,
                pick_info=pick_info,
                extract_method="intracellular_recordings",
            )
        )

    return out


def sweeps_from_sweep_number_fallback(nwb) -> List[Dict[str, Any]]:
    """
    Method 4: scan nwb.acquisition + nwb.stimulus, group TimeSeries by sweep_number.
    """
    series_all: List[Any] = []
    try:
        series_all.extend(list(nwb.acquisition.values()))
    except Exception:
        pass
    try:
        series_all.extend(list(nwb.stimulus.values()))
    except Exception:
        pass

    series_all = [ts for ts in series_all if ts is not None and safe_get(ts, "data", None) is not None]

    by_sweep: Dict[int, List[Any]] = {}
    for ts in series_all:
        sn = safe_get(ts, "sweep_number", None)
        if sn is None:
            continue
        try:
            sn_int = int(sn)
        except Exception:
            continue
        by_sweep.setdefault(sn_int, []).append(ts)

    out: List[Dict[str, Any]] = []
    for sweep_number, series_list in sorted(by_sweep.items()):
        i_ts, v_ts, pick_info = pick_vi_timeseries_for_sweep(series_list)
        if i_ts is None or v_ts is None:
            continue

        stim_descr = str(safe_get(i_ts, "stimulus_description", "") or "").strip()
        if not stim_descr:
            stim_descr = str(safe_get(v_ts, "stimulus_description", "") or "").strip()
        stim_name = str(safe_get(i_ts, "name", "") or "").strip()

        i_si, fs_i = get_ts_data_si(i_ts)
        v_si, fs_v = get_ts_data_si(v_ts)

        fs = fs_v if np.isfinite(fs_v) and fs_v > 0 else fs_i
        fs = float(fs) if np.isfinite(fs) and fs > 0 else np.nan

        n = min(len(i_si), len(v_si))
        if n <= 1:
            continue
        i_si = i_si[:n]
        v_si = v_si[:n]

        t_s = np.arange(n, dtype=float) / fs if np.isfinite(fs) and fs > 0 else np.arange(n, dtype=float)

        out.append(
            dict(
                sweep_id=int(sweep_number),
                stim_name=stim_name,
                stim_descr=stim_descr,
                fs_hz=fs,
                t_s=t_s,
                i_pA=i_si * 1e12,
                v_mV=v_si * 1e3,
                pick_info=pick_info,
                extract_method="sweep_number_fallback",
            )
        )

    return out


def extract_sweeps_any(nwb) -> Tuple[List[Dict[str, Any]], str]:
    """
    Returns (sweeps, method_used). method_used is informative.
    """
    sweeps = sweeps_from_sweep_table_unit_type(nwb)
    if sweeps:
        return sweeps, "sweep_table_unit_type"

    sweeps = sweeps_from_sweep_table_legacy_pairs(nwb)
    if sweeps:
        return sweeps, "sweep_table_legacy_pairs"

    sweeps = sweeps_from_intracellular_recordings(nwb)
    if sweeps:
        return sweeps, "intracellular_recordings"

    sweeps = sweeps_from_sweep_number_fallback(nwb)
    if sweeps:
        return sweeps, "sweep_number_fallback"

    return [], "none"


# ----------------------------
# Metadata / grouping
# ----------------------------
def pick_specimen_id(ids_from_path: Dict[str, Optional[str]], nwb) -> str:
    ses = ids_from_path.get("ses_id")
    if ses:
        return str(ses)

    sess = str(safe_get(nwb, "session_id", "") or "").strip()
    if sess:
        return sess

    subject = safe_get(nwb, "subject", None)
    subj_id = str(safe_get(subject, "subject_id", "") or "").strip()
    if subj_id:
        return subj_id

    sub = ids_from_path.get("sub_id")
    if sub:
        return str(sub)

    return "unknown_specimen"


_IPFX_RAMP_ONTOLOGY = None  # lazy-loaded, module-level cache


def _load_ipfx_ramp_ontology():
    """
    Best-effort load of IPFX's bundled Allen stimulus ontology, cached after first call.
    Returns None if ipfx is unavailable (ontology-based classification is then skipped and
    the substring fallback below is used instead).
    """
    global _IPFX_RAMP_ONTOLOGY
    if _IPFX_RAMP_ONTOLOGY is not None:
        return _IPFX_RAMP_ONTOLOGY
    try:
        from ipfx.stimulus import StimulusOntology
        with open(StimulusOntology.DEFAULT_STIMULUS_ONTOLOGY_FILE) as f:
            _IPFX_RAMP_ONTOLOGY = StimulusOntology(json.load(f))
    except Exception:
        _IPFX_RAMP_ONTOLOGY = False  # sentinel: tried and failed, don't retry
    return _IPFX_RAMP_ONTOLOGY


def stim_to_group(stimulus: str) -> str:
    """
    Classify a raw NWB stimulus_description into "ramp" or "other".

    Verified bug (2026-10-06): a plain substring check for "ramp" misses the Allen
    Institute's older stimulus-naming convention used across a large share of the
    Patch-seq mouse cohort (e.g. "C1RP25PR1S141203_DA_0"), whose Allen stimulus
    ontology name IS "Ramp" ("RP" = Ramp in this naming scheme) but which contains no
    "ramp" substring. In a random sample of 25 real specimens from DANDI 000020, 20/25
    (80%) used this older convention and were entirely excluded from every ramp-only
    downstream stage (whole-signal dynamics, PatchSeq first-spike) with no error or
    warning.

    Primary path: look the bare code up in IPFX's bundled Allen ontology (the same
    ontology IPFX itself uses for spike-feature extraction) and check its canonical
    name. Falls back to the original substring check if ipfx is unavailable or the
    code is not in the ontology, so behaviour never regresses below the old baseline.
    """
    s = stimulus or ""
    onto = _load_ipfx_ramp_ontology()
    if onto:
        # NWB stores the bare Allen code with a trailing DA/AD-channel suffix, e.g.
        # "C1RP25PR1S141203_DA_0" or "X7Ramp_AD_1" -> strip it before ontology lookup.
        code = re.sub(r"_[A-Z]{2}_\d+$", "", s)
        try:
            stim = onto.find_one(code, tag_type="code")
            if stim.has_tag("Ramp", tag_type="name"):
                return "ramp"
        except Exception:
            pass
    return "ramp" if "ramp" in s.lower() else "other"


def infer_species_from_path_or_arg(in_root: Path, species_arg: Optional[str]) -> str:
    if species_arg in ("mouse", "human"):
        return species_arg
    s = str(in_root).lower()
    if "mouse" in s:
        return "mouse"
    if "human" in s:
        return "human"
    raise SystemExit("Cannot infer species. Pass --species mouse|human.")


# ----------------------------
# Debug plotting
# ----------------------------
def maybe_write_debug_plot(
    out_png: Path,
    t_full_s: np.ndarray,
    i_full: np.ndarray,
    v_full: np.ndarray,
    fs_hz: float,
    stim: str,
    sweep_id: int,
    win_on: Optional[int],
    win_off: Optional[int],
    crop_s: Optional[int],
    crop_e: Optional[int],
):
    """
    Saves a PNG with v(t) and i(t) with x-axis in milliseconds.
    Vertical markers: stim window onset/offset + crop start/end.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    t_ms = np.asarray(t_full_s, float) * 1000.0

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
    ax[0].plot(t_ms, v_full, linewidth=0.8)
    ax[1].plot(t_ms, i_full, linewidth=0.8)

    ax[0].set_ylabel("V (mV)")
    ax[1].set_ylabel("I (pA)")
    ax[1].set_xlabel("time (ms)")

    title = f"sweep {sweep_id:04d} | fs={fs_hz:.1f} Hz | stim='{stim}'"
    fig.suptitle(title)

    def vline_at_idx(ix: Optional[int], label: str, alpha: float):
        if ix is None:
            return
        x = t_ms[int(ix)]
        for axi in ax:
            axi.axvline(x, linestyle="--", linewidth=1.0, alpha=0.8)
        ax[0].text(
            x,
            0.98,
            label,
            transform=ax[0].get_xaxis_transform(),
            rotation=90,
            va="top",
            ha="right",
            alpha=alpha,
        )

    vline_at_idx(win_on, "win_on", 0.8)
    vline_at_idx(win_off, "win_off", 0.8)
    vline_at_idx(crop_s, "crop_s", 0.6)
    vline_at_idx(crop_e, "crop_e", 0.6)

    for axi in ax:
        axi.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", required=True, help="Root folder containing NWB files (will scan recursively).")
    ap.add_argument("--out_root", default=str(NPZ_ROOT), help=f"Output root (default: {NPZ_ROOT})")
    ap.add_argument("--dataset_tag", default=f"{DANDISET}_{DANDISET_VERSION}", help="Tag stored in the index")
    ap.add_argument(
        "--species",
        default="mouse",
        choices=["mouse", "human"],
        help="Top-level folder under patchseq_dataset (mouse/human). If omitted, tries to infer from path.",
    )

    ap.add_argument("--pattern", default="*icephys*.nwb", help="Glob pattern for NWB files (default: *icephys*.nwb)")
    ap.add_argument("--save_full", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")

    # crop params
    ap.add_argument("--pad_frac", type=float, default=0.10)
    ap.add_argument("--baseline_ms", type=float, default=50.0)
    ap.add_argument("--thr_mad_mult", type=float, default=8.0)
    ap.add_argument("--min_stim_ms", type=float, default=20.0)

    # debug
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--debug_max_per_specimen", type=int, default=3)

    ap.add_argument("--verbose_methods", action="store_true", help="Print which extraction method was used per file.")

    args = ap.parse_args()

    in_root = Path(args.in_root)
    species = infer_species_from_path_or_arg(in_root, args.species)

    out_base = Path(args.out_root) / species
    out_base.mkdir(parents=True, exist_ok=True)

    nwb_files = sorted(in_root.rglob(args.pattern))
    if not nwb_files:
        raise SystemExit(f"No NWB found under {in_root} matching pattern {args.pattern}")

    per_group_spec_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    debug_counts: Dict[str, Dict[str, int]] = {}

    for f in nwb_files:
        rel = str(f.relative_to(in_root))
        ids = extract_ids_from_path(rel)

        with NWBHDF5IO(str(f), "r", load_namespaces=True) as io:
            nwb = io.read()

            specimen_id = pick_specimen_id(ids, nwb)
            nwb_identifier = str(safe_get(nwb, "identifier", "") or "")
            nwb_session_id = str(safe_get(nwb, "session_id", "") or "")
            subject = safe_get(nwb, "subject", None)
            subject_id = str(safe_get(subject, "subject_id", "") or "")

            sweeps, method_used = extract_sweeps_any(nwb)

        if args.verbose_methods:
            print(f"[METHOD] {f.name}: {method_used} (sweeps={len(sweeps)})")

        if not sweeps:
            group = "other"
            specimen_dir = out_base / group / str(specimen_id)
            specimen_dir.mkdir(parents=True, exist_ok=True)

            per_group_spec_rows.setdefault(group, {}).setdefault(str(specimen_id), []).append(
                {
                    "specimen_id": str(specimen_id),
                    "stimulus": "",
                    "sweep_id": "",
                    "fs_hz": np.nan,
                    "onset_idx_crop": "",
                    "npz_crop_path": "",
                    "npz_full_path": "",
                    "dataset_tag": args.dataset_tag,
                    "species": species,
                    "nwb_path": str(f),
                    "nwb_relpath": rel,
                    "nwb_identifier": nwb_identifier,
                    "nwb_session_id": nwb_session_id,
                    "subject_id": subject_id,
                    "sub_id": ids.get("sub_id") or "",
                    "ses_id": ids.get("ses_id") or "",
                    "error": f"No sweeps extracted (method_used={method_used})",
                }
            )
            continue

        for sw in sweeps:
            sweep_id = int(sw["sweep_id"])
            fs_hz = float(sw["fs_hz"]) if np.isfinite(sw["fs_hz"]) else np.nan

            stim = (sw.get("stim_descr") or "").strip() or (sw.get("stim_name") or "").strip()
            group = stim_to_group(stim)

            specimen_dir = out_base / group / str(specimen_id)
            specimen_dir.mkdir(parents=True, exist_ok=True)

            crop_path = specimen_dir / f"sweep_{sweep_id:04d}_crop.npz"
            full_path = specimen_dir / f"sweep_{sweep_id:04d}_full.npz"

            if args.skip_existing and crop_path.exists() and (not args.save_full or full_path.exists()):
                onset_idx_prev = (
                    detect_onset_idx_from_current(
                        sw["i_pA"],
                        fs_hz,
                        baseline_ms=20.0,
                        thr_mad_mult=args.thr_mad_mult,
                        min_ms=2.0,
                    )
                    if np.isfinite(fs_hz)
                    else 0
                )
                per_group_spec_rows.setdefault(group, {}).setdefault(str(specimen_id), []).append(
                    {
                        "specimen_id": str(specimen_id),
                        "stimulus": stim,
                        "sweep_id": sweep_id,
                        "fs_hz": fs_hz,
                        "onset_idx_crop": int(onset_idx_prev),
                        "npz_crop_path": str(crop_path),
                        "npz_full_path": str(full_path) if args.save_full else "",
                        "dataset_tag": args.dataset_tag,
                        "species": species,
                        "nwb_path": str(f),
                        "nwb_relpath": rel,
                        "nwb_identifier": nwb_identifier,
                        "nwb_session_id": nwb_session_id,
                        "subject_id": subject_id,
                        "sub_id": ids.get("sub_id") or "",
                        "ses_id": ids.get("ses_id") or "",
                        "error": "",
                    }
                )
                continue

            t_full = np.asarray(sw["t_s"], float)
            v_full = np.asarray(sw["v_mV"], float)
            i_full = np.asarray(sw["i_pA"], float)

            win_on = win_off = None
            if np.isfinite(fs_hz) and fs_hz > 0:
                win_on, win_off = detect_stim_window_from_current(
                    i_full,
                    fs_hz,
                    baseline_ms=args.baseline_ms,
                    thr_mad_mult=args.thr_mad_mult,
                    min_ms=args.min_stim_ms,
                )

            crop_s = crop_e = onset_in_crop = None
            if win_on is not None and win_off is not None:
                t_cut, v_cut, i_cut, crop_s, crop_e, onset_in_crop = crop_around_window(
                    t_full,
                    v_full,
                    i_full,
                    onset_idx=win_on,
                    offset_idx=win_off,
                    pad_frac=args.pad_frac,
                )
            else:
                t_cut = v_cut = i_cut = None

            if t_cut is None:
                t_cut, v_cut, i_cut = t_full, v_full, i_full
                crop_s, crop_e = 0, len(t_full) - 1
                onset_in_crop = (
                    detect_onset_idx_from_current(
                        i_cut,
                        fs_hz,
                        baseline_ms=20.0,
                        thr_mad_mult=args.thr_mad_mult,
                        min_ms=2.0,
                    )
                    if np.isfinite(fs_hz)
                    else 0
                )
                crop_ok = False
            else:
                crop_ok = True
                if onset_in_crop is None:
                    onset_in_crop = (
                        detect_onset_idx_from_current(
                            i_cut,
                            fs_hz,
                            baseline_ms=20.0,
                            thr_mad_mult=args.thr_mad_mult,
                            min_ms=2.0,
                        )
                        if np.isfinite(fs_hz)
                        else 0
                    )

            pick_info = sw.get("pick_info", {}) or {}

            meta_crop = dict(
                specimen_id=str(specimen_id),
                stimulus=str(stim),
                sweep_id=int(sweep_id),
                fs_hz=float(fs_hz) if np.isfinite(fs_hz) else None,
                kind="crop",
                onset_idx=int(onset_in_crop) if onset_in_crop is not None else 0,
                dataset_tag=args.dataset_tag,
                species=species,
                nwb_relpath=rel,
                nwb_path=str(f),
                nwb_identifier=nwb_identifier,
                nwb_session_id=nwb_session_id,
                subject_id=subject_id,
                sub_id_from_path=ids.get("sub_id"),
                ses_id_from_path=ids.get("ses_id"),
                stim_group=group,
                crop_ok=bool(crop_ok),
                crop_start_idx=int(crop_s) if crop_s is not None else None,
                crop_end_idx=int(crop_e) if crop_e is not None else None,
                stim_window_onset_idx=int(win_on) if win_on is not None else None,
                stim_window_offset_idx=int(win_off) if win_off is not None else None,
                pad_frac=float(args.pad_frac),
                baseline_ms=float(args.baseline_ms),
                thr_mad_mult=float(args.thr_mad_mult),
                min_stim_ms=float(args.min_stim_ms),
                pick_info=pick_info,
                extract_method=str(sw.get("extract_method", "")) or "unknown",
            )

            np.savez_compressed(
                str(crop_path),
                t_s=np.asarray(t_cut, float),
                t_ms=np.asarray(t_cut, float) * 1000.0,
                v_mV=np.asarray(v_cut, float),
                i_pA=np.asarray(i_cut, float),
                meta_json=json.dumps(meta_crop),
            )

            if args.save_full:
                meta_full = dict(meta_crop)
                meta_full["kind"] = "full"
                meta_full["onset_idx"] = int(
                    detect_onset_idx_from_current(
                        i_full, fs_hz, baseline_ms=20.0, thr_mad_mult=args.thr_mad_mult, min_ms=2.0
                    )
                ) if np.isfinite(fs_hz) else 0
                meta_full["crop_ok"] = False
                meta_full["crop_start_idx"] = 0
                meta_full["crop_end_idx"] = int(len(t_full) - 1)

                np.savez_compressed(
                    str(full_path),
                    t_s=t_full,
                    t_ms=np.asarray(t_full, float) * 1000.0,
                    v_mV=v_full,
                    i_pA=i_full,
                    meta_json=json.dumps(meta_full),
                )

            if args.debug:
                dbg_c = debug_counts.setdefault(group, {}).setdefault(str(specimen_id), 0)
                if dbg_c < int(args.debug_max_per_specimen):
                    dbg_dir = specimen_dir / "_debug"
                    out_png = dbg_dir / f"sweep_{sweep_id:04d}__debug.png"
                    maybe_write_debug_plot(
                        out_png=out_png,
                        t_full_s=t_full,
                        i_full=i_full,
                        v_full=v_full,
                        fs_hz=float(fs_hz) if np.isfinite(fs_hz) else np.nan,
                        stim=stim,
                        sweep_id=sweep_id,
                        win_on=win_on,
                        win_off=win_off,
                        crop_s=crop_s,
                        crop_e=crop_e,
                    )
                    debug_counts[group][str(specimen_id)] = dbg_c + 1

            per_group_spec_rows.setdefault(group, {}).setdefault(str(specimen_id), []).append(
                {
                    "specimen_id": str(specimen_id),
                    "stimulus": stim,
                    "sweep_id": sweep_id,
                    "fs_hz": fs_hz,
                    "onset_idx_crop": int(meta_crop["onset_idx"]),
                    "npz_crop_path": str(crop_path),
                    "npz_full_path": str(full_path) if args.save_full else "",
                    "dataset_tag": args.dataset_tag,
                    "species": species,
                    "nwb_path": str(f),
                    "nwb_relpath": rel,
                    "nwb_identifier": nwb_identifier,
                    "nwb_session_id": nwb_session_id,
                    "subject_id": subject_id,
                    "sub_id": ids.get("sub_id") or "",
                    "ses_id": ids.get("ses_id") or "",
                    "error": "",
                    "crop_ok": bool(meta_crop["crop_ok"]),
                    "stim_window_onset_idx": meta_crop["stim_window_onset_idx"],
                    "stim_window_offset_idx": meta_crop["stim_window_offset_idx"],
                    "crop_start_idx": meta_crop["crop_start_idx"],
                    "crop_end_idx": meta_crop["crop_end_idx"],
                    "extract_method": meta_crop["extract_method"],
                }
            )

    # Write index_npz.csv per (group/specimen_id)
    for group, spec_map in per_group_spec_rows.items():
        for specimen_id, rows in spec_map.items():
            specimen_dir = out_base / group / str(specimen_id)
            specimen_dir.mkdir(parents=True, exist_ok=True)

            df = pd.DataFrame(rows)
            col_order = [
                "specimen_id",
                "stimulus",
                "sweep_id",
                "fs_hz",
                "onset_idx_crop",
                "npz_crop_path",
                "npz_full_path",
                "crop_ok",
                "stim_window_onset_idx",
                "stim_window_offset_idx",
                "crop_start_idx",
                "crop_end_idx",
                "extract_method",
                "dataset_tag",
                "species",
                "nwb_path",
                "nwb_relpath",
                "nwb_identifier",
                "nwb_session_id",
                "subject_id",
                "sub_id",
                "ses_id",
                "error",
            ]
            cols = [c for c in col_order if c in df.columns] + [c for c in df.columns if c not in col_order]
            df = df[cols]

            out_csv = specimen_dir / "index_npz.csv"
            df.to_csv(out_csv, index=False)
            print("Wrote:", out_csv)

    print("Done. Output base:", out_base)


if __name__ == "__main__":
    main()