"""
Shared helpers for the dynamic features (ramp and long-square responses).

Reads the per-sweep .npz crops written by alps.ephys.nwb_to_npz (stage 01). The
feature definitions are documented in docs/features.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from ..paths import BEST_RAMP_CSV, DYN_DIR, METADATA_CSV, NPZ_DIR
from .ramp_qc import trailing_fill_start  # noqa: F401  (re-exported)

DATASET_DIR = NPZ_DIR
OUT_DIR = DYN_DIR

FS_TARGET = 50_000.0

# Spike detection: the thesis parameters (first_spike_analysis/run_ep_pipeline.py).
SPIKE_KW = dict(dv_cutoff=20.0, thresh_frac=0.05, reject_at_stim_start_interval=0.0,
                min_peak=-30.0, filter=10.0)

ERA_OLD_PREFIXES = ("C1", "C2", "subthreshold")


def stim_code(stimulus: str) -> str:
    return re.sub(r"_[A-Z]{2}_\d+$", "", str(stimulus))


def era_of_code(code: str) -> str:
    """'new' for the X-prefixed 2018+ sets, 'old' for the C1/C2/legacy sets."""
    return "new" if code.startswith("X") else "old"


def load_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    d = np.load(path, allow_pickle=True)
    t = np.asarray(d["t_s"], dtype=float)
    v = np.asarray(d["v_mV"], dtype=float)
    i = np.asarray(d["i_pA"], dtype=float) if "i_pA" in d.files else np.full_like(v, np.nan)
    meta: Dict[str, Any] = {}
    if "meta_json" in d.files:
        mj = d["meta_json"]
        mj = mj.item() if isinstance(mj, np.ndarray) else mj
        if isinstance(mj, (bytes, bytearray)):
            mj = mj.decode("utf-8", errors="ignore")
        try:
            meta = json.loads(mj) if mj else {}
        except Exception:
            meta = {}
    return t, v, i, meta


def infer_fs(t: np.ndarray, meta: Dict[str, Any]) -> float:
    try:
        fs = float(meta.get("fs_hz"))
        if np.isfinite(fs) and fs > 0:
            return fs
    except (TypeError, ValueError):
        pass
    dt = np.median(np.diff(t)) if len(t) > 2 else np.nan
    return float(1.0 / dt) if np.isfinite(dt) and dt > 0 else float("nan")


def to_fs_target(v: np.ndarray, i: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Resample voltage and current to 50 kHz. Voltage goes through a zero-phase
    anti-alias filter (scipy decimate / resample_poly); the current command is
    piecewise linear, so it is subsampled directly. Returns (v, i, factor) where
    factor maps a target-rate index back to the original rate (0 if not integer).
    """
    if abs(fs - FS_TARGET) < 1.0:
        return v, i, 1
    ratio = fs / FS_TARGET
    if abs(ratio - round(ratio)) < 1e-6 and ratio > 1:
        q = int(round(ratio))
        return signal.decimate(v, q, ftype="fir", zero_phase=True), i[::q], q
    from fractions import Fraction
    fr = Fraction(FS_TARGET / fs).limit_denominator(1000)
    v2 = signal.resample_poly(v, fr.numerator, fr.denominator)
    i2 = np.interp(np.arange(len(v2)) / FS_TARGET, np.arange(len(i)) / fs, i)
    return v2, i2, 0


def load_metadata() -> pd.DataFrame:
    m = pd.read_csv(METADATA_CSV)
    m = m.rename(columns={"ephys_session_id": "specimen_id"})
    alias = m["corresponding_AIT2.3.1_alias"].fillna("")
    m["t_type"] = alias
    m["subclass"] = alias.str.split(" ").str[0].replace("", np.nan)
    return m


def savgol_derivative(v: np.ndarray, fs: float, window_ms: float, order: int = 3,
                      deriv: int = 1) -> np.ndarray:
    """Savitzky-Golay derivative of mV; deriv=1 returns mV/ms (= V/s)."""
    n = int(round(window_ms * 1e-3 * fs))
    n = max(n | 1, order + 2 | 1)
    return signal.savgol_filter(v, n, order, deriv=deriv, delta=1000.0 / fs)


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def safe_float(x, default: float = np.nan) -> float:
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def first_existing(*paths: Optional[str]) -> Optional[str]:
    for p in paths:
        if isinstance(p, str) and p and Path(p).exists():
            return p
    return None


def resolve_npz(path, specimen_dir: Optional[Path] = None) -> str:
    """The stored .npz path, or the same file name inside specimen_dir if the tree moved."""
    p = str(path) if isinstance(path, str) else ""
    if p and Path(p).exists():
        return p
    if p and specimen_dir is not None:
        q = Path(specimen_dir) / Path(p).name
        if q.exists():
            return str(q)
    return p
