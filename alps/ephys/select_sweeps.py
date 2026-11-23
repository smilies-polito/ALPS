"""
Per-neuron sweep selection (used by stage 04).

Long square (LS):
  - candidate sweeps: every sweep whose stimulus code carries the IPFX ontology
    name "Long Square", with a detected 1 s step;
  - amplitude: median command current over the central 80 % of the step;
  - minimal QC (see LS_QC below);
  - spikes: IPFX SpikeFeatureExtractor with the thesis parameters, on the step;
  - rheobase sweep = lowest depolarising amplitude with >= 1 spike;
  - rheobase+40 sweep = QC-passing sweep whose amplitude is nearest rheo + 40 pA,
    within +/- 10 pA.
Ramp: the sweep chosen by alps.ephys.best_ramp (stage 03).

Usage (single specimen, for debugging):
    python -m alps.ephys.select_sweeps --specimen 601790945
"""
from __future__ import annotations

import argparse
import json
import warnings
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .common import (DATASET_DIR, resolve_npz, SPIKE_KW, FS_TARGET, era_of_code, infer_fs, load_npz,
                     stim_code, to_fs_target, trailing_fill_start, json_default)

LS_QC = dict(
    step_dur_s=(0.95, 1.05),     # long squares are 1 s in both eras
    pre_ms=100.0,                # pre-step baseline window
    max_pre_rms_mV=0.5,          # std of the pre-step window
    vm_range_mV=(-100.0, -45.0), # pre-step baseline Vm
    post_ms=100.0,               # trace must extend this far past step offset
)
RHEO40_TARGET_PA = 40.0
RHEO40_TOL_PA = 10.0


@lru_cache(maxsize=None)
def _ontology():
    import allensdk.core.json_utilities as ju
    from ipfx.stimulus import StimulusOntology
    return StimulusOntology(ju.read(StimulusOntology.DEFAULT_STIMULUS_ONTOLOGY_FILE))


@lru_cache(maxsize=None)
def is_long_square(code: str) -> bool:
    try:
        return _ontology().find_one(code, tag_type="code").has_tag("Long Square", tag_type="name")
    except Exception:
        return False


def detect_spikes(t: np.ndarray, v: np.ndarray, i: np.ndarray, start: float, end: float) -> pd.DataFrame:
    from ipfx.feature_extractor import SpikeFeatureExtractor
    sfx = SpikeFeatureExtractor(start=start, end=end, **SPIKE_KW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = sfx.process(t, v, i)
    return df if df is not None else pd.DataFrame()


def step_bounds(meta: Dict[str, Any], n: int) -> Optional[tuple]:
    try:
        on = int(meta["stim_window_onset_idx"]) - int(meta["crop_start_idx"])
        off = int(meta["stim_window_offset_idx"]) - int(meta["crop_start_idx"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 <= on < off < n):
        return None
    return on, off


def describe_ls_sweep(row: pd.Series) -> Dict[str, Any]:
    """Amplitude, QC and spike count for one LS sweep (at its native sampling rate
    for QC; resampled to 50 kHz for spike detection)."""
    out: Dict[str, Any] = dict(specimen_id=int(row.specimen_id), sweep_id=int(row.sweep_id),
                               stimulus=row.stimulus, code=stim_code(row.stimulus),
                               npz_path=row.npz_crop_path)
    try:
        t, v, i, meta = load_npz(row.npz_crop_path)
    except Exception as e:  # unreadable crop
        out.update(qc_pass=False, qc_fail_reason=f"load:{type(e).__name__}")
        return out
    fs = infer_fs(t, meta)
    out["fs_hz"] = fs
    b = step_bounds(meta, len(v))
    if b is None:
        out.update(qc_pass=False, qc_fail_reason="no_step")
        return out
    on, off = b
    dur = (off - on) / fs
    mid = slice(on + int(0.1 * (off - on)), off - int(0.1 * (off - on)))
    amp = float(np.nanmedian(i[mid]))
    pre = v[max(0, on - int(LS_QC["pre_ms"] * 1e-3 * fs)):on]
    post_end = off + int(LS_QC["post_ms"] * 1e-3 * fs)
    out.update(step_dur_s=dur, amp_pA=amp, pre_vm_mV=float(np.nanmedian(pre)) if len(pre) else np.nan,
               pre_rms_mV=float(np.nanstd(pre)) if len(pre) else np.nan)

    reasons: List[str] = []
    lo, hi = LS_QC["step_dur_s"]
    if not (lo <= dur <= hi):
        reasons.append("step_dur")
    if len(pre) < 0.9 * LS_QC["pre_ms"] * 1e-3 * fs:
        reasons.append("short_pre")
    if post_end > len(v):
        reasons.append("short_post")
    if not np.all(np.isfinite(v[max(0, on - len(pre)):min(len(v), post_end)])):
        reasons.append("nan")
    # Aborted sweeps: acquisition stopped mid-step and the response was padded with a
    # constant (0.0 mV in the DANDI files). IPFX reads the jump to 0 mV as a spike.
    fill = trailing_fill_start(v, fs)
    out["fill_start_s_after_onset"] = (fill - on) / fs if fill < len(v) else np.nan
    if fill < post_end:
        reasons.append("truncated")
    if not (out["pre_rms_mV"] <= LS_QC["max_pre_rms_mV"]):
        reasons.append("pre_rms")
    vlo, vhi = LS_QC["vm_range_mV"]
    if not (vlo <= out["pre_vm_mV"] <= vhi):
        reasons.append("pre_vm")
    out["qc_pass"] = not reasons
    out["qc_fail_reason"] = ";".join(reasons)

    n_spk = np.nan
    if amp > 0 and not {"nan", "step_dur", "truncated"} & set(reasons):
        v50, i50, _ = to_fs_target(v, i, fs)
        t50 = np.arange(len(v50)) / FS_TARGET
        on_t = on / fs
        try:
            n_spk = len(detect_spikes(t50, v50, i50, on_t, on_t + dur))
        except Exception:
            n_spk = np.nan
    out["n_spikes"] = n_spk
    return out


def select_ls(specimen_id: int) -> Dict[str, Any]:
    idx_path = DATASET_DIR / "other" / str(specimen_id) / "index_npz.csv"
    res: Dict[str, Any] = dict(specimen_id=int(specimen_id))
    if not idx_path.exists():
        res["ls_status"] = "no_index"
        return res
    idx = pd.read_csv(idx_path)
    idx = idx[idx["npz_crop_path"].notna()].copy()
    idx["npz_crop_path"] = idx["npz_crop_path"].map(lambda p: resolve_npz(p, idx_path.parent))
    idx = idx[idx["stimulus"].map(lambda s: is_long_square(stim_code(s)))]
    if idx.empty:
        res["ls_status"] = "no_long_square"
        return res
    sw = pd.DataFrame([describe_ls_sweep(r) for _, r in idx.iterrows()])
    codes = sw["code"].unique().tolist()
    res["ls_codes"] = "|".join(sorted(codes))
    res["era_ls"] = "new" if any(era_of_code(c) == "new" for c in codes) else "old"
    res["n_ls_sweeps"] = len(sw)
    res["n_ls_qc_pass"] = int(sw["qc_pass"].sum())
    reasons = sw["qc_fail_reason"].fillna("").str.split(";").explode()
    for r_ in ("truncated", "pre_rms", "pre_vm", "step_dur", "nan", "short_post", "no_step"):
        res[f"n_ls_fail_{r_}"] = int((reasons == r_).sum())

    ok = sw[sw["qc_pass"] & sw["amp_pA"].notna()].copy()
    depol = ok[ok["amp_pA"] > 0]
    amps = np.sort(np.unique(np.round(depol["amp_pA"].values)))
    res["ladder_spacing_pA"] = float(np.median(np.diff(amps))) if len(amps) > 1 else np.nan
    spiking = depol[depol["n_spikes"] >= 1].sort_values(["amp_pA", "sweep_id"])
    if spiking.empty:
        res["ls_status"] = "no_spiking_sweep"
        return res
    rheo = spiking.iloc[0]
    # a lower, QC-passing, non-spiking step must exist for the rheobase to be bracketed
    res["rheo_bracketed"] = bool((depol["amp_pA"] < rheo.amp_pA - 1).any())
    res.update({f"rheo_{k}": rheo[k] for k in
                ("sweep_id", "stimulus", "npz_path", "amp_pA", "n_spikes", "pre_vm_mV", "pre_rms_mV", "fs_hz")})

    target = rheo.amp_pA + RHEO40_TARGET_PA
    cand = depol.assign(dist=(depol["amp_pA"] - target).abs())
    cand = cand[cand["dist"] <= RHEO40_TOL_PA].sort_values(["dist", "sweep_id"])
    if cand.empty:
        res["ls_status"] = "no_rheo40"
    else:
        r40 = cand.iloc[0]
        res.update({f"rheo40_{k}": r40[k] for k in
                    ("sweep_id", "stimulus", "npz_path", "amp_pA", "n_spikes", "pre_vm_mV", "pre_rms_mV", "fs_hz")})
        res["rheo40_offset_pA"] = float(r40.amp_pA - rheo.amp_pA)
        res["ls_status"] = "ok"
    return res


def select_ramp(specimen_id: int, best_ramp: pd.DataFrame) -> Dict[str, Any]:
    res: Dict[str, Any] = dict(specimen_id=int(specimen_id))
    r = best_ramp[best_ramp["specimen_id"] == int(specimen_id)]
    if r.empty:
        res["ramp_status"] = "no_best_ramp"
        return res
    r = r.iloc[0]
    path = resolve_npz(r.get("npz_used_for_clustering"), DATASET_DIR / "ramp" / str(int(specimen_id)))
    if not isinstance(path, str) or not path:
        res["ramp_status"] = "no_path"
        return res
    res.update(ramp_sweep_id=int(r.sweep_id), ramp_npz_path=path, ramp_qc_pass=bool(r.qc_pass),
               ramp_picked_mode=r.get("picked_mode"), ramp_status="ok")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", type=int, required=True)
    a = ap.parse_args()
    print(json.dumps(select_ls(a.specimen), indent=1, default=json_default))


if __name__ == "__main__":
    main()
