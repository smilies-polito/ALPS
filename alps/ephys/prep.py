"""
Signal preparation and response windows (docs/features.md, section "Windows").

Every prepared signal is at 50 kHz, in mV relative to the pre-stimulus baseline
(no z-scoring), with IPFX spikes detected on the stimulus interval.

Windows (seconds, relative to the alignment point t = 0):
  LS   (t = 0 at step onset):  pre [-0.1, 0), onset [0, 0.1), early [0.1, 0.5),
                               late [0.5, 1.0), post [1.0, 1.1)
  Ramp (t = 0 at first-spike threshold): approach [-2, 0), recruitment [0, t5)
       approach is clipped at ramp onset; recruitment ends at the 5th spike
       threshold (the new-era protocol stops there), at 1 s, or at the end of the
       stimulus/acquisition, whichever comes first. Only the first 5 spikes are kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .common import FS_TARGET, infer_fs, load_npz, stim_code, era_of_code, to_fs_target, trailing_fill_start
from .select_sweeps import detect_spikes, step_bounds

LS_WINDOWS = {"pre": (-0.1, 0.0), "onset": (0.0, 0.1), "early": (0.1, 0.5),
              "late": (0.5, 1.0), "post": (1.0, 1.1)}
RAMP_WINDOWS = {"approach": (-2.0, 0.0), "recruitment": (0.0, 1.0)}
LS_STEP_S = 1.0
RAMP_RECRUIT_S = 1.0
RAMP_MAX_SPIKES = 5
# Windows that describe the recording rather than the response: summarised as
# meta__ (confound candidates), not as features.
META_ONLY_WINDOWS = ("pre",)


@dataclass
class Prepared:
    kind: str                      # "ls" or "ramp"
    v: np.ndarray                  # mV, baseline-subtracted, 50 kHz
    i: np.ndarray                  # pA, 50 kHz
    t: np.ndarray                  # s, 0 at the alignment point
    baseline_mV: float
    spikes: pd.DataFrame           # IPFX spike table; *_t columns shifted to the aligned clock
    windows: Dict[str, Tuple[int, int]]   # name -> (i0, i1) sample indices into v
    meta: Dict[str, float] = field(default_factory=dict)

    @property
    def fs(self) -> float:
        return FS_TARGET

    def seg(self, name: str) -> Optional[np.ndarray]:
        w = self.windows.get(name)
        if w is None or w[1] - w[0] < 2:
            return None
        return self.v[w[0]:w[1]]


def _windows(t: np.ndarray, spec: Dict[str, Tuple[float, float]],
             lo_clip: float, hi_clip: float) -> Dict[str, Tuple[int, int]]:
    out = {}
    for name, (a, b) in spec.items():
        a, b = max(a, lo_clip), min(b, hi_clip)
        if b - a <= 0:
            continue
        out[name] = (int(np.searchsorted(t, a)), int(np.searchsorted(t, b)))
    return out


def _shift_spike_times(spikes: pd.DataFrame, t0: float) -> pd.DataFrame:
    spikes = spikes.copy()
    for c in spikes.columns:
        if c.endswith("_t"):
            spikes[c] = spikes[c] - t0
    return spikes


def prepare_ls(npz_path: str) -> Prepared:
    t_raw, v_raw, i_raw, meta = load_npz(npz_path)
    fs = infer_fs(t_raw, meta)
    b = step_bounds(meta, len(v_raw))
    if b is None:
        raise ValueError("no step bounds")
    on, off = (int(round(x * FS_TARGET / fs)) for x in b)
    v, i, _ = to_fs_target(v_raw, i_raw, fs)
    t_abs = np.arange(len(v)) / FS_TARGET
    t_on = on / FS_TARGET
    pre = v[max(0, on - int(0.1 * FS_TARGET)):on]
    base = float(np.median(pre))
    spikes = detect_spikes(t_abs, v, i, t_on, t_on + LS_STEP_S)
    t = t_abs - t_on
    return Prepared(kind="ls", v=v - base, i=i, t=t, baseline_mV=base,
                    spikes=_shift_spike_times(spikes, t_on),
                    windows=_windows(t, LS_WINDOWS, t[0], t[-1] + 1 / FS_TARGET),
                    meta=dict(fs_orig=fs, step_off_t=(off - on) / FS_TARGET,
                              amp_pA=float(np.median(i[on + (off - on) // 10: off - (off - on) // 10]))))


def prepare_ramp(npz_path: str) -> Prepared:
    t_raw, v_raw, i_raw, meta = load_npz(npz_path)
    fs = infer_fs(t_raw, meta)
    n_keep = trailing_fill_start(v_raw, fs)
    trimmed_s = (len(v_raw) - n_keep) / fs
    v_raw, i_raw = v_raw[:n_keep], i_raw[:n_keep]
    on_raw = int(meta.get("onset_idx", 0))
    b = step_bounds(meta, len(t_raw))
    off_raw = min(b[1], n_keep) if b is not None else n_keep
    v, i, _ = to_fs_target(v_raw, i_raw, fs)
    on = int(round(on_raw * FS_TARGET / fs))
    t_abs = np.arange(len(v)) / FS_TARGET
    t_on = on / FS_TARGET
    # End of the analysable ramp: stimulus offset or end of acquisition, whichever first.
    t_end = min(off_raw / fs, t_abs[-1])
    pre = v[max(0, on - int(0.1 * FS_TARGET)):on]
    base = float(np.median(pre)) if len(pre) else float(np.median(v[:100]))
    code = stim_code(meta.get("stimulus", ""))

    # Ramp rate from the command current: linear fit over the stimulus after onset.
    k_end = int(np.searchsorted(t_abs, t_end))
    seg_i = i[on:k_end]
    tt = t_abs[on:k_end] - t_on
    ok = np.isfinite(seg_i)
    rate = float(np.polyfit(tt[ok], seg_i[ok], 1)[0]) if ok.sum() > 10 else np.nan

    spikes = detect_spikes(t_abs, v, i, t_on, t_end)
    m = dict(fs_orig=fs, era=era_of_code(code), code=code, trimmed_fill_s=trimmed_s,
             ramp_rate_pA_s=rate, recorded_after_onset_s=float(t_end - t_on))
    if spikes.empty:
        t = t_abs - t_on
        return Prepared(kind="ramp", v=v - base, i=i, t=t, baseline_mV=base, spikes=spikes,
                        windows={}, meta=dict(m, n_spikes_total=0))
    t1 = float(spikes["threshold_t"].iloc[0])
    t = t_abs - t1
    k1 = int(np.searchsorted(t_abs, t1))
    # The new-era X7Ramp stops ~50 ms after the 5th spike; the old C1RP ramp runs on.
    # Censor both eras at the RAMP_MAX_SPIKES-th spike so the recruitment window and
    # every spike-based feature cover the same part of the response.
    n_all = len(spikes)
    if n_all >= RAMP_MAX_SPIKES:
        t_stop = float(spikes["threshold_t"].iloc[RAMP_MAX_SPIKES - 1])
    else:
        t_stop = t_end
    t_stop = min(t_stop, t1 + RAMP_RECRUIT_S, t_end)
    spikes = spikes[spikes["threshold_t"] <= t_stop].iloc[:RAMP_MAX_SPIKES]
    m.update(first_spike_latency_s=t1 - t_on, i_at_first_spike_pA=float(i[k1]),
             recorded_after_first_spike_s=float(t_end - t1), n_spikes_total=n_all,
             recruit_end_s=t_stop - t1, reached_max_spikes=bool(n_all >= RAMP_MAX_SPIKES))
    return Prepared(kind="ramp", v=v - base, i=i, t=t, baseline_mV=base,
                    spikes=_shift_spike_times(spikes, t1),
                    windows=_windows(t, RAMP_WINDOWS, t_on - t1, t_stop - t1),
                    meta=m)
