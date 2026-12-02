"""
Passive membrane properties and recording conditions per neuron.

From the long-square sweeps (stage 01 crops; same QC as stage 04, alps.ephys.select_sweeps):
  v_rest_mV        median pre-stimulus membrane potential over QC-passing long squares (a bias
                   current held the potential measured after break-in, so this is close to the
                   initial resting potential; not corrected for the -14 mV liquid junction potential)
  r_in_MOhm        input resistance: slope of the steady-state voltage deflection against current
                   over the QC-passing hyperpolarising steps from -110 to 0 pA
                   (ipfx.subthresh_features.input_resistance, Allen Cell Types convention)
  tau_ms           membrane time constant: median over those steps of an exponential fit from onset
                   to the peak deflection (ipfx.subthresh_features.time_constant); baselines over the 90 ms
                   before the step
  sag              (peak - steady state) / (peak - baseline) on the most hyperpolarising of those
                   steps (ipfx.subthresh_features.sag)
  n_hyper_sweeps   number of hyperpolarising steps used
From the acquisition lab notebook stored in each NWB file (MIES), median over long-square sweeps:
  bridge_balance_MOhm   series (access) resistance compensated in current clamp
  bias_current_pA       holding current injected to keep the initial resting potential
  bath_temp_C           'Bath Temperature' channel (newer recordings only); it reads ~0, i.e. the
                        channel did not log temperature, and it is not used

Output: output/ephys/passive_properties.csv

    python -m alps.ephys.passive --jobs 16
"""
from __future__ import annotations

import argparse
import os
import warnings
from multiprocessing import Pool
from typing import Any, Dict, List

import h5py
import numpy as np
import pandas as pd

from ..paths import DANDI_DIR, DANDISET, DANDISET_VERSION, EPHYS_DIR, ensure
from .build_tables import all_specimens
from .common import DATASET_DIR, infer_fs, load_npz, resolve_npz, stim_code
from .select_sweeps import describe_ls_sweep, is_long_square, step_bounds

HYPER_MIN_PA = -110.0
BASELINE_S = 0.09     # the crops keep 100 ms before the step; IPFX's default 100 ms window overruns it
NOTEBOOK_KEYS = {"Bridge Bal Value": "bridge_balance_MOhm", "Bridge Bal Enable": "bridge_enable",
                 "I-Clamp Holding Level": "bias_current_pA", "I-Clamp Holding Enable": "bias_enable",
                 "Async AD 1: Bath Temperature": "bath_temp_C"}


def notebook_values(nwb_path: str, sweeps: List[int]) -> Dict[str, float]:
    """Median of selected lab-notebook entries over the given sweep numbers (first headstage with data)."""
    out = {v: np.nan for v in ("bridge_balance_MOhm", "bias_current_pA", "bath_temp_C")}
    if not nwb_path or not os.path.exists(nwb_path):
        return out
    with h5py.File(nwb_path, "r") as h:
        lb = h.get("general/labnotebook")
        if lb is None or not len(lb):
            return out
        dev = lb[list(lb.keys())[0]]
        names = [k.decode() if isinstance(k, bytes) else str(k) for k in dev["numericalKeys"][0]]
        vals = dev["numericalValues"][()]                       # entries x keys x layers
    col = {n: i for i, n in enumerate(names)}
    if "SweepNum" not in col:
        return out
    sw = np.nanmax(vals[:, col["SweepNum"], :], axis=1)
    rows = np.isin(sw, sweeps)
    for key, name in NOTEBOOK_KEYS.items():
        if key not in col or name.endswith("_enable"):
            continue
        layers = vals[rows, col[key], :]
        per_sweep = []
        for s in np.unique(sw[rows]):
            v = layers[sw[rows] == s]
            v = v[np.isfinite(v)]
            if v.size:
                per_sweep.append(v[-1])
        if not per_sweep:
            continue
        if key == "Bridge Bal Value" and "Bridge Bal Enable" in col:
            en = vals[rows, col["Bridge Bal Enable"], :]
            if np.all(np.nan_to_num(en) == 0):           # bridge balance never enabled
                continue
        out[name] = float(np.median(per_sweep))
    return out


def one_neuron(specimen_id: int) -> Dict[str, Any]:
    from ipfx.subthresh_features import input_resistance, sag, time_constant
    warnings.simplefilter("ignore")
    res: Dict[str, Any] = dict(specimen_id=int(specimen_id))
    d = DATASET_DIR / "other" / str(specimen_id)
    try:
        idx = pd.read_csv(d / "index_npz.csv")
    except FileNotFoundError:
        return res
    idx = idx[idx["npz_crop_path"].notna()].copy()
    idx["npz_crop_path"] = idx["npz_crop_path"].map(lambda p: resolve_npz(p, d))
    idx = idx[idx["stimulus"].map(lambda s: is_long_square(stim_code(s)))]
    if idx.empty:
        return res
    sw = pd.DataFrame([describe_ls_sweep(r) for _, r in idx.iterrows()])
    ok = sw[sw["qc_pass"]]
    res["v_rest_mV"] = float(ok["pre_vm_mV"].median()) if len(ok) else np.nan
    hyp = ok[(ok["amp_pA"] < 0) & (ok["amp_pA"] >= HYPER_MIN_PA)].sort_values("amp_pA")
    res["n_hyper_sweeps"] = int(len(hyp))
    t_set, v_set, i_set, taus = [], [], [], []
    start = end = None
    for _, r in hyp.iterrows():
        t, v, i, meta = load_npz(r.npz_path)
        b = step_bounds(meta, len(v))
        if b is None:
            continue
        t = np.arange(len(v)) / infer_fs(t, meta)
        start, end = t[b[0]], t[b[1]]
        t_set.append(t), v_set.append(v), i_set.append(i)
        try:
            taus.append(1e3 * time_constant(t, v, i, start, end, baseline_interval=BASELINE_S))
        except Exception:  # noqa: BLE001  (fit fails on noisy sweeps)
            pass
    if t_set:
        try:
            res["r_in_MOhm"] = float(input_resistance(t_set, i_set, v_set, start, end, baseline_interval=BASELINE_S))
        except Exception:  # noqa: BLE001
            res["r_in_MOhm"] = np.nan
        taus = [x for x in taus if np.isfinite(x)]
        res["tau_ms"] = float(np.median(taus)) if taus else np.nan
        try:
            res["sag"] = float(sag(t_set[0], v_set[0], i_set[0], start, end))
        except Exception:  # noqa: BLE001
            res["sag"] = np.nan
        res["sag_sweep_pA"] = float(hyp["amp_pA"].iloc[0])
    nwb = str(idx["nwb_path"].iloc[0]) if "nwb_path" in idx else ""
    if not os.path.exists(nwb) and {"subject_id", "nwb_relpath"} <= set(idx.columns):
        r0 = idx.iloc[0]
        nwb = str(DANDI_DIR / DANDISET / DANDISET_VERSION / f"sub-{int(r0.subject_id)}" / str(r0.nwb_relpath))
    res.update(notebook_values(nwb, ok["sweep_id"].astype(int).tolist()))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0, help="first N neurons only (testing)")
    a = ap.parse_args()
    ids = all_specimens()
    if a.limit:
        ids = ids[:a.limit]
    with Pool(a.jobs) as pool:
        rows = pool.map(one_neuron, ids, chunksize=4)
    df = pd.DataFrame(rows)
    out = ensure(EPHYS_DIR) / "passive_properties.csv"
    df.to_csv(out, index=False)
    print(df.describe().T.round(2).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
