"""
Stage 04: build the neuron x feature tables (dynamic features).

For each specimen: select sweeps, prepare the ramp, LS-rheo and LS-rheo+40
signals, and compute F1 (Poincaré), F2 (phase plane + Hjorth) and F3 (spike-train
time course). Writes one CSV per signal plus a selection table and a per-spike
table, to <out>/<tag>/.

    python -m alps.ephys.build_tables --shard 3 --n-shards 128     # one shard (run all shards)
    python -m alps.ephys.build_tables --merge                       # concatenate the shards

Specimens default to every specimen folder of the long-square npz tree (stage 01).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..paths import TAG
from .common import BEST_RAMP_CSV, DATASET_DIR, OUT_DIR, json_default
from .features.phaseplane import derivatives, hjorth, per_spike_table, summarise_spikes
from .features.poincare import f1_segment
from .features.spiketrain import binned_vectors, counts_in_windows, train_scalars
from .prep import (LS_WINDOWS, META_ONLY_WINDOWS, RAMP_MAX_SPIKES, RAMP_WINDOWS, Prepared,
                   prepare_ls, prepare_ramp)
from .select_sweeps import select_ls, select_ramp

DELTAS = {"ls": [("late", "early"), ("early", "onset")], "ramp": [("recruitment", "approach")]}
F1_LOWPASS_HZ = 5000.0


def lowpass(v: np.ndarray, fs: float, fc: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, fc / (fs / 2), output="sos")
    return sosfiltfilt(sos, v)


def signal_features(p: Prepared) -> Tuple[Dict[str, float], pd.DataFrame]:
    fs = p.fs
    out: Dict[str, float] = {}
    d1, d2 = derivatives(p.v, fs)
    win_spec = LS_WINDOWS if p.kind == "ls" else RAMP_WINDOWS
    # F1 runs on a 5 kHz low-passed copy, so the 0.1 ms lag and the increment
    # describe the membrane rather than rig noise (pilot: era effect on quiet windows).
    # The meta-only "pre" window keeps the raw signal: there the noise is the point.
    v_f1 = lowpass(p.v, fs, F1_LOWPASS_HZ)

    per_win: Dict[str, Dict[str, float]] = {}
    for w in win_spec:
        rng = p.windows.get(w)
        f: Dict[str, float] = {}
        if rng is not None and rng[1] - rng[0] > 10:
            a, b = rng
            src = p.v if w in META_ONLY_WINDOWS else v_f1
            f.update({f"F1__{k}": v for k, v in f1_segment(src[a:b], fs).items()})
            f.update({f"F2hj__{k}": v for k, v in hjorth(p.v[a:b], d1[a:b], d2[a:b]).items()})
            f["win_dur_s"] = (b - a) / fs
        per_win[w] = f
        for fk, v in f.items():
            if "__" not in fk:
                continue
            fam, name = fk.split("__", 1)
            if w in META_ONLY_WINDOWS:
                fam = "meta"  # recording noise, not response: confound candidate
            out[f"{fam}__{w}__{name}"] = v
        if "win_dur_s" in f:
            out[f"meta__{w}__dur_s"] = f["win_dur_s"]
    for late, early in DELTAS[p.kind]:  # never involves a META_ONLY window
        a, b = per_win.get(late, {}), per_win.get(early, {})
        for k in a:
            if k in b and "__" in k:
                fam, name = k.split("__", 1)
                out[f"{fam}__d_{late}_{early}__{name}"] = a[k] - b[k]

    # F2 per spike (absolute mV for threshold and loop area). Both signals use the
    # 1 s after the alignment point: the LS step, or the ramp recruitment window.
    v_abs = p.v + p.baseline_mV
    spk = p.spikes[(p.spikes["threshold_t"] >= 0) & (p.spikes["threshold_t"] < 1.0)] \
        if not p.spikes.empty else p.spikes
    tab = per_spike_table(v_abs, d1, d2, spk, fs)
    out.update({f"F2sp__{k}": v for k, v in summarise_spikes(tab).items()})
    if not spk.empty and "upstroke" in spk.columns:
        out["check__ipfx_upstroke_first"] = float(spk["upstroke"].iloc[0])
        out["check__ipfx_downstroke_first"] = float(spk["downstroke"].iloc[0])

    # F3. LS: 50 ms time bins over the step. Ramp: spike-indexed, because the
    # new-era ramp stops after 5 spikes, so time bins past that would encode protocol.
    if p.kind == "ls":
        out.update({f"F3vec__{k}": v for k, v in binned_vectors(spk, 0.0, 1.0).items()})
        out.update({f"F3__{k}": v for k, v in train_scalars(spk, 0.0, 1.0).items()})
        out.update({f"F3__{k}": v for k, v in counts_in_windows(p.spikes, win_spec).items()
                    if k.split("_", 1)[1] not in META_ONLY_WINDOWS})
    else:
        st = spk["threshold_t"].values if not spk.empty else np.array([])
        isi = np.diff(st) * 1e3
        for k in range(RAMP_MAX_SPIKES - 1):
            out[f"F3__isi_{k + 1}_ms"] = float(isi[k]) if k < len(isi) else np.nan
        sc = train_scalars(spk, 0.0, 1.0)
        out.update({f"F3__{k}": sc[k] for k in ("n_spikes", "isi_cv", "adapt")})
        # current needed per spike: ramp current at the k-th spike minus at the first
        if len(st) >= 2:
            ii = np.interp(st, p.t, p.i)
            out["F3__di_to_last_pA"] = float(ii[-1] - ii[0])
        out["F3__i_at_first_spike_pA"] = p.meta.get("i_at_first_spike_pA", np.nan)

    out["meta__baseline_mV"] = p.baseline_mV
    out.update({f"meta__{k}": v for k, v in p.meta.items()})
    tab.insert(0, "spike_number", np.arange(len(tab)))
    if not spk.empty:
        tab.insert(1, "t_s", spk["threshold_t"].values)
    return out, tab


def process_specimen(sid: int, best_ramp: pd.DataFrame) -> Dict[str, object]:
    res: Dict[str, object] = {"selection": {}, "rows": {}, "spikes": [], "errors": []}
    t0 = time.time()
    sel = select_ls(sid)
    sel.update(select_ramp(sid, best_ramp))
    res["selection"] = sel
    jobs = []
    if sel.get("rheo_npz_path"):
        jobs.append(("ls_rheo", prepare_ls, sel["rheo_npz_path"]))
    if sel.get("rheo40_npz_path"):
        jobs.append(("ls_rheo40", prepare_ls, sel["rheo40_npz_path"]))
    if sel.get("ramp_npz_path"):
        jobs.append(("ramp", prepare_ramp, sel["ramp_npz_path"]))
    for name, prep, path in jobs:
        t1 = time.time()
        try:
            p = prep(path)
            row, tab = signal_features(p)
            row = {"specimen_id": sid, **row, "meta__runtime_s": time.time() - t1}
            res["rows"][name] = row
            if len(tab):
                tab.insert(0, "signal", name)
                tab.insert(0, "specimen_id", sid)
                res["spikes"].append(tab)
        except Exception as e:
            res["errors"].append(dict(specimen_id=sid, signal=name, error=f"{type(e).__name__}: {e}",
                                      tb=traceback.format_exc(limit=3)))
    sel["runtime_total_s"] = time.time() - t0
    return res


# The published run used 128 shards and concatenated them in shard order, so its rows are
# interleaved (specimen k of the sorted list sits in shard k % 128). UMAP and Leiden depend
# on row order, so the merge restores exactly that order whatever the number of shards.
CANONICAL_SHARDS = 128


def all_specimens() -> List[int]:
    return sorted(int(p.name) for p in (DATASET_DIR / "other").iterdir() if p.name.isdigit())


def canonical_order(df: pd.DataFrame, ids: List[int]) -> pd.DataFrame:
    rank = {s: i for i, s in enumerate(sorted(ids))}
    key = df["specimen_id"].map(lambda s: (rank[int(s)] % CANONICAL_SHARDS, rank[int(s)] // CANONICAL_SHARDS))
    return df.iloc[sorted(range(len(df)), key=lambda i: key.iloc[i])].reset_index(drop=True)


def merge_shards(tag: str) -> None:
    base = OUT_DIR / tag
    ids = all_specimens()
    for stem in ("selection", "features_ramp", "features_ls_rheo", "features_ls_rheo40", "spikes"):
        parts = sorted((base / "shards").glob(f"{stem}_s*.csv"))
        dfs = [pd.read_csv(p) for p in parts if p.stat().st_size > 1]
        if dfs:
            canonical_order(pd.concat(dfs, ignore_index=True), ids).to_csv(base / f"{stem}.csv", index=False)
    errs = []
    for p in sorted((base / "shards").glob("errors_s*.json")):
        errs.extend(json.loads(p.read_text()))
    (base / "errors.json").write_text(json.dumps(errs, indent=1))
    print("merged", base, "errors:", len(errs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimens-file", help="whitespace-separated specimen ids (default: all)")
    ap.add_argument("--out-tag", default=TAG)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="concatenate shard outputs and exit")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    if a.merge:
        merge_shards(a.out_tag)
        return

    ids = [int(x) for x in Path(a.specimens_file).read_text().split()] if a.specimens_file else all_specimens()
    ids = ids[a.shard::a.n_shards]
    out = OUT_DIR / a.out_tag / ("shards" if a.n_shards > 1 else "")
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_s{a.shard:03d}" if a.n_shards > 1 else ""

    best_ramp = pd.read_csv(BEST_RAMP_CSV)
    sel_rows: List[dict] = []
    rows: Dict[str, List[dict]] = {"ramp": [], "ls_rheo": [], "ls_rheo40": []}
    spikes: List[pd.DataFrame] = []
    errors: List[dict] = []
    for k, sid in enumerate(ids):
        r = process_specimen(sid, best_ramp)
        sel_rows.append(r["selection"])
        for name, row in r["rows"].items():
            rows[name].append(row)
        spikes.extend(r["spikes"])
        errors.extend(r["errors"])
        print(f"[{k + 1}/{len(ids)}] {sid} {sorted(r['rows'])} "
              f"errors={len(r['errors'])} {r['selection'].get('runtime_total_s', 0):.1f}s", flush=True)

    pd.DataFrame(sel_rows).to_csv(out / f"selection{sfx}.csv", index=False)
    for name, rr in rows.items():
        pd.DataFrame(rr).to_csv(out / f"features_{name}{sfx}.csv", index=False)
    if spikes:
        pd.concat(spikes, ignore_index=True).to_csv(out / f"spikes{sfx}.csv", index=False)
    (out / f"errors{sfx}.json").write_text(json.dumps(errors, indent=1, default=json_default))
    print("done", out)


if __name__ == "__main__":
    main()
