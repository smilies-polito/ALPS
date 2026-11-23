"""
Where the response windows come from (Methods, "Windowed dynamic features").

At rheo+40 (all neurons with the sweep): population firing rate in 50 ms bins over the
1 s step (spikes / neurons / 0.05 s), first-spike latency, and the share of firing
neurons whose first spike falls in the onset window (0-100 ms).

    python -m alps.analysis.window_rationale
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import DYN, OUT_ROOT


def main() -> None:
    s = pd.read_csv(DYN / "spikes.csv")
    f = pd.read_csv(DYN / "features_ls_rheo40.csv", usecols=["specimen_id"])
    s = s[(s.signal == "ls_rheo40") & s.specimen_id.isin(f.specimen_id)]
    n = f.specimen_id.nunique()
    edges = np.arange(0, 1.0001, 0.05)
    h, _ = np.histogram(s.t_s[(s.t_s >= 0) & (s.t_s < 1)], edges)
    rate = h / n / 0.05
    first = s[s.spike_number == 0].t_s
    res = dict(n_neurons=int(n), n_firing=int(first.size),
               rate_hz_per_50ms_bin=[round(float(x), 2) for x in rate],
               latency_ms_q25_median_q75=[round(float(x), 1) for x in np.percentile(first, [25, 50, 75]) * 1e3],
               share_first_spike_before_100ms=round(float((first < 0.1).mean()), 4))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "window_rationale.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
