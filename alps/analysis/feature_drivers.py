"""
Which features define the excitability regimes? (Section 4.1)

For every feature (rank-Gauss, as in stage 05) and each stimulus, the share of its
variance explained by the regimes: adjusted R^2 of a one-way analysis of variance
(epsilon^2). Summaries: the best-separated features, and the median per feature group
(return map F1, Hjorth F2hj, per spike F2sp, spike train F3, time course F3vec).

    python -m alps.analysis.feature_drivers
"""
from __future__ import annotations

import warnings

import pandas as pd

from .common import CLU, OUT_ROOT, eta2_adj, family, load_features

K = {"ls_rheo40": 5, "ls_rheo": 7}


def main() -> None:
    warnings.simplefilter("ignore")
    out = OUT_ROOT / "feature_drivers"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, k in K.items():
        F = load_features(s)
        lab = pd.read_csv(CLU / s / "leiden_k_assignments.csv").set_index("specimen_id")[f"leiden_k{k}"]
        A = pd.read_csv(CLU / s / "assignments.csv").set_index("specimen_id")
        ix = F.index.intersection(lab.index).intersection(A.index)
        F, lab = F.loc[ix], lab.loc[ix]
        e2 = pd.Series({c: eta2_adj(F[c].values, lab.values) for c in F.columns}).dropna()
        d = e2.to_frame("epsilon2").assign(family=[family(c) for c in e2.index], signal=s)
        d.to_csv(out / f"feature_epsilon2_{s}.csv")
        rows.append(d.groupby("family").epsilon2.median().rename(s))
        print(s, "top features:\n", d.sort_values("epsilon2", ascending=False).head(8).round(3).to_string())
    M = pd.concat(rows, axis=1)
    M.to_csv(out / "median_by_family.csv")
    print("median epsilon^2 by feature group\n", M.round(3).to_string())


if __name__ == "__main__":
    main()
