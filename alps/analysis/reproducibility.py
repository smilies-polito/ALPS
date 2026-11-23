"""
Is a neuron's deviation from its type a stable property of the cell? (Section 4.2)

Per signal (rheobase, rheo+40, ramp; each recorded in its own sweep): the 10 dynamic
components, residualised on type + recording era (each neuron's deviation from the mean
of its type). For each pair of signals, the deviations are related by canonical
correlation analysis, fitted on four fifths of the neurons and evaluated on the held-out
fifth (5 folds stratified by type). Null: the second block is shuffled within type
(25 shuffles), which breaks the pairing of neurons and keeps the type composition.

Output: output/analysis/reproducibility_cca.csv (cc1-cc3 and their null 95th percentiles).

    python -m alps.analysis.reproducibility
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .common import (OUT_ROOT, SEED, SIGNALS, cells_for, cv_canonical_corr, design, load_meta, load_pcs,
                     permute_within, residualise)

N_SHUFFLES = 25


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(SEED)
    meta = load_meta()
    meta["group"] = meta["subclass"]          # deviations from the type (Allen subclass)
    resid = {}
    for s in SIGNALS:
        P = load_pcs(s)
        cells = cells_for(P.index, meta)
        resid[s] = pd.DataFrame(residualise(P.loc[cells].values, design(meta.loc[cells])), index=cells,
                                columns=P.columns)
    rows = []
    for i, s1 in enumerate(SIGNALS):
        for s2 in SIGNALS[i + 1:]:
            common = resid[s1].index.intersection(resid[s2].index)
            g = meta.loc[common, "group"].values
            A, B = resid[s1].loc[common].values, resid[s2].loc[common].values
            obs = cv_canonical_corr(A, B, g)
            null = np.array([cv_canonical_corr(A, B[permute_within(g, rng)], g) for _ in range(N_SHUFFLES)])
            rows.append(dict(pair=f"{s1}~{s2}", n=len(common), **{f"cc{k + 1}": obs[k] for k in range(3)},
                             **{f"null95_cc{k + 1}": float(np.quantile(null[:, k], 0.95)) for k in range(3)}))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_ROOT / "reproducibility_cca.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
