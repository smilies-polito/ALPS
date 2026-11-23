"""
Nested variance partition of the dynamic PCs: class -> t-type within class ->
donor (animal) -> neuron (residual), after protocol era.

Per signal and PC: adjusted R^2 of the sequential models era, +class, +t-type,
+donor; each level's share is the increase in adjusted R^2 (degrees-of-freedom
corrected, so ~1,000 donor levels do not absorb variance by chance); the neuron
share is 1 - adjusted R^2 of the full model. Least squares by SVD (the donor
dummies are partly nested in the t-types, so the design is rank-deficient).
Shares are averaged over the 10 PCs weighted by PC variance.

    python -m alps.analysis.variance_partition
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ALL_SIGNALS, METADATA_CSV, NAMES, OUT_ROOT, check_blas, dummies, keep_ttypes, load_meta, load_pcs

LEVELS = ("class", "t-type", "donor", "neuron")


def adj_r2(Y: np.ndarray, D: np.ndarray) -> np.ndarray:
    B, _, rank, _ = np.linalg.lstsq(D, Y, rcond=None)
    R = Y - D @ B
    check_blas(R)
    n = len(Y)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1 - ((R ** 2).sum(0) / (n - rank)) / (sst / (n - 1))


def main() -> None:
    meta = load_meta()
    md = pd.read_csv(METADATA_CSV)
    meta = meta.join(md.drop_duplicates("ephys_session_id").set_index("ephys_session_id").donor_id)
    rows = []
    for s in ALL_SIGNALS:
        P = load_pcs(s)
        m = meta.loc[meta.index.intersection(P.index)].dropna(subset=["donor_id"])
        m = m[keep_ttypes(m.t_type) & (m.subclass != "NA")]
        Y = P.loc[m.index].values
        one = np.ones((len(m), 1))
        blocks = [np.column_stack([one, dummies(m.era)]), dummies(m.subclass), dummies(m.t_type),
                  dummies(m.donor_id.astype(int))]
        r2 = [adj_r2(Y, np.column_stack(blocks[:k + 1])) for k in range(4)]
        share = np.vstack([r2[1] - r2[0], r2[2] - r2[1], r2[3] - r2[2], 1 - r2[3]])
        w = Y.var(0) / Y.var(0).sum()
        rows.append(dict(signal=s, n=len(m), n_donors=m.donor_id.nunique(), era=float(w @ r2[0]),
                         **{lv: float(w @ share[i]) for i, lv in enumerate(LEVELS)}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT_ROOT / "nested_variance.csv", index=False)
    print(T.assign(signal=T.signal.map(NAMES)).round(3).to_string(index=False))
    print("WITHIN_TYPE_NESTED_DONE")


if __name__ == "__main__":
    main()
