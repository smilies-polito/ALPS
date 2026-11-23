"""
How much of a within-class DE signature between two ephys clusters survives inside t-types?

Cross-validated, to avoid the selection bias of testing on the cells used for selecting.
For each contrast, N_SPLIT random half splits stratified by t-type and cluster:
  half A   select genes (Welch t, BH FDR < 0.05, detected in >= 10 % of the class);
  half B   effect of the selected genes: raw mean log-CPM difference, and the difference
           adjusted for t-type + era + log counts + log genes + contamination scores.
Reported: share of genes with the same sign in B as in A, and the slope of the B effect on
the A effect, raw and adjusted; retention = adjusted slope / raw slope.
Null: in half B the cluster labels are shuffled within t-type, which keeps the t-type
composition of each cluster and removes any difference inside t-types.

    python -m alps.analysis.retention
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests

from ..rna.ephys_de import load as load_rna

from .pairwise_de import Contrast
from .common import OUT_ROOT, SEED, permute_within
from .expression import rna_table

OUT = OUT_ROOT / "retention"
N_SPLIT = 20
CONTRASTS = [("ls_rheo40__leiden_k5", "C1", "C2", "Pvalb"), ("ls_rheo40__leiden_k5", "C1", "C2", "Sst"),
             ("ls_rheo40__leiden_k5", "C1", "C3", "Sst"), ("ls_rheo40__leiden_k5", "C1", "C0", "Sst"),
             ("ls_rheo40__leiden_k5", "C0", "C2", "Sst"), ("ls_rheo40__leiden_k5", "C0", "C3", "Sst"),
             ("ls_rheo40__leiden_k5", "C2", "C3", "Sst"), ("ls_rheo40__leiden_k5", "C0", "C3", "Vip"),
             ("ls_rheo40__leiden_k5", "C0", "C2", "Vip"), ("ls_rheo__leiden_k7", "C0", "C1", "Sst")]


def welch_q(X, y):
    a, b = X[y == 1], X[y == 0]
    va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
    se2 = np.maximum(va + vb, 1e-12)
    t = (a.mean(0) - b.mean(0)) / np.sqrt(se2)
    df = se2 ** 2 / np.maximum(va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1), 1e-24)
    return multipletests(2 * tdist.sf(np.abs(t), df), method="fdr_bh")[1]


def slope(x, y):
    return float((x * y).sum() / (x * x).sum())


def main() -> None:
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ad, _, _ = load_rna()
    ad = ad[~ad.obs.rna_bad].copy()
    G_all, cov_all, info_all, _ = rna_table()
    sid = ad.obs.specimen_id.astype(int).values
    rows = []
    for col, a, b, cls in CONTRASTS:
        lab = pd.Series(ad.obs[col].astype(object).values, index=sid)
        sub = pd.Series(ad.obs.subclass.astype(str).values, index=sid)
        ix = lab.index[(sub == cls) & lab.isin([a, b])]
        info = info_all.loc[ix].copy()
        vc = info.t_type.value_counts()
        ix = ix[(info.t_type.isin(vc[vc >= 4].index) & (info.t_type != "NA")).values]
        info = info_all.loc[ix].copy()
        info["group"] = info.t_type
        y = (lab.loc[ix] == a).astype(int).values
        G = G_all.loc[ix]
        G = G.loc[:, (G.values > 0).mean(0) >= 0.10]
        cov = cov_all.loc[ix]
        out = []
        for _ in range(N_SPLIT):
            strata = info.t_type.astype(str).values + "_" + y.astype(str)
            half = np.zeros(len(ix), bool)
            for s in pd.unique(strata):
                m = np.flatnonzero(strata == s)
                half[rng.permutation(m)[: len(m) // 2]] = True
            ya, yb = y[half], y[~half]
            if min(ya.sum(), (1 - ya).sum(), yb.sum(), (1 - yb).sum()) < 5:
                continue
            q = welch_q(G.values[half], ya)
            s = q < 0.05
            if s.sum() < 5:
                continue
            fx = G.values[half][ya == 1].mean(0) - G.values[half][ya == 0].mean(0)
            C = Contrast(G.iloc[~half], cov.iloc[~half], info.iloc[~half], yb)
            adj = C.adj(yb.astype(float))
            ys = yb[permute_within(info.t_type.values[~half], rng)]
            nul = C.adj(ys.astype(float))
            out.append(dict(n_sel=int(s.sum()), same_raw=float((np.sign(C.raw[s]) == np.sign(fx[s])).mean()),
                            same_adj=float((np.sign(adj[s]) == np.sign(fx[s])).mean()),
                            same_null=float((np.sign(nul[s]) == np.sign(fx[s])).mean()),
                            slope_raw=slope(fx[s], C.raw[s]), slope_adj=slope(fx[s], adj[s]),
                            slope_null=slope(fx[s], nul[s])))
        O = pd.DataFrame(out)
        if O.empty:
            print(col, a, b, cls, "no selection", flush=True)
            continue
        m = O.mean()
        rows.append(dict(clustering=col, a=a, b=b, cls=cls, n_a=int(y.sum()), n_b=int((1 - y).sum()), splits=len(O),
                         n_sel=float(m.n_sel), same_raw=float(m.same_raw), same_adj=float(m.same_adj),
                         same_null=float(m.same_null), slope_raw=float(m.slope_raw), slope_adj=float(m.slope_adj),
                         slope_null=float(m.slope_null), retention=float(m.slope_adj / m.slope_raw),
                         retention_null=float(m.slope_null / m.slope_raw)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "retention.csv", index=False)
    print("WITHIN_TYPE_RETENTION_DONE")


if __name__ == "__main__":
    main()
