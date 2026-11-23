"""
Cross-check with Scala et al. (2021), on the Allen data of this paper (their dataset is not
used): inside a type (Allen subclass), are t-types that are far apart in expression also far
apart in dynamics? (Conclusions)

Per type, t-types with >= 10 neurons having both a transcriptome and the features:
  transcriptomic distance  Euclidean between t-type means of log-CPM over the 500 most
                           variable genes of that type;
  dynamic distance         Euclidean between t-type means of the rank-Gauss features of the
                           three stimuli, / sqrt(number of features), per feature family and all;
  statistic                Spearman r over the within-type t-type pairs; Mantel-style null
                           shuffling the t-type labels of the dynamic means within type.

    python -m alps.analysis.scala
"""
from __future__ import annotations

import warnings
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..rna.ephys_de import load as load_rna

from .common import OUT_ROOT, SEED, SIGNALS, family, load_features, save_json

MIN_N = 10
N_HVG = 500
N_PERM = 1000
SUBCLASSES = ("Pvalb", "Sst", "Vip", "Lamp5", "Sncg")
FAMILIES = ("F1", "F2hj", "F2sp", "F3", "F3vec", "all")


def pair_table(means_t: pd.DataFrame, means_e: dict, sub: pd.Series) -> pd.DataFrame:
    rows = []
    for a, b in combinations(means_t.index, 2):
        if sub[a] != sub[b]:
            continue
        r = dict(subclass=sub[a], t1=a, t2=b, d_rna=float(np.linalg.norm(means_t.loc[a] - means_t.loc[b])))
        for f, M in means_e.items():
            r[f"d_{f}"] = float(np.linalg.norm(M.loc[a] - M.loc[b]) / np.sqrt(M.shape[1]))
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(SEED)
    OUT = OUT_ROOT / "scala_check"
    OUT.mkdir(parents=True, exist_ok=True)
    ad, _, _ = load_rna()
    ad = ad[~ad.obs.rna_bad & ad.obs.subclass.isin(SUBCLASSES)].copy()
    obs = ad.obs.set_index("specimen_id")
    F = pd.concat([load_features(s).add_prefix(f"{s}:") for s in SIGNALS], axis=1)
    cells = obs.index.intersection(F.index)
    obs, F = obs.loc[cells], F.loc[cells]
    vc = obs.t_type.astype(str).value_counts()
    keep = obs.t_type.astype(str).isin(vc[vc >= MIN_N].index) & (obs.t_type.astype(str) != "NA")
    obs, F = obs[keep], F[keep]
    tt = obs.t_type.astype(str)
    sub = obs.groupby(tt).subclass.first().astype(str)

    X = pd.DataFrame(ad[ad.obs.specimen_id.isin(obs.index)].raw.X.toarray(),
                     index=ad.obs.specimen_id[ad.obs.specimen_id.isin(obs.index)].values,
                     columns=ad.raw.var_names).loc[obs.index]
    means_t = []
    for s in SUBCLASSES:
        ix = obs.index[obs.subclass == s]
        hv = X.loc[ix].var().sort_values(ascending=False).index[:N_HVG]
        means_t.append(X.loc[ix, hv].groupby(tt[ix]).mean().rename(columns=lambda g: f"{s}:{g}"))
    means_t = pd.concat(means_t).fillna(0.0)

    fam = pd.Series([family(c.split(":", 1)[1]) for c in F.columns], index=F.columns)
    means_e = {f: F.loc[:, fam == f].groupby(tt).mean().fillna(0.0) for f in FAMILIES if f != "all"}
    means_e["all"] = F.groupby(tt).mean().fillna(0.0)
    P = pair_table(means_t, means_e, sub)
    P.to_csv(OUT / "ttype_pairs.csv", index=False)

    rows = []
    for f in FAMILIES:
        obs_r = spearmanr(P.d_rna, P[f"d_{f}"]).correlation
        null = []
        for _ in range(N_PERM):
            perm = {}
            for s in SUBCLASSES:
                ts = sub.index[sub == s]
                perm.update(dict(zip(ts, rng.permutation(ts))))
            Mp = means_e[f].rename(index=perm)
            dp = [np.linalg.norm(Mp.loc[a] - Mp.loc[b]) for a, b in zip(P.t1, P.t2)]
            null.append(spearmanr(P.d_rna, dp).correlation)
        null = np.array(null)
        row = dict(features=f, n_pairs=len(P), r_pooled=obs_r, p_mantel=float((np.sum(null >= obs_r) + 1) / (N_PERM + 1)))
        for s in SUBCLASSES:
            q = P[P.subclass == s]
            row[f"r_{s}"] = spearmanr(q.d_rna, q[f"d_{f}"]).correlation if len(q) >= 6 else np.nan
            row[f"pairs_{s}"] = len(q)
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "rna_vs_ephys_distance.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for s, g in P.groupby("subclass"):
        ax.scatter(g.d_rna, g.d_all, s=10, label=s)
    ax.set_xlabel("transcriptomic distance between t-types")
    ax.set_ylabel("dynamic-feature distance (all)")
    ax.set_title(f"within-subclass t-type pairs, Spearman r = {R.set_index('features').r_pooled['all']:.2f}", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "rna_vs_ephys_distance.png", dpi=150)
    plt.close(fig)

    save_json(dict(distance=R.round(3).to_dict("records")), OUT / "summary.json")
    print(R.round(3).to_string(index=False))
    print("WITHIN_TYPE_SCALA_DONE")


if __name__ == "__main__":
    main()
