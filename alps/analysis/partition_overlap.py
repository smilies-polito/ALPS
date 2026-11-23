"""
How the excitability regimes relate to other partitions of the same neurons (Sections 4.2-4.3).

Partitions: the regimes (Leiden k = 5 at rheo+40, k = 7 at rheobase) and the NSS
first-spike clusters (Martini et al. 2024): Ward clustering of the NSS first-spike
features of the ramp (stage 06), k chosen by silhouette and k = 5.

Reported (normalised mutual information, NMI):
  overlap.csv            regimes vs NSS
  protocol.csv           each partition vs recording era, type and t-type
  composition_*.csv      neurons per regime and type (transcriptome subset)
The NMI between regimes and t-types inside Sst, Vip and Pvalb (Section 4.3) comes from the
within-type DE of stage 07 (output/rna/ephys_de/within_subclass/report.json, "ttype_nmi").

    python -m alps.analysis.partition_overlap
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..paths import NSS_DIR
from ..rna.ephys_de import load as load_rna
from .common import OUT_ROOT, SEED
from .expression import rna_table

OUT = OUT_ROOT / "partitions"
TYPES = ("Pvalb", "Sst", "Vip", "Lamp5", "Sncg")
NSS_CSV = NSS_DIR / "PatchSeq_EP_features_mouse.csv"


def nss_labels():
    """NSS clusters: Ward on the PCA (85 % variance) of the standardised first-spike features."""
    df = pd.read_csv(NSS_CSV).drop_duplicates("specimen_id").set_index("specimen_id")
    X = df[[c for c in df.columns if c.startswith("firstspkmean_")]].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() > 0.5]
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    Z = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)
    C = Z.corr().abs().values
    keep = []
    for j in range(C.shape[1]):
        if all(C[j, k] <= 0.85 for k in keep):
            keep.append(j)
    Z = Z.iloc[:, keep]
    Y = PCA(0.85, svd_solver="full", random_state=SEED).fit_transform(Z.values)
    sub = np.random.default_rng(SEED).choice(len(Y), min(3000, len(Y)), replace=False)
    sil, lab = {}, {}
    for k in range(2, 11):
        lab[k] = AgglomerativeClustering(k, linkage="ward").fit_predict(Y)
        sil[k] = float(silhouette_score(Y[sub], lab[k][sub]))
    best = max(sil, key=sil.get)
    return (pd.Series(lab[best], index=X.index), pd.Series(lab[5], index=X.index), best, sil,
            Z.shape[1], Y.shape[1])


def regime_labels():
    """Regimes of the neurons with a QC-passing transcriptome, keyed by specimen_id."""
    ad, _, _ = load_rna()
    ad = ad[~ad.obs.rna_bad].copy()
    sid = ad.obs.specimen_id.astype(int).values
    P = {"ALPS rheo+40": pd.Series(ad.obs["ls_rheo40__leiden_k5"].astype(object).str[1:].astype(float).values, index=sid),
         "ALPS rheobase": pd.Series(ad.obs["ls_rheo__leiden_k7"].astype(object).str[1:].astype(float).values, index=sid)}
    return {k: v.dropna().astype(int) for k, v in P.items()}


def main() -> None:
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, info, _ = rna_table()
    P = regime_labels()
    nss_a, nss_5, k_best, sil, n_feat, n_pc = nss_labels()
    print("NSS: k by silhouette", k_best, {k: round(v, 3) for k, v in sil.items()}, "features", n_feat,
          "PCs", n_pc, flush=True)
    P.update({f"NSS k={k_best}": nss_a, "NSS k=5": nss_5})
    sub, era, tt = info.subclass.astype(str), info.era.astype(str), info.t_type.astype(str)

    rows = []
    for a, b in combinations(list(P), 2):
        ix = P[a].index.intersection(P[b].index).intersection(info.index)
        rows.append(dict(a=a, b=b, n=len(ix), nmi=NMI(P[a].loc[ix], P[b].loc[ix]), ari=ARI(P[a].loc[ix], P[b].loc[ix])))
    pd.DataFrame(rows).to_csv(OUT / "overlap.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    prot = []
    for a in P:
        ix = P[a].index.intersection(info.index)
        prot.append(dict(partition=a, n=len(ix), k=P[a].nunique(), nmi_era=NMI(era.loc[ix], P[a].loc[ix]),
                         nmi_class=NMI(sub.loc[ix], P[a].loc[ix]), nmi_ttype=NMI(tt.loc[ix], P[a].loc[ix])))
        pd.crosstab(P[a].loc[ix], sub.loc[ix]).to_csv(
            OUT / f"composition_{a.replace(' ', '_').replace('=', '').replace('+', 'p')}.csv")
    pd.DataFrame(prot).to_csv(OUT / "protocol.csv", index=False)
    print(pd.DataFrame(prot).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
