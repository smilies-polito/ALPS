"""
Ion-channel genes and the excitability regimes (Section 4.3).

1. Positive controls (positive_control.csv): partial correlation, given recording era and
   technical covariates, of
     Kv3 (Kcnc1-3)        with fast spiking, inside Pvalb and Sst;
     Kv1 (Kcna1, 2, 6)    with delayed firing at rheobase, inside each type, and with the
                          first-spike latency across types (type as covariate);
     Kv7 (Kcnq2, 3, 5)    with spike-frequency adaptation, across and inside types.
2. Enrichment (enrichment.csv): for every pair of regimes with >= 25 neurons each in a
   type, genes are compared (Welch t on expression residualised on era and technical
   covariates); enrichment = mean |t| of the channel genes (Nav, Kv, Kir, K2P, KCa/KNa,
   Cav, HCN) over the mean |t| of genes matched for expression (20 expression bins);
   p from 200 label shuffles (one seeded random stream per contrast); BH per stimulus.
3. Era (replication_by_era.csv): the fast-spiking contrasts of Pvalb and Sst, correlated
   across the channel genes separately inside each recording era.

    python -m alps.analysis.channel_enrichment
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests

from .common import DYN, OUT_ROOT, SEED, check_blas, dummies, rank_gauss
from .expression import rna_table
from .partition_overlap import TYPES, regime_labels

OUT = OUT_ROOT / "channels"
MIN_N = 25
N_PERM = 200
FAM = ("Nav", "Kv ", "Kir", "K2P", "KCa", "Cav", "HCN")
KV = {"FS": ["Kcnc1", "Kcnc2", "Kcnc3"], "delay": ["Kcna1", "Kcna2", "Kcna6"], "adapt": ["Kcnq2", "Kcnq3", "Kcnq5"]}


def residual(G, D):
    Q, _ = np.linalg.qr(D)
    R = G - Q @ (Q.T @ G)
    check_blas(R)
    return R, Q


def welch(R, y):
    a, b = R[y == 1], R[y == 0]
    va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
    se2 = np.maximum(va + vb, 1e-12)
    d = a.mean(0) - b.mean(0)
    t = d / np.sqrt(se2)
    df = se2 ** 2 / np.maximum(va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1), 1e-24)
    return d, t, 2 * tdist.sf(np.abs(t), df)


def matched_weights(mean, is_set, bins=20):
    edges = np.quantile(mean, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, mean, side="right") - 1, 0, bins - 1)
    w = np.zeros(len(mean))
    for k in range(bins):
        m = (b == k) & ~is_set
        n = int(((b == k) & is_set).sum())
        if n and m.any():
            w[m] = n / m.sum()
    return w


def enrich_stat(t, is_set, w):
    a = np.abs(t)
    return a[is_set].mean() / (a @ w / w.sum())


def main() -> None:
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    G_all, cov, info, _ = rna_table()
    ch = pd.read_csv(OUT_ROOT / "ion_channel_genes.csv")
    exp = ch[ch.family.str.startswith(FAM) & ch.dataset_symbol.notna()]
    E = sorted(set(exp.dataset_symbol) & set(G_all.columns))
    print("channel genes tested", len(E), flush=True)
    pd.Series(E).to_csv(OUT / "channel_genes_tested.txt", index=False, header=False)
    P = regime_labels()
    sub, era = info.subclass.astype(str), info.era.astype(str)
    tech = cov.values
    tech = pd.DataFrame((tech - tech.mean(0)) / tech.std(0), index=cov.index)

    def base(ix, group=None):
        parts = [np.ones(len(ix)), dummies(era.loc[ix]), tech.loc[ix].values]
        if group is not None and pd.Series(group).nunique() > 1:
            parts.insert(1, dummies(pd.Series(group)))
        return np.column_stack(parts)

    # ---------------- 1. positive controls
    ctrl = []

    def control(name, ix, x, genes, group=None, label=""):
        genes = [g for g in genes if g in G_all.columns]
        D = base(ix, group)
        R, Q = residual(G_all.loc[ix, genes].values.astype(float), D)
        xr = x - Q @ (Q.T @ x)
        r = (R.T @ xr) / np.sqrt((R ** 2).sum(0) * (xr ** 2).sum())
        df = len(ix) - np.linalg.matrix_rank(D) - 1
        tv = r * np.sqrt(df / (1 - r ** 2))
        p = 2 * tdist.sf(np.abs(tv), df)
        q = multipletests(p, method="fdr_bh")[1]
        for g, rv, pv, qv in zip(genes, r, p, q):
            ctrl.append(dict(control=name, comparison=label, n=len(ix), gene=g, r=rv, p=pv, q=qv))

    lab40, labr = P["ALPS rheo+40"], P["ALPS rheobase"]
    for c in ("Pvalb", "Sst"):
        ix = lab40.index.intersection(sub.index[sub == c])
        control("FS", ix, (lab40.loc[ix] == 1).astype(float).values, KV["FS"], label=f"{c}: fast-spiking vs rest")
    for c in TYPES:
        ix = labr.index[labr.isin([0, 1])].intersection(sub.index[sub == c])
        if min((labr.loc[ix] == 0).sum(), (labr.loc[ix] == 1).sum()) >= MIN_N:
            control("delay", ix, (labr.loc[ix] == 1).astype(float).values, KV["delay"],
                    label=f"{c}: delayed vs immediate")
    Fr = pd.read_csv(DYN / "features_ls_rheo.csv").set_index("specimen_id")["F3__latency_s"]
    Fa = pd.read_csv(DYN / "features_ls_rheo40.csv").set_index("specimen_id")["F3__adapt"]
    ix = Fr.dropna().index.intersection(sub.index[sub.isin(TYPES)])
    control("delay", ix, rank_gauss(Fr.loc[ix]).values, KV["delay"], group=sub.loc[ix].values,
            label="rheobase latency, type fixed")
    ix = Fa.dropna().index.intersection(sub.index[sub.isin(TYPES)])
    control("adapt", ix, rank_gauss(Fa.loc[ix]).values, KV["adapt"], group=sub.loc[ix].values,
            label="adaptation, type fixed")
    for c in TYPES:
        ix2 = ix.intersection(sub.index[sub == c])
        control("adapt", ix2, rank_gauss(Fa.loc[ix2]).values, KV["adapt"], label=f"{c}: adaptation")
    C = pd.DataFrame(ctrl)
    C.to_csv(OUT / "positive_control.csv", index=False)
    print(C.round(4).to_string(index=False), flush=True)

    # ---------------- 2. enrichment of the channel genes among the regime differences
    isE_all = G_all.columns.isin(E)
    enr = []
    for k_part, (pname, lab) in enumerate(P.items()):
        ix0 = lab.index.intersection(sub.index[sub.isin(TYPES)])
        ct = pd.crosstab(lab.loc[ix0], sub.loc[ix0])
        for k_pair, (a, b) in enumerate(combinations(ct.index, 2)):
            cls = [c for c in TYPES if c in ct and ct.loc[a, c] >= MIN_N and ct.loc[b, c] >= MIN_N]
            for c in cls:
                rng = np.random.default_rng([SEED, k_part, k_pair, TYPES.index(c)])
                ix = ix0[(sub.loc[ix0] == c).values & lab.loc[ix0].isin([a, b]).values]
                y = (lab.loc[ix] == a).astype(int).values
                Gv = G_all.loc[ix].values.astype(float)
                R, _ = residual(Gv, base(ix))
                d, tv, pv = welch(R, y)
                q = multipletests(pv, method="fdr_bh")[1]
                keep = (Gv > 0).mean(0) >= 0.10
                is_e = isE_all & keep
                w = matched_weights(Gv.mean(0), is_e)
                w[~keep] = 0
                obs = enrich_stat(tv, is_e, w)
                null = np.array([enrich_stat(welch(R, y[rng.permutation(len(y))])[1], is_e, w) for _ in range(N_PERM)])
                de = (q < 0.05) & keep
                enr.append(dict(partition=pname, a=a, b=b, cls=c, n_a=int(y.sum()), n_b=int((1 - y).sum()),
                                n_de=int(de.sum()), n_de_channel=int((de & is_e).sum()), n_channel=int(is_e.sum()),
                                enrichment=obs, null_mean=float(null.mean()),
                                p=float((np.sum(null >= obs) + 1) / (N_PERM + 1))))
        print(pname, "done", flush=True)
    En = pd.DataFrame(enr)
    En["q"] = En.groupby("partition").p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    En.to_csv(OUT / "enrichment.csv", index=False)
    print(En.groupby("partition").apply(lambda g: f"{int((g.p < 0.05).sum())} of {len(g)} contrasts p < 0.05, "
                                                  f"{int((g.q < 0.05).sum())} q < 0.05").to_string())

    # ---------------- 3. fast-spiking agreement inside each recording era (channel genes)
    G = G_all[E]

    def part(lab, c, a, b, e):
        ix = lab.index.intersection(sub.index[sub == c])
        ix = ix[lab.loc[ix].isin([a, b]).values & (era.loc[ix] == e).values]
        return ix, (lab.loc[ix] == a).astype(int).values

    eras = []
    for a, b in ((1, 2), (1, 3)):
        i1, _ = part(lab40, "Pvalb", a, b, "new")
        i2, _ = part(lab40, "Sst", a, b, "new")
        j1, _ = part(lab40, "Pvalb", a, b, "old")
        j2, _ = part(lab40, "Sst", a, b, "old")
        g_all = [G.loc[i].values.astype(float) for i in (i1.union(j1), i2.union(j2))]
        m = ((g_all[0] > 0).mean(0) >= 0.10) & ((g_all[1] > 0).mean(0) >= 0.10)
        for e in ("new", "old"):
            (k1, z1), (k2, z2) = part(lab40, "Pvalb", a, b, e), part(lab40, "Sst", a, b, e)
            if min(z1.sum(), (1 - z1).sum(), z2.sum(), (1 - z2).sum()) < 10:
                continue
            bb = lambda ix: np.column_stack([np.ones(len(ix)), tech.loc[ix].values])  # noqa: E731
            Ra, _ = residual(G.loc[k1].values.astype(float), bb(k1))
            Rb, _ = residual(G.loc[k2].values.astype(float), bb(k2))
            da = Ra[z1 == 1].mean(0) - Ra[z1 == 0].mean(0)
            db = Rb[z2 == 1].mean(0) - Rb[z2 == 0].mean(0)
            eras.append(dict(a=a, b=b, c1="Pvalb", c2="Sst", era=e, r=float(np.corrcoef(da[m], db[m])[0, 1]),
                             n=f"{z1.sum()}/{(1 - z1).sum()}/{z2.sum()}/{(1 - z2).sum()}"))
    pd.DataFrame(eras).to_csv(OUT / "replication_by_era.csv", index=False)
    print(pd.DataFrame(eras).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
