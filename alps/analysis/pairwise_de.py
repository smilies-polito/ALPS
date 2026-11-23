"""
Are gene differences between ephys clusters coherent across transcriptomic classes?

For each clustering and each pair of ephys clusters (a, b) with >= MIN_N neurons of both
in at least two classes, inside each class:
  DE       Wilcoxon a vs b (scanpy, log-CPM, tie-corrected), BH FDR per class;
  effect   mean log-CPM difference a - b (raw), and the same difference adjusted for
           t-type + era + log counts + log genes + contamination scores (Frisch-Waugh,
           genes.covariate_design with the t-type as group).
Between two classes, on the genes detected in >= 10 % of neurons of both:
  r_raw, r_adj  Pearson correlation of the effects across genes;
  null          the same after shuffling the cluster labels in the second class (within
                t-type for r_adj), N_PERM times;
  overlap       DE genes in both classes and the share with the same sign.
t-types are nested in classes, so a correlation of the adjusted effects across classes
cannot come from t-type identity. Genes DE with the same sign in >= 2 classes are written
to coherent_genes.csv; GO on those lists of >= 10 genes.

    python -m alps.analysis.pairwise_de
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import scanpy as sc
from statsmodels.stats.multitest import multipletests

from ..rna.ephys_de import load as load_rna
from ..rna.go_enrich import enrich

from .common import OUT_ROOT, SEED, check_blas, permute_within, save_json
from .expression import covariate_design, rna_table

OUT = OUT_ROOT / "pairwise_de"
CLUSTERINGS = ("ls_rheo40__leiden_k5", "ls_rheo__leiden_k7")
CLASSES = ("Pvalb", "Sst", "Vip", "Lamp5", "Sncg")
MIN_N = 25
MIN_DETECT = 0.10
FDR = 0.05
N_PERM = 200


def wilcoxon(ad, col, a, b, genes):
    sub = ad[ad.obs[col].isin([a, b])].copy()
    sub.obs[col] = sub.obs[col].astype(str).astype("category")
    sc.tl.rank_genes_groups(sub, col, groups=[a], reference=b, method="wilcoxon", use_raw=True, tie_correct=True)
    d = sc.get.rank_genes_groups_df(sub, a).set_index("names")
    p = d.pvals.reindex(genes).fillna(1.0).values
    return pd.DataFrame(dict(p=p, q=multipletests(p, method="fdr_bh")[1]), index=genes)


class Contrast:
    """Effects of a vs b inside one class; residualised on t-type and covariates."""

    def __init__(self, G, cov, info, col):
        self.G, self.info, self.y = G, info, col
        Q, _ = np.linalg.qr(covariate_design(info, cov))
        self.Q = Q
        Gv = G.values.astype(np.float64)
        self.Gr = Gv - Q @ (Q.T @ Gv)
        check_blas(self.Gr)
        self.raw = G.values[col == 1].mean(0) - G.values[col == 0].mean(0)

    def adj(self, x):
        xr = x - self.Q @ (self.Q.T @ x)
        return (self.Gr.T @ xr) / np.maximum((xr ** 2).sum(0), 1e-9)


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    ad, contam, lowq = load_rna()
    ad = ad[~ad.obs.rna_bad].copy()
    G_all, cov_all, info_all, _ = rna_table()
    ad.obs["specimen_id"] = ad.obs.specimen_id.astype(int)
    rows, de_rows, gene_rows, qc_rows = [], [], [], []
    for col in CLUSTERINGS:
        lab = pd.Series(ad.obs[col].astype(object).values, index=ad.obs.specimen_id.values)
        sub = pd.Series(ad.obs.subclass.astype(str).values, index=ad.obs.specimen_id.values)
        ct = pd.crosstab(lab, sub)
        for a, b in combinations(sorted(ct.index, key=lambda c: int(c[1:])), 2):
            cls = [c for c in CLASSES if c in ct and ct.loc[a, c] >= MIN_N and ct.loc[b, c] >= MIN_N]
            if len(cls) < 2:
                continue
            tag = f"{col}__{a}_vs_{b}"
            con, de = {}, {}
            for c in cls:
                ix = lab.index[(sub == c) & lab.isin([a, b])]
                info = info_all.loc[ix].copy()
                vc = info.t_type.value_counts()
                keep = info.t_type.isin(vc[vc >= 2].index) & (info.t_type != "NA")
                ix = ix[keep.values]
                info = info.loc[ix].copy()
                info["group"] = info.t_type
                con[c] = Contrast(G_all.loc[ix], cov_all.loc[ix], info, (lab.loc[ix] == a).astype(int).values)
                sa = ad[ad.obs.specimen_id.isin(ix)].copy()
                de[c] = wilcoxon(sa, col, a, b, G_all.columns)
                de[c]["raw"] = con[c].raw
                de[c]["adj"] = con[c].adj(con[c].y.astype(float))
                det = (G_all.loc[ix] > 0).mean(0).values
                de[c]["det"] = det
                qcv = cov_all.loc[ix].assign(y=con[c].y).groupby("y").mean()
                qc_rows.append(dict(contrast=tag, cls=c, n_a=int(con[c].y.sum()), n_b=int((1 - con[c].y).sum()),
                                    **{f"d_{k}": float(qcv.loc[1, k] - qcv.loc[0, k]) for k in cov_all.columns}))
                n_up = int(((de[c].q < FDR) & (de[c].raw > 0)).sum())
                n_dn = int(((de[c].q < FDR) & (de[c].raw < 0)).sum())
                de_rows.append(dict(contrast=tag, clustering=col, a=a, b=b, cls=c, n_a=int(con[c].y.sum()),
                                    n_b=int((1 - con[c].y).sum()), n_up_a=n_up, n_up_b=n_dn,
                                    top_a=",".join(de[c][de[c].q < FDR].raw.sort_values(ascending=False).index[:12]),
                                    top_b=",".join(de[c][de[c].q < FDR].raw.sort_values().index[:12])))
                de[c].to_csv(OUT / f"de_{tag}__{c}.csv.gz")
            for c1, c2 in combinations(cls, 2):
                m = ((de[c1].det >= MIN_DETECT) & (de[c2].det >= MIN_DETECT)
                     & ~de[c1].index.isin(contam | lowq)).values
                x1r, x1a = de[c1].raw.values[m], de[c1].adj.values[m]
                x2r, x2a = de[c2].raw.values[m], de[c2].adj.values[m]
                C2 = con[c2]
                tt = C2.info.t_type.values
                pr, pa = [], []
                for _ in range(N_PERM):
                    y = C2.y[rng.permutation(len(C2.y))]
                    pr.append(np.corrcoef(x1r, C2.G.values[y == 1].mean(0)[m] - C2.G.values[y == 0].mean(0)[m])[0, 1])
                    y = C2.y[permute_within(tt, rng)].astype(float)
                    pa.append(np.corrcoef(x1a, C2.adj(y)[m])[0, 1])
                s1, s2 = de[c1].q.values[m] < FDR, de[c2].q.values[m] < FDR
                both = s1 & s2
                same = float((np.sign(x1r[both]) == np.sign(x2r[both])).mean()) if both.any() else np.nan
                rows.append(dict(clustering=col, a=a, b=b, c1=c1, c2=c2, n_genes=int(m.sum()),
                                 r_raw=float(np.corrcoef(x1r, x2r)[0, 1]), r_raw_null95=float(np.quantile(pr, .95)),
                                 r_adj=float(np.corrcoef(x1a, x2a)[0, 1]), r_adj_null95=float(np.quantile(pa, .95)),
                                 n_de_c1=int(s1.sum()), n_de_c2=int(s2.sum()), n_de_both=int(both.sum()),
                                 frac_same_sign=same))
            # genes DE with the same sign in at least two classes
            Q = pd.DataFrame({c: de[c].q for c in cls})
            R = pd.DataFrame({c: de[c].raw for c in cls})
            A = pd.DataFrame({c: de[c].adj for c in cls})
            sig = Q < FDR
            up, dn = (sig & (R > 0)).sum(1), (sig & (R < 0)).sum(1)
            for g in G_all.columns[((up >= 2) & (dn == 0)) | ((dn >= 2) & (up == 0))]:
                if g in contam or g in lowq:
                    continue
                gene_rows.append(dict(contrast=tag, clustering=col, a=a, b=b, gene=g, up_in=a if up[g] else b,
                                      n_classes=int(max(up[g], dn[g])), classes=",".join(sig.columns[sig.loc[g]]),
                                      **{f"raw_{c}": float(R.loc[g, c]) for c in cls},
                                      **{f"adj_{c}": float(A.loc[g, c]) for c in cls}))
            print(tag, cls, flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "coherence_pairs.csv", index=False)
    pd.DataFrame(de_rows).to_csv(OUT / "de_summary.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(OUT / "qc_differences.csv", index=False)
    Gn = pd.DataFrame(gene_rows)
    Gn.to_csv(OUT / "coherent_genes.csv", index=False)
    go_rows = []
    background = list(G_all.columns)
    for (tag, up), g in Gn.groupby(["contrast", "up_in"]):
        if len(g) < 10:
            continue
        res = enrich(g.gene, background)
        if res.empty:
            continue
        sig = res[res.fdr < 0.05]
        res.to_csv(OUT / f"go_{tag}__up_{up}.csv", index=False)
        go_rows.append(dict(contrast=tag, up_in=up, n_genes=len(g), n_terms=len(sig),
                            top=" | ".join(f"{o}:{n}" for o, n in zip(sig.ontology.head(6), sig.name.head(6)))))
    pd.DataFrame(go_rows).to_csv(OUT / "coherent_go.csv", index=False)
    save_json(dict(n_pairs=len(S), n_coherent_genes=int(Gn.gene.nunique()) if len(Gn) else 0), OUT / "summary.json")
    print("WITHIN_TYPE_COHERENCE_DONE")


if __name__ == "__main__":
    main()
