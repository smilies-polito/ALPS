"""
Within-subclass differential expression between ephys (dynamics_v2) clusters.

For each subclass (Sst, Vip, Pvalb) and each ephys clustering (per signal:
PCA-Ward and the best-silhouette Leiden; plus LS-rheobase Leiden k=7), cells of
that subclass are split by ephys cluster and each cluster with >= 20 cells is
compared with the other clusters of the same subclass (one-vs-rest Wilcoxon,
scanpy, log-CPM, tie-corrected, BH). This removes subclass composition, the main
driver of the across-subclass DE (rna-ephys-de-report.md §2).

Gene call: FDR < 0.05, log2FC >= 0.5, detected in >= 20 % of the group;
contamination / low-quality genes removed. GO (offline, go_enrich.py) on every
list of >= 10 genes, background = genes detected in >= 10 % of the subclass cells.
t-type composition per cluster and NMI(t-type, ephys cluster) are reported to
show how much of each within-subclass split is t-type identity.

Cells: the 3,576 transcriptomes used in ephys_de.py (RNA clusters 6/12/13 excluded).

    python -m alps.rna.within_type_de
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import normalized_mutual_info_score as NMI

from .ephys_de import OUT as DE_OUT, load
from .go_enrich import enrich

OUT = DE_OUT / "within_subclass"
FIG = OUT / "figures"
SUBCLASSES = ("Sst", "Vip", "Pvalb")
MIN_GROUP = 20
FDR, LFC, PCT = 0.05, 0.5, 0.20


def main():
    warnings.simplefilter("ignore")
    FIG.mkdir(parents=True, exist_ok=True)
    (OUT / "gene_lists").mkdir(exist_ok=True)
    (OUT / "go").mkdir(exist_ok=True)
    sc.settings.figdir = str(FIG)
    ad, contam, lowq = load()
    ad = ad[~ad.obs.rna_bad].copy()
    clusterings = [c for c in ad.obs.columns if "__" in c]
    summary, go_summary, tt_rows = [], [], []

    for scl in SUBCLASSES:
        sa = ad[ad.obs.subclass == scl].copy()
        X = sa.raw.X
        bg_mask = np.asarray((X > 0).mean(0)).ravel() >= 0.10
        background = list(sa.raw.var_names[bg_mask])
        for col in clusterings:
            sub = sa[sa.obs[col].notna()].copy()
            vc = sub.obs[col].value_counts()
            keep = vc[vc >= MIN_GROUP].index
            tag = f"{scl}_{col.replace('__', '_')}"
            if len(keep) < 2:
                summary.append(dict(subclass=scl, clustering=col, cluster="-", n_cells=int(vc.sum()),
                                    n_de_up=np.nan, note=f"fewer than 2 clusters with >= {MIN_GROUP} cells"))
                continue
            sub = sub[sub.obs[col].isin(keep)].copy()
            sub.obs[col] = sub.obs[col].cat.remove_unused_categories()
            tt_nmi = NMI(sub.obs.t_type.astype(str), sub.obs[col].astype(str))
            ct = pd.crosstab(sub.obs[col], sub.obs.t_type)
            ct.to_csv(OUT / f"ttype_composition_{tag}.csv")
            sc.tl.rank_genes_groups(sub, col, method="wilcoxon", use_raw=True, pts=True, tie_correct=True)
            df = sc.get.rank_genes_groups_df(sub, None)
            df["contamination_gene"] = df.names.isin(contam)
            df["lowquality_gene"] = df.names.isin(lowq)
            df.to_csv(OUT / f"de_{tag}_all.csv.gz", index=False)
            up = df[(df.pvals_adj < FDR) & (df.logfoldchanges >= LFC) & (df.pct_nz_group >= PCT)
                    & ~df.contamination_gene & ~df.lowquality_gene]
            up.to_csv(OUT / f"de_{tag}_up.csv", index=False)
            for g in sub.obs[col].cat.categories:
                d = up[up.group == g].sort_values("scores", ascending=False)
                n_g = int((sub.obs[col] == g).sum())
                top_tt = ct.loc[g].sort_values(ascending=False)
                (OUT / "gene_lists" / f"{tag}_{g}_up.txt").write_text("\n".join(d.names) + "\n")
                row = dict(subclass=scl, clustering=col, cluster=g, n_cells=n_g, n_de_up=len(d),
                           top_genes=",".join(d.names.head(12)), ttype_nmi=round(tt_nmi, 3),
                           main_ttype=top_tt.index[0], main_ttype_frac=round(top_tt.iloc[0] / n_g, 2), note="")
                if len(d) >= 10:
                    res = enrich(d.names, background)
                    if not res.empty:
                        res.to_csv(OUT / "go" / f"go_{tag}_{g}_up.csv", index=False)
                        sig = res[res.fdr < 0.05]
                        row["n_go_fdr05"] = len(sig)
                        row["top_go"] = " | ".join(f"{o}:{n}" for o, n in zip(sig.ontology.head(5), sig.name.head(5)))
                        for _, r in sig.head(10).iterrows():
                            go_summary.append(dict(subclass=scl, clustering=col, cluster=g, ontology=r.ontology,
                                                   term=r["name"], overlap=r.overlap, term_size=r.term_size,
                                                   fold_enrichment=round(r.fold_enrichment, 1), fdr=r.fdr,
                                                   genes=r.genes))
                summary.append(row)
            tt_rows.append(dict(subclass=scl, clustering=col, n_cells=sub.n_obs, n_clusters=len(keep),
                                ttype_nmi=tt_nmi, n_de_total=len(up)))
            if len(up):
                sc.pl.rank_genes_groups_dotplot(sub, n_genes=5, show=False, save=f"_{tag}_top5.png",
                                                title=f"{scl}: {col}")
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "summary_within_subclass.csv", index=False)
    G = pd.DataFrame(go_summary)
    G.to_csv(OUT / "go_summary_within_subclass.csv", index=False)
    T = pd.DataFrame(tt_rows)
    T.to_csv(OUT / "ttype_nmi_within_subclass.csv", index=False)

    # overview heatmap: number of up genes per subclass x clustering x cluster
    S2 = S[S.cluster != "-"].copy()
    S2["key"] = S2.clustering.str.replace("__", " ")
    for scl in SUBCLASSES:
        d = S2[S2.subclass == scl].pivot_table(index="key", columns="cluster", values="n_de_up", aggfunc="first")
        n = S2[S2.subclass == scl].pivot_table(index="key", columns="cluster", values="n_cells", aggfunc="first")
        if d.empty:
            continue
        d = d[sorted(d.columns, key=lambda x: int(x[1:]))]
        n = n[d.columns]
        fig, ax = plt.subplots(figsize=(1.2 + 0.9 * d.shape[1], 0.45 * d.shape[0] + 1.6))
        im = ax.imshow(np.log10(d.values.astype(float) + 1), cmap="viridis", aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                if pd.notna(d.values[i, j]):
                    ax.text(j, i, f"{int(d.values[i, j])}\n(n={int(n.values[i, j])})", ha="center", va="center",
                            fontsize=6.5, color="w")
        ax.set_xticks(range(d.shape[1]))
        ax.set_xticklabels(d.columns)
        ax.set_yticks(range(d.shape[0]))
        ax.set_yticklabels(d.index, fontsize=8)
        plt.colorbar(im, ax=ax, label="log10(# up genes + 1)")
        ax.set_title(f"{scl}: genes up in each ephys cluster vs the rest of {scl}\n"
                     f"(FDR<{FDR}, log2FC>={LFC}, pct>={PCT}; blank = cluster < {MIN_GROUP} cells)", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"overview_n_de_{scl}.png", dpi=110)
        plt.close(fig)
    rep = dict(n_cells={s: int((ad.obs.subclass == s).sum()) for s in SUBCLASSES},
               ttype_nmi=T.round(3).to_dict("records"),
               clusters=S.drop(columns=["top_genes"], errors="ignore").to_dict("records"))
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(S.to_string(index=False, max_colwidth=70))
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
