"""
Electrophysiological (dynamics_v2) clusters on the transcriptomic UMAP, differential
expression between them, and a focused LS-rheobase Leiden k=7 C0 vs C1 comparison
with GO enrichment.

Cells: the 4,010 QC-passing transcriptomes (rna_v2), joined to the ephys clusters
by specimen_id (= ephys_session_id). For DE, the three RNA clusters that are not
interneuron types are excluded (6: microglial contamination, 12: low quality,
13: excitatory neurons); they are still drawn on the UMAP.

Ephys clusterings per signal (ls_rheo, ls_rheo40, ramp, joint):
  pca_ward  - Ward in the 10-PC space (dynamics_v2/cluster.py)
  leiden    - Leiden on the UMAP graph at the k in 3..7 with the best silhouette
              (dynamics_v2/leiden_k.py): rheo 6, rheo40 5, ramp 3, joint 3
DE: one-vs-rest Wilcoxon (scanpy, log-CPM, tie-corrected, BH), groups >= 20 cells.
Marker call: FDR < 0.05, log2FC >= 1, detected in >= 25 % of the group.

Rheobase k=7, C0 (single spike within 100 ms) vs C1 (single delayed spike):
  pooled Wilcoxon C0 vs C1, plus the same test within Sst and within Vip (the two
  subclasses well represented in both clusters), because the clusters differ in
  subclass composition. Gene sets for GO:
    pooled_up_C0 / pooled_up_C1: FDR < 0.05, |log2FC| >= 1, detected >= 10 % in
                                the higher group
    robust_up_C0 / robust_up_C1: FDR < 0.05 and |log2FC| >= 0.5 within Sst, and the
                                same sign with p < 0.05 within Vip
  background: genes detected in >= 10 % of cells of C0 or C1.

    python -m alps.rna.ephys_de
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI

from ..paths import CLUSTERS_DIR, RNA_DIR
from .go_enrich import enrich

RNA = RNA_DIR
DYN = CLUSTERS_DIR
OUT = RNA / "ephys_de"
FIG = OUT / "figures"
SIGNALS = ("ls_rheo", "ls_rheo40", "ramp", "joint")
NAMES = {"ls_rheo": "LS rheobase", "ls_rheo40": "LS rheo+40", "ramp": "Ramp", "joint": "Joint"}
# Leiden k with the highest silhouette in the 10-PC space (stage 05b, leiden_k_quality.csv);
# the paper also uses k = 7 at rheobase, one above that optimum.
LEIDEN_K = {"ls_rheo": 6, "ls_rheo40": 5, "ramp": 3, "joint": 3}
BAD_RNA = {"6": "microglial contamination", "12": "low quality", "13": "excitatory"}
MIN_GROUP = 20
CONTAM = {"Gfap", "Aqp4", "Aldh1l1", "Slc1a3", "Apoe", "Mbp", "Plp1", "Mog", "Mobp", "Cldn11", "Pdgfra", "Cspg4",
          "Olig1", "C1qa", "C1qb", "Cx3cr1", "Tmem119", "P2ry12", "Cldn5", "Flt1", "Pecam1", "Slc17a7", "Neurod6", "Satb2"}


def load():
    ad = sc.read_h5ad(RNA / "patchseq_rna_processed.h5ad")
    ad.uns["log1p"] = {"base": None}  # natural log; the None is dropped when the h5ad is written
    ad.obs["specimen_id"] = ad.obs["specimen_id"].astype(int)
    labs = pd.DataFrame({"specimen_id": ad.obs["specimen_id"].values})
    for s in SIGNALS:
        a = pd.read_csv(DYN / s / "assignments.csv")[["specimen_id", "cluster"]]
        lk = pd.read_csv(DYN / s / "leiden_k_assignments.csv")
        kb = LEIDEN_K[s]
        a = a.merge(lk[["specimen_id", f"leiden_k{kb}"] + (["leiden_k7"] if s == "ls_rheo" else [])], on="specimen_id")
        a = a.rename(columns={"cluster": f"{s}__pca_ward", f"leiden_k{kb}": f"{s}__leiden_k{kb}"})
        if s == "ls_rheo":
            a = a.rename(columns={"leiden_k7": "ls_rheo__leiden_k7"})
        labs = labs.merge(a, on="specimen_id", how="left")
    for c in labs.columns[1:]:
        ad.obs[c] = pd.Categorical(labs[c].map(lambda x: f"C{int(x)}" if pd.notna(x) else np.nan).values)
    ad.obs["rna_bad"] = ad.obs["leiden"].astype(str).isin(BAD_RNA)
    mk = pd.read_csv(RNA / "markers_leiden_wilcoxon.csv")
    micro = set(mk[(mk.group.astype(str) == "6") & (mk.pvals_adj < 0.05)].sort_values("scores", ascending=False)
                .head(100).names)
    lowq = set(mk[(mk.group.astype(str) == "12") & (mk.pvals_adj < 0.05)].sort_values("scores", ascending=False)
               .head(100).names)
    return ad, CONTAM | micro, lowq


def umap_panels(ad, cols, path, title):
    n = len(cols) + 1
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.6))
    U = ad.obsm["X_umap"]
    sc.pl.umap(ad, color="subclass", ax=axes[0], show=False, title="Allen subclass (reference)", legend_fontsize=7)
    for ax, c in zip(axes[1:], cols):
        lab = ad.obs[c]
        ax.scatter(U[:, 0], U[:, 1], s=2, c="#e3e3e3")
        cats = list(lab.cat.categories)
        for i, k in enumerate(sorted(cats, key=lambda x: int(x[1:]))):
            m = (lab == k).values
            ax.scatter(U[m, 0], U[m, 1], s=3, color=plt.cm.tab10.colors[i % 10], label=f"{k} ({m.sum()})")
        nl = lab.notna().sum()
        ax.set_title(f"{c.split('__')[1]} (n={nl} with label; grey = none)", fontsize=10)
        ax.legend(fontsize=7, markerscale=4, loc="best")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def de_one_vs_rest(ad, col, contam, lowq):
    sub = ad[(~ad.obs.rna_bad) & ad.obs[col].notna()].copy()
    vc = sub.obs[col].value_counts()
    keep = vc[vc >= MIN_GROUP].index
    sub = sub[sub.obs[col].isin(keep)].copy()
    sub.obs[col] = sub.obs[col].cat.remove_unused_categories()
    sc.tl.rank_genes_groups(sub, col, method="wilcoxon", use_raw=True, pts=True, tie_correct=True)
    df = sc.get.rank_genes_groups_df(sub, None)
    df["contamination_gene"] = df.names.isin(contam)
    df["lowquality_gene"] = df.names.isin(lowq)
    sig = df[(df.pvals_adj < 0.05) & (df.logfoldchanges >= 1) & (df.pct_nz_group >= 0.25)]
    return sub, df, sig


def wilcoxon_pair(ad, col, a, b):
    sub = ad[ad.obs[col].isin([a, b])].copy()
    sub.obs[col] = sub.obs[col].cat.remove_unused_categories()
    if (sub.obs[col] == a).sum() < MIN_GROUP or (sub.obs[col] == b).sum() < MIN_GROUP:
        return None
    sc.tl.rank_genes_groups(sub, col, groups=[a], reference=b, method="wilcoxon", use_raw=True, tie_correct=True)
    df = sc.get.rank_genes_groups_df(sub, a)
    X = sub.raw.X
    for g, name in ((a, "pct_" + a), (b, "pct_" + b)):
        m = (sub.obs[col] == g).values
        pct = np.asarray((X[m] > 0).mean(0)).ravel()
        df[name] = pd.Series(pct, index=sub.raw.var_names).reindex(df.names).values
    df["n_" + a] = int((sub.obs[col] == a).sum())
    df["n_" + b] = int((sub.obs[col] == b).sum())
    return df.set_index("names")


def volcano(df, a, b, path, title, contam):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = -np.log10(df.pvals_adj.clip(lower=1e-300))
    sig = (df.pvals_adj < 0.05) & (df.logfoldchanges.abs() >= 1)
    ax.scatter(df.logfoldchanges, y, s=3, c=np.where(sig, np.where(df.logfoldchanges > 0, "#d62728", "#1f77b4"), "#bbbbbb"))
    top = pd.concat([df[sig & (df.logfoldchanges > 0)].sort_values("pvals_adj").head(12),
                     df[sig & (df.logfoldchanges < 0)].sort_values("pvals_adj").head(12)])
    for g, r in top.iterrows():
        ax.text(r.logfoldchanges, -np.log10(max(r.pvals_adj, 1e-300)), g + ("*" if g in contam else ""), fontsize=7)
    ax.axhline(-np.log10(0.05), ls=":", c="k")
    for x in (-1, 1):
        ax.axvline(x, ls=":", c="k")
    ax.set_xlabel(f"log2 fold change ({a} vs {b})")
    ax.set_ylabel("-log10 FDR")
    ax.set_title(title + "\n(red: up in %s, blue: up in %s; * contamination marker)" % (a, b), fontsize=9)
    ax.set_xlim(-8, 8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def go_barplot(res, path, title):
    d = res[(res.ontology == "BP")].sort_values("p").head(15)
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1.2))
    ax.barh(range(len(d))[::-1], -np.log10(d.fdr), color=np.where(d.fdr < 0.05, "#3182bd", "#bdbdbd"))
    ax.set_yticks(range(len(d))[::-1])
    ax.set_yticklabels([f"{n[:60]} ({o}/{s})" for n, o, s in zip(d.name, d.overlap, d.term_size)], fontsize=7)
    ax.axvline(-np.log10(0.05), ls=":", c="k")
    ax.set_xlabel("-log10 FDR")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    warnings.simplefilter("ignore")
    sc.settings.figdir = str(FIG)
    FIG.mkdir(parents=True, exist_ok=True)
    ad, contam, lowq = load()
    rep = {"n_rna_cells": int(ad.n_obs), "excluded_rna_clusters": BAD_RNA,
           "n_cells_for_de": int((~ad.obs.rna_bad).sum())}
    ephys_cols = [c for c in ad.obs.columns if "__" in c and c.split("__")[0] in SIGNALS]

    # 1. ephys clusters on the RNA UMAP + agreement with RNA clusters
    agree = []
    for s in SIGNALS:
        cols = [c for c in ephys_cols if c.startswith(s + "__") and c != "ls_rheo__leiden_k7"]
        umap_panels(ad, cols, FIG / f"rna_umap_ephys_{s}.png", f"{NAMES[s]} ephys clusters on the transcriptomic UMAP")
        for c in cols + (["ls_rheo__leiden_k7"] if s == "ls_rheo" else []):
            m = ad.obs[c].notna() & ~ad.obs.rna_bad
            agree.append(dict(ephys_clustering=c, n=int(m.sum()),
                              nmi_vs_rna_leiden=NMI(ad.obs.leiden[m].astype(str), ad.obs[c][m].astype(str)),
                              ari_vs_rna_leiden=ARI(ad.obs.leiden[m].astype(str), ad.obs[c][m].astype(str)),
                              nmi_vs_subclass=NMI(ad.obs.subclass[m].astype(str), ad.obs[c][m].astype(str))))
    umap_panels(ad, ["ls_rheo__leiden_k7"], FIG / "rna_umap_ephys_ls_rheo_leiden_k7.png",
                "LS rheobase Leiden k=7 on the transcriptomic UMAP")
    agree = pd.DataFrame(agree)
    agree.to_csv(OUT / "ephys_vs_rna_agreement.csv", index=False)
    rep["agreement"] = agree.round(3).to_dict("records")

    # 2. general DE, one vs rest
    summ = []
    for c in ephys_cols:
        if c == "ls_rheo__leiden_k7":
            continue
        sub, df, sig = de_one_vs_rest(ad, c, contam, lowq)
        tag = c.replace("__", "_")
        df.to_csv(OUT / f"de_{tag}_all.csv.gz", index=False)
        sig.to_csv(OUT / f"de_{tag}_markers.csv", index=False)
        comp = pd.crosstab(sub.obs[c], sub.obs.subclass, normalize="index").round(2)
        comp.to_csv(OUT / f"de_{tag}_subclass_composition.csv")
        for g, d in sig.groupby("group"):
            summ.append(dict(clustering=c, cluster=g, n_cells=int((sub.obs[c] == g).sum()), n_markers=len(d),
                             n_markers_clean=int((~d.contamination_gene & ~d.lowquality_gene).sum()),
                             top10=",".join(d[~d.contamination_gene].sort_values("scores", ascending=False).names.head(10)),
                             main_subclass=comp.loc[g].idxmax(), main_subclass_frac=float(comp.loc[g].max())))
            (OUT / "gene_lists").mkdir(exist_ok=True)
            (OUT / "gene_lists" / f"{tag}_{g}_up.txt").write_text("\n".join(d.names) + "\n")
        sub.uns["rank_genes_groups_filtered"] = sub.uns["rank_genes_groups"]
        sc.pl.rank_genes_groups_dotplot(sub, n_genes=6, show=False, save=f"_{tag}_top6.png")
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "de_summary_all_clusterings.csv", index=False)
    rep["de_summary"] = summ.drop(columns=["top10"]).to_dict("records")

    # 3. focused: rheobase leiden k=7, C0 vs C1
    col, a, b = "ls_rheo__leiden_k7", "C0", "C1"
    ok = ad[(~ad.obs.rna_bad) & ad.obs[col].isin([a, b])].copy()
    comp = pd.crosstab(ok.obs[col], ok.obs.subclass)
    comp.to_csv(OUT / "rheo_k7_C0_vs_C1_subclass_counts.csv")
    pooled = wilcoxon_pair(ok, col, a, b)
    strata = {}
    for scl in ("Sst", "Vip", "Pvalb"):
        r = wilcoxon_pair(ok[ok.obs.subclass == scl].copy(), col, a, b)
        if r is not None:
            strata[scl] = r
    tab = pooled.add_prefix("pooled_")
    for scl, r in strata.items():
        tab = tab.join(r[["logfoldchanges", "pvals", "pvals_adj", f"pct_{a}", f"pct_{b}"]].add_prefix(f"{scl}_"), how="left")
    tab["contamination_gene"] = tab.index.isin(contam)
    tab["lowquality_gene"] = tab.index.isin(lowq)
    expressed = (tab.pooled_pct_C0 >= 0.10) | (tab.pooled_pct_C1 >= 0.10)
    tab["expressed_bg"] = expressed
    lfc, fdr = tab.pooled_logfoldchanges, tab.pooled_pvals_adj
    clean = ~tab.contamination_gene & ~tab.lowquality_gene
    sets = {
        "pooled_up_C0": tab.index[(fdr < 0.05) & (lfc >= 1) & (tab.pooled_pct_C0 >= 0.10) & clean],
        "pooled_up_C1": tab.index[(fdr < 0.05) & (lfc <= -1) & (tab.pooled_pct_C1 >= 0.10) & clean],
    }
    if "Sst" in strata:
        s_sig = (tab.Sst_pvals_adj < 0.05) & (tab.Sst_logfoldchanges.abs() >= 0.5) & clean
        sets["sst_up_C0"] = tab.index[s_sig & (tab.Sst_logfoldchanges > 0)]
        sets["sst_up_C1"] = tab.index[s_sig & (tab.Sst_logfoldchanges < 0)]
        sst = ok[ok.obs.subclass == "Sst"].obs
        tt = pd.crosstab(sst.t_type, sst[col])
        tt["frac_C0"] = tt[a] / tt.sum(1)
        tt.assign(n=tt[a] + tt[b]).sort_values("n", ascending=False).to_csv(OUT / "rheo_k7_C0_vs_C1_sst_ttypes.csv")
        rep["rheo_k7_sst_ttype_nmi"] = NMI(sst.t_type.astype(str), sst[col].astype(str))
    if "Sst" in strata and "Vip" in strata:
        s_ok = (tab.Sst_pvals_adj < 0.05) & (tab.Sst_logfoldchanges.abs() >= 0.5)
        v_same = (tab.Vip_pvals < 0.05) & (np.sign(tab.Vip_logfoldchanges) == np.sign(tab.Sst_logfoldchanges))
        tab["robust"] = s_ok & v_same & clean
        sets["robust_up_C0"] = tab.index[tab.robust & (tab.Sst_logfoldchanges > 0)]
        sets["robust_up_C1"] = tab.index[tab.robust & (tab.Sst_logfoldchanges < 0)]
    tab.sort_values("pooled_pvals_adj").to_csv(OUT / "rheo_k7_C0_vs_C1_de.csv")
    bg = list(tab.index[expressed])
    (OUT / "gene_lists").mkdir(exist_ok=True)
    (OUT / "gene_lists" / "rheo_k7_C0_vs_C1_background.txt").write_text("\n".join(bg) + "\n")
    volcano(pooled, a, b, FIG / "rheo_k7_C0_vs_C1_volcano_pooled.png",
            f"LS rheobase k=7: C0 (n={pooled[f'n_{a}'].iloc[0]}) vs C1 (n={pooled[f'n_{b}'].iloc[0]}), all subclasses",
            contam)
    for scl, r in strata.items():
        volcano(r, a, b, FIG / f"rheo_k7_C0_vs_C1_volcano_{scl}.png",
                f"LS rheobase k=7: C0 vs C1 within {scl} (n={r[f'n_{a}'].iloc[0]} vs {r[f'n_{b}'].iloc[0]})", contam)
    go_rep = {}
    for name, genes in sets.items():
        (OUT / "gene_lists" / f"rheo_k7_C0_vs_C1_{name}.txt").write_text("\n".join(genes) + "\n")
        res = enrich(genes, bg)
        if not res.empty:
            res.to_csv(OUT / f"go_rheo_k7_{name}.csv", index=False)
            go_barplot(res, FIG / f"go_rheo_k7_{name}.png", f"GO BP over-representation: {name} ({len(genes)} genes)")
            go_rep[name] = dict(n_genes=len(genes), n_terms_fdr05=int((res.fdr < 0.05).sum()),
                                top=res[res.fdr < 0.05].head(12)[["ontology", "name", "overlap", "term_size",
                                                                  "fold_enrichment", "fdr"]].round(4).to_dict("records"))
        else:
            go_rep[name] = dict(n_genes=len(genes), n_terms_fdr05=0, top=[])
    rep["rheo_k7_C0_vs_C1"] = dict(
        subclass_counts=comp.to_dict(), n_pooled_fdr05_lfc1=int(((fdr < 0.05) & (lfc.abs() >= 1)).sum()),
        strata={k: dict(n_C0=int(v[f"n_{a}"].iloc[0]), n_C1=int(v[f"n_{b}"].iloc[0]),
                        n_fdr05=int((v.pvals_adj < 0.05).sum())) for k, v in strata.items()},
        sets={k: list(v[:40]) for k, v in sets.items()}, set_sizes={k: len(v) for k, v in sets.items()},
        go=go_rep, background_size=len(bg))
    # expression of top robust genes by subclass x cluster
    top = list(sets.get("robust_up_C0", [])[:8]) + list(sets.get("robust_up_C1", [])[:8])
    if top:
        ok.obs["cluster_subclass"] = ok.obs[col].astype(str) + " " + ok.obs.subclass.astype(str)
        keepg = ok.obs.cluster_subclass.value_counts()
        ok2 = ok[ok.obs.cluster_subclass.isin(keepg[keepg >= 15].index)].copy()
        sc.pl.dotplot(ok2, top, groupby="cluster_subclass", use_raw=True, show=False,
                      save="_rheo_k7_C0_vs_C1_robust_genes.png")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
