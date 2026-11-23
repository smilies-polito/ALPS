"""
Stage 07b: standard scanpy workflow for the Patch-seq transcriptomes (patchseq_mouse_counts_v2.h5ad).

Input: raw integer read counts (SMART-Seq v4, full-length reads, not UMIs),
4,435 cells x 45,768 genes, Allen metadata in obs (incl. t_type / subclass).
No mitochondrial genes are present, so QC uses depth and gene detection only.

Steps
  1. QC metrics (scanpy) + Patch-seq contamination scores (glial / non-neuronal /
     excitatory marker CPM, Tripathy et al. 2018 rationale);
  2. MAD outliers (scverse best practice, via the single-cell-rna-qc skill helper)
     on log1p total counts and log1p genes detected, 5 MADs, plus a minimum of
     1,000 genes; genes kept if detected in >= 10 cells (alps.rna.qc);
  3. CPM (1e6) + log1p (standard for read-count Smart-seq data); counts in
     layers["counts"];
  4. HVG: seurat flavour on log-CPM, 3,000 genes (skmisc for seurat_v3 is not
     installed); sex-linked genes excluded from HVGs;
  5. scale (max 10), PCA 50; number of PCs by parallel analysis;
  6. kNN graph (15 neighbours), UMAP, Leiden over a resolution grid with
     silhouette (PC space), modularity, seed stability and agreement with the
     Allen subclass / t-type; final resolution = highest silhouette among
     resolutions with seed stability >= 0.8 and >= 3 clusters; a finer
     resolution is also kept for t-type-level structure;
  7. marker genes (Wilcoxon), canonical marker dot plot, confounds (batch,
     donor, Cre line, sex, depth, contamination, ephys protocol era).

    python -m alps.rna.workflow
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import silhouette_score

from ..paths import COUNTS_H5AD, DYN_DIR, RNA_DIR, TAG
from .qc import detect_outliers_mad

IN = COUNTS_H5AD
OUT = RNA_DIR
FIG = OUT / "figures"
DYN_SEL = DYN_DIR / TAG / "selection.csv"
SEED = 0
N_MADS = 5
MIN_GENES = 1000
MIN_CELLS = 10
N_HVG = 3000
RESOLUTIONS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0)
N_SEEDS = 5
STABLE = 0.8

CONTAM = {
    "astro": ["Gfap", "Aqp4", "Aldh1l1", "Slc1a3", "Apoe"],
    "oligo": ["Mbp", "Plp1", "Mog", "Mobp", "Cldn11"],
    "opc": ["Pdgfra", "Cspg4", "Olig1"],
    "microglia": ["C1qa", "C1qb", "Cx3cr1", "Tmem119", "P2ry12"],
    "endo": ["Cldn5", "Flt1", "Pecam1"],
    "excit": ["Slc17a7", "Neurod6", "Satb2"],
}
CANONICAL = ["Snap25", "Gad1", "Gad2", "Slc32a1", "Slc17a7", "Pvalb", "Sst", "Vip", "Lamp5", "Sncg", "Serpinf1",
             "Chodl", "Calb2", "Cck", "Reln", "Ndnf", "Th", "Nos1", "Gfap", "Mbp", "C1qa"]
SEX_GENES = ["Xist", "Tsix", "Ddx3y", "Eif2s3y", "Kdm5d", "Uty"]


def eta2(y, g):
    g = pd.Series(g).astype(str).values
    ok = np.isfinite(y)
    y, g = y[ok], g[ok]
    lv = pd.unique(g)
    if len(lv) < 2:
        return np.nan
    ss_t = ((y - y.mean()) ** 2).sum()
    ss_b = sum(((y[g == l].mean() - y.mean()) ** 2) * (g == l).sum() for l in lv)
    n, k = len(y), len(lv)
    return float(1 - (1 - ss_b / ss_t) * (n - 1) / (n - k))


def main():
    warnings.simplefilter("ignore")
    sc.settings.verbosity = 1
    sc.settings.figdir = str(FIG)
    FIG.mkdir(parents=True, exist_ok=True)
    rep = {}

    # ---------------------------------------------------------------- load
    adata = sc.read_h5ad(IN)
    adata.X = adata.X.astype(np.float32)
    adata.layers["counts"] = adata.X.copy()
    adata.obs["specimen_id"] = adata.obs["ephys_session_id"].astype(int)
    if DYN_SEL.exists():
        era = pd.read_csv(DYN_SEL, usecols=["specimen_id", "era_ls"]).set_index("specimen_id")["era_ls"]
        adata.obs["ephys_era"] = adata.obs["specimen_id"].map(era).astype(str)
    adata.obs["subclass"] = adata.obs["subclass"].astype(str).replace({"nan": "NA", "": "NA"})
    adata.obs["t_type"] = adata.obs["t_type"].astype(str).replace({"nan": "NA", "": "NA"})
    rep["input"] = dict(n_cells=adata.n_obs, n_genes=adata.n_vars, value_type="raw integer read counts",
                        mt_genes=int(adata.var_names.str.startswith("mt-").sum()))

    # ---------------------------------------------------------------- QC metrics
    adata.var["ribo"] = adata.var_names.str.startswith(("Rpl", "Rps"))
    sc.pp.calculate_qc_metrics(adata, qc_vars=["ribo"], percent_top=None, log1p=True, inplace=True)
    cpm = adata.X.multiply(1e6 / adata.X.sum(1)).tocsr()
    for k, genes in CONTAM.items():
        g = [x for x in genes if x in adata.var_names]
        adata.obs[f"contam_{k}_log1pcpm"] = np.log1p(np.asarray(cpm[:, adata.var_names.get_indexer(g)].sum(1)).ravel())
    adata.obs["contam_nonneuronal"] = adata.obs[[f"contam_{k}_log1pcpm" for k in ("astro", "oligo", "opc", "microglia", "endo")]].mean(1)

    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    ax[0].hist(adata.obs["log1p_total_counts"], 80)
    ax[0].set_title("log1p total counts (reads)")
    ax[1].hist(adata.obs["log1p_n_genes_by_counts"], 80)
    ax[1].set_title("log1p genes detected")
    ax[2].scatter(adata.obs["total_counts"], adata.obs["n_genes_by_counts"], s=2, c=adata.obs["contam_nonneuronal"])
    ax[2].set_xscale("log")
    ax[2].set_xlabel("total counts")
    ax[2].set_ylabel("genes detected")
    ax[2].set_title("depth vs genes (colour: non-neuronal contamination)")
    ax[3].hist(adata.obs["pct_counts_ribo"], 80)
    ax[3].set_title("% ribosomal")

    # ---------------------------------------------------------------- QC filtering
    out_counts = detect_outliers_mad(adata, "log1p_total_counts", N_MADS)
    out_genes = detect_outliers_mad(adata, "log1p_n_genes_by_counts", N_MADS)
    low_genes = adata.obs["n_genes_by_counts"] < MIN_GENES
    adata.obs["qc_outlier"] = (out_counts | out_genes | low_genes).values
    for a_, col in zip(ax[:2], ("log1p_total_counts", "log1p_n_genes_by_counts")):
        v = adata.obs[col]
        med, mad = np.median(v), np.median(np.abs(v - np.median(v))) * 1.4826
        for b in (med - N_MADS * mad, med + N_MADS * mad):
            a_.axvline(b, c="r", ls="--")
    ax[1].axvline(np.log1p(MIN_GENES), c="k", ls=":")
    fig.tight_layout()
    fig.savefig(FIG / "qc_metrics.png", dpi=110)
    plt.close(fig)
    rep["qc"] = dict(n_mads=N_MADS, min_genes=MIN_GENES,
                     outliers_counts=int(out_counts.sum()), outliers_genes=int(out_genes.sum()),
                     below_min_genes=int(low_genes.sum()), removed=int(adata.obs["qc_outlier"].sum()),
                     median_total_counts=float(adata.obs["total_counts"].median()),
                     median_genes=float(adata.obs["n_genes_by_counts"].median()))
    adata.obs[["qc_outlier", "total_counts", "n_genes_by_counts"]].to_csv(OUT / "qc_cells.csv")
    adata = adata[~adata.obs["qc_outlier"]].copy()
    n0 = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    rep["qc"].update(cells_kept=adata.n_obs, genes_kept=adata.n_vars, genes_removed=n0 - adata.n_vars)

    # ---------------------------------------------------------------- normalise, HVG
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=N_HVG)
    adata.var.loc[adata.var_names.isin(SEX_GENES), "highly_variable"] = False
    rep["hvg"] = dict(n=int(adata.var.highly_variable.sum()), flavor="seurat (log-CPM)",
                      contamination_markers_in_hvg=[g for gs in CONTAM.values() for g in gs
                                                    if g in adata.var_names and adata.var.loc[g, "highly_variable"]])
    sc.pl.highly_variable_genes(adata, show=False, save="_hvg.png")

    # ---------------------------------------------------------------- PCA + number of PCs
    hv = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=50, svd_solver="arpack", random_state=SEED)
    evr = hv.uns["pca"]["variance_ratio"]
    Xs = hv.X if not sparse.issparse(hv.X) else hv.X.toarray()
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(5):
        Xp = np.column_stack([rng.permutation(Xs[:, j]) for j in range(Xs.shape[1])])
        null.append(PCA(n_components=50, svd_solver="randomized", random_state=SEED).fit(Xp).explained_variance_ratio_)
    null = np.quantile(np.array(null), 0.95, axis=0)
    n_pa = int(np.argmax(evr <= null)) if np.any(evr <= null) else 50
    n_pcs = int(np.clip(n_pa, 10, 50))
    fig, a_ = plt.subplots(figsize=(7, 4))
    a_.plot(range(1, 51), evr, "o-", ms=3, label="data")
    a_.plot(range(1, 51), null, "r--", label="shuffled (95th pct)")
    a_.axvline(n_pcs + 0.5, c="k")
    a_.set_yscale("log")
    a_.set_xlabel("PC")
    a_.set_ylabel("variance ratio")
    a_.set_title(f"PCA on {N_HVG} HVGs: parallel analysis keeps {n_pa}; using {n_pcs}")
    a_.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pca_scree.png", dpi=110)
    plt.close(fig)
    adata.obsm["X_pca"] = hv.obsm["X_pca"]
    adata.uns["pca"] = hv.uns["pca"]
    adata.varm["PCs"] = np.zeros((adata.n_vars, 50))
    adata.varm["PCs"][adata.var.highly_variable.values] = hv.varm["PCs"]
    rep["pca"] = dict(n_parallel_analysis=n_pa, n_pcs_used=n_pcs, var_used=float(evr[:n_pcs].sum()))
    del hv, Xs

    # ---------------------------------------------------------------- graph, UMAP
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)

    # ---------------------------------------------------------------- Leiden over resolutions
    import igraph as ig
    G = adata.obsp["connectivities"].tocoo()
    m = G.row < G.col
    g = ig.Graph(n=adata.n_obs, edges=list(zip(G.row[m], G.col[m])), edge_attrs={"weight": G.data[m]})
    Y = adata.obsm["X_pca"][:, :n_pcs]
    sidx = rng.choice(adata.n_obs, min(3000, adata.n_obs), replace=False)
    rows = []
    for r in RESOLUTIONS:
        labs = []
        for s in range(N_SEEDS):
            sc.tl.leiden(adata, resolution=r, random_state=SEED + s, key_added="_tmp")
            labs.append(adata.obs["_tmp"].astype(int).values)
        lab = labs[0]
        adata.obs[f"leiden_r{r:g}"] = pd.Categorical(lab.astype(str))
        k = int(lab.max() + 1)
        rows.append(dict(resolution=r, k=k, min_cluster=int(np.bincount(lab).min()),
                         silhouette_pc=float(silhouette_score(Y[sidx], lab[sidx])) if k > 1 else np.nan,
                         modularity=float(g.modularity(lab.tolist(), weights="weight")),
                         seed_stability=float(np.mean([ARI(a, b) for a, b in itertools.combinations(labs, 2)])),
                         nmi_subclass=NMI(adata.obs.subclass, lab), ari_subclass=ARI(adata.obs.subclass, lab),
                         nmi_t_type=NMI(adata.obs.t_type, lab), ari_t_type=ARI(adata.obs.t_type, lab)))
    del adata.obs["_tmp"]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "leiden_resolution_scan.csv", index=False)
    ok = res[(res.seed_stability >= STABLE) & (res.k >= 3)]
    r_main = float(ok.sort_values("silhouette_pc").iloc[-1].resolution) if len(ok) else 0.5
    ok_fine = res[(res.seed_stability >= STABLE) & (res.resolution > r_main)]
    r_fine = float(ok_fine.resolution.max()) if len(ok_fine) else float(res.resolution.max())
    adata.obs["leiden"] = adata.obs[f"leiden_r{r_main:g}"]
    adata.obs["leiden_fine"] = adata.obs[f"leiden_r{r_fine:g}"]
    rep["leiden"] = dict(main_resolution=r_main, main_k=int(adata.obs.leiden.nunique()),
                         fine_resolution=r_fine, fine_k=int(adata.obs.leiden_fine.nunique()),
                         scan=res.round(3).to_dict("records"))
    fig, axs = plt.subplots(1, 4, figsize=(20, 3.6))
    for a_, (col, ttl) in zip(axs, (("k", "number of clusters"), ("silhouette_pc", f"silhouette ({n_pcs}-PC space)"),
                                    ("seed_stability", "seed stability (ARI)"), ("nmi_subclass", "NMI with Allen labels"))):
        a_.plot(res.resolution, res[col], "o-", label=col)
        if col == "nmi_subclass":
            a_.plot(res.resolution, res.nmi_t_type, "s--", label="nmi_t_type")
            a_.legend(fontsize=8)
        if col == "silhouette_pc":
            a2 = a_.twinx()
            a2.plot(res.resolution, res.modularity, "g:", label="modularity")
            a2.set_ylabel("modularity", color="g")
        a_.axvline(r_main, c="k", ls=":")
        a_.axvline(r_fine, c="grey", ls=":")
        a_.set_xscale("log")
        a_.set_xlabel("Leiden resolution")
        a_.set_title(ttl)
    fig.tight_layout()
    fig.savefig(FIG / "leiden_resolution_scan.png", dpi=110)
    plt.close(fig)

    # ---------------------------------------------------------------- UMAP figures
    top_t = adata.obs.t_type.value_counts().index[:20]
    adata.obs["t_type_top20"] = adata.obs.t_type.where(adata.obs.t_type.isin(top_t), "other")
    sc.pl.umap(adata, color=["leiden", "leiden_fine", "subclass", "t_type_top20"], ncols=2, wspace=0.45,
               legend_fontsize=7, show=False, save="_clusters_labels.png")
    sc.pl.umap(adata, color=["transcriptomics_batch", "ephys_era", "biological_sex", "full_genotype"], ncols=2,
               wspace=0.6, legend_fontsize=5, show=False, save="_confounds_categorical.png")
    sc.pl.umap(adata, color=["log1p_total_counts", "n_genes_by_counts", "contam_nonneuronal", "contam_excit_log1pcpm",
                             "cell_soma_normalized_depth", "pct_counts_ribo"], ncols=3, show=False,
               save="_confounds_continuous.png")
    sc.pl.umap(adata, color=["Pvalb", "Sst", "Vip", "Lamp5", "Sncg", "Serpinf1", "Chodl", "Calb2", "Ndnf"],
               ncols=3, use_raw=True, show=False, save="_markers.png")

    # ---------------------------------------------------------------- markers
    sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True, pts=True)
    mk = sc.get.rank_genes_groups_df(adata, None)
    mk.to_csv(OUT / "markers_leiden_wilcoxon.csv", index=False)
    top = mk[mk.pvals_adj < 0.05].sort_values(["group", "scores"], ascending=[True, False]).groupby("group").head(5)
    rep["markers_top5"] = top.groupby("group")["names"].apply(list).to_dict()
    sc.pl.rank_genes_groups_dotplot(adata, n_genes=5, show=False, save="_leiden_top5.png")
    sc.pl.dotplot(adata, [g for g in CANONICAL if g in adata.raw.var_names], groupby="leiden", use_raw=True,
                  show=False, save="_canonical_markers_leiden.png")
    sc.pl.dotplot(adata, [g for g in CANONICAL if g in adata.raw.var_names], groupby="subclass", use_raw=True,
                  show=False, save="_canonical_markers_subclass.png")

    # ---------------------------------------------------------------- composition + confounds
    for col in ("leiden", "leiden_fine"):
        ct = pd.crosstab(adata.obs[col], adata.obs.subclass)
        ct.to_csv(OUT / f"crosstab_{col}_subclass.csv")
    ct = pd.crosstab(adata.obs.leiden, adata.obs.subclass)
    frac = ct.div(ct.sum(1), axis=0)
    fig, a_ = plt.subplots(figsize=(1 + 0.8 * ct.shape[1], 0.5 * ct.shape[0] + 1.5))
    a_.imshow(frac.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    a_.set_xticks(range(ct.shape[1]))
    a_.set_xticklabels(ct.columns, rotation=45, ha="right")
    a_.set_yticks(range(ct.shape[0]))
    a_.set_yticklabels([f"{i} (n={n})" for i, n in zip(ct.index, ct.sum(1))])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            a_.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=7,
                    color="w" if frac.values[i, j] < 0.5 else "k")
    a_.set_title("Leiden cluster x Allen subclass (row fraction; counts)")
    fig.tight_layout()
    fig.savefig(FIG / "composition_leiden_subclass.png", dpi=110)
    plt.close(fig)

    conf_cat = ["subclass", "t_type", "transcriptomics_batch", "donor_id", "full_genotype", "biological_sex",
                "ephys_era", "structure"]
    conf_num = ["log1p_total_counts", "n_genes_by_counts", "contam_nonneuronal", "contam_excit_log1pcpm",
                "cell_soma_normalized_depth", "pct_counts_ribo"]
    w = adata.uns["pca"]["variance_ratio"][:10]
    crow = []
    for c in conf_cat + conf_num:
        x = adata.obs[c]
        if c in conf_num:
            xv = pd.to_numeric(x, errors="coerce").values
            r2 = [np.corrcoef(xv[np.isfinite(xv)], Y[np.isfinite(xv), j])[0, 1] ** 2 for j in range(10)]
            nmi = NMI(pd.qcut(x, 5, duplicates="drop").astype(str), adata.obs.leiden)
        else:
            r2 = [eta2(Y[:, j], x) for j in range(10)]
            nmi = NMI(x.astype(str), adata.obs.leiden)
        crow.append(dict(variable=c, weighted_r2_pc1_10=float(np.nansum(np.clip(r2, 0, None) * w) / w.sum()),
                         nmi_with_leiden=float(nmi), **{f"PC{j + 1}": r for j, r in enumerate(r2)}))
    conf = pd.DataFrame(crow).sort_values("weighted_r2_pc1_10", ascending=False)
    conf.to_csv(OUT / "confounds.csv", index=False)
    rep["confounds"] = conf[["variable", "weighted_r2_pc1_10", "nmi_with_leiden"]].round(3).to_dict("records")

    # ---------------------------------------------------------------- save
    for c in adata.obs.columns:
        if adata.obs[c].dtype == object:
            adata.obs[c] = adata.obs[c].astype(str)
    adata.write_h5ad(OUT / "patchseq_rna_processed.h5ad", compression="gzip")
    adata.obs[["specimen_id", "leiden", "leiden_fine", "subclass", "t_type"]].assign(
        umap1=adata.obsm["X_umap"][:, 0], umap2=adata.obsm["X_umap"][:, 1]).to_csv(OUT / "rna_clusters.csv")
    pd.DataFrame(adata.obsm["X_pca"][:, :n_pcs], index=adata.obs_names,
                 columns=[f"PC{i + 1}" for i in range(n_pcs)]).assign(specimen_id=adata.obs.specimen_id.values) \
        .to_csv(OUT / "rna_pc_scores.csv")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("leiden",)}, indent=1, default=str)[:4000])
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
