"""
Stage 05a: feature preprocessing, PCA embedding, UMAP, and diagnostic clustering per signal,
with confound checks and figures (stage 05b, alps.clustering.leiden, gives the regimes).

Pipeline per signal (ls_rheo, ls_rheo40, ramp):
  1. features = F1, F2hj, F2sp, F3, F3vec columns; drop > 30 % missing and
     near-constant columns (one value in > 95 % of rows);
  2. rank-Gauss transform per column (robust to skew and outliers), median (= 0)
     imputation;
  3. prune |rho| > 0.9 greedily, keeping the less-missing column;
  4. block weighting: each family's columns are scaled by 1/sqrt(n columns), so
     every family carries the same total variance;
  5. PCA to 90 % variance, at most 10 PCs;
  6. Ward and GMM for k = 2..12; silhouette, BIC and bootstrap stability (ARI of
     Ward on 80 % subsamples vs the full fit). k = highest silhouette among k with
     stability >= 0.75 (fallback: most stable k);
  7. confounds: adjusted R^2 / eta^2 of each PC; cluster ARI/NMI vs permutation;
     era residualised and era-stratified re-clustering;
  8. UMAP (display only) coloured by cluster, era, subclass and t-type.
Joint: neurons with all three signals; per-signal PC blocks, each scaled to unit
total variance, concatenated, then steps 5-8.

    python -m alps.clustering.embedding

Outputs used downstream: clusters/<signal>/pc_scores.csv (the 10 components) and
clusters/<signal>/assignments.csv (era, type, t-type, UMAP coordinates). The Ward/GMM
clusters computed here are diagnostics; the paper's regimes come from alps.clustering.leiden.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import kruskal, norm, rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from ..ephys.common import OUT_DIR, json_default, load_metadata, load_npz
from ..paths import TAG

SEED = 0
FAMILIES = ("F1", "F2hj", "F2sp", "F3", "F3vec")
SIGNALS = ("ls_rheo", "ls_rheo40", "ramp")
K_RANGE = range(2, 13)
MAX_MISSING = 0.30
MAX_MODE_SHARE = 0.95
CORR_PRUNE = 0.90
PCA_VAR = 0.90
PCA_MAX = 10
N_BOOT = 20
BOOT_FRAC = 0.8
STABLE_ARI = 0.75
N_PERM = 200
SUBCLASS_COLORS = {"Sst": "#ff7f0e", "Pvalb": "#d62728", "Vip": "#9467bd", "Lamp5": "#2ca02c",
                   "Sncg": "#e377c2", "Serpinf1": "#8c564b", "NA": "#bbbbbb"}


# ---------------------------------------------------------------- preprocessing
def family(c: str) -> str:
    return c.split("__")[0]


def rank_gauss(x: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=x.index)
    ok = x.notna()
    n = ok.sum()
    if n:
        out[ok] = norm.ppf((rankdata(x[ok]) - 0.5) / n)
    return out


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    cols = [c for c in df.columns if family(c) in FAMILIES]
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    log: Dict[str, object] = {"n_raw": len(cols)}
    miss = X.isna().mean()
    X = X.loc[:, miss <= MAX_MISSING]
    log["n_after_missing"] = X.shape[1]
    mode_share = X.apply(lambda s: s.value_counts(normalize=True, dropna=True).iloc[0]
                         if s.notna().any() else 1.0)
    X = X.loc[:, mode_share <= MAX_MODE_SHARE]
    log["n_after_constant"] = X.shape[1]
    Z = X.apply(rank_gauss).fillna(0.0)
    order = X.isna().mean().sort_values(kind="stable").index
    Z = Z[order]
    C = np.abs(np.corrcoef(Z.values.T))
    keep: List[int] = []
    for j in range(Z.shape[1]):
        if all(C[j, k] <= CORR_PRUNE for k in keep):
            keep.append(j)
    Z = Z.iloc[:, keep]
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    log["n_after_prune"] = Z.shape[1]
    fam_n = pd.Series([family(c) for c in Z.columns]).value_counts().to_dict()
    log["per_family"] = fam_n
    w = np.array([1 / np.sqrt(fam_n[family(c)]) for c in Z.columns])
    return Z * w, log


def pca_scores(Zw: pd.DataFrame) -> Tuple[np.ndarray, PCA]:
    p = PCA(random_state=SEED).fit(Zw.values)
    n = int(min(PCA_MAX, np.searchsorted(np.cumsum(p.explained_variance_ratio_), PCA_VAR) + 1))
    p = PCA(n_components=n, random_state=SEED).fit(Zw.values)
    return p.transform(Zw.values), p


# ---------------------------------------------------------------- clustering
def ward_labels(Y: np.ndarray, ks) -> Dict[int, np.ndarray]:
    L = linkage(Y, "ward")
    return {k: fcluster(L, k, "maxclust") - 1 for k in ks}


def choose_k(Y: np.ndarray, rng: np.random.Generator) -> Tuple[int, pd.DataFrame, Dict[int, np.ndarray]]:
    full = ward_labels(Y, K_RANGE)
    sub = min(len(Y), 3000)
    sidx = rng.choice(len(Y), sub, replace=False)
    rows = []
    stab = {k: [] for k in K_RANGE}
    for _ in range(N_BOOT):
        idx = rng.choice(len(Y), int(BOOT_FRAC * len(Y)), replace=False)
        lb = ward_labels(Y[idx], K_RANGE)
        for k in K_RANGE:
            stab[k].append(ARI(full[k][idx], lb[k]))
    for k in K_RANGE:
        gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=SEED).fit(Y)
        rows.append(dict(k=k, silhouette=silhouette_score(Y[sidx], full[k][sidx]),
                         stability_ari=float(np.mean(stab[k])), stability_sd=float(np.std(stab[k])),
                         gmm_bic=gm.bic(Y), gmm_vs_ward_ari=ARI(full[k], gm.predict(Y)),
                         min_cluster=int(np.bincount(full[k]).min())))
    curves = pd.DataFrame(rows)
    min_size = max(10, int(0.01 * len(Y)))
    ok = curves[(curves["stability_ari"] >= STABLE_ARI) & (curves["min_cluster"] >= min_size)]
    k = int(ok.sort_values("silhouette").iloc[-1]["k"]) if len(ok) else \
        int(curves.sort_values("stability_ari").iloc[-1]["k"])
    return k, curves, full


# ---------------------------------------------------------------- confounds
def adj_r2_numeric(y: np.ndarray, x: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    n = ok.sum()
    if n < 20 or np.std(x[ok]) == 0:
        return np.nan
    r2 = np.corrcoef(x[ok], y[ok])[0, 1] ** 2
    return float(1 - (1 - r2) * (n - 1) / (n - 2))


def adj_eta2(y: np.ndarray, g: pd.Series, min_group: int = 5) -> float:
    g = g.astype("object").where(g.notna(), "NA").astype(str)
    counts = g.value_counts()
    g = g.where(g.map(counts) >= min_group, "_other")
    ok = np.isfinite(y)
    y, g = y[ok], g[ok].values
    n, levels = len(y), pd.unique(g)
    k = len(levels)
    if k < 2 or n <= k:
        return np.nan
    ss_t = ((y - y.mean()) ** 2).sum()
    ss_b = sum(((y[g == l].mean() - y.mean()) ** 2) * (g == l).sum() for l in levels)
    eta2 = ss_b / ss_t
    return float(1 - (1 - eta2) * (n - 1) / (n - k))


def assoc_with_perm(labels: np.ndarray, g: pd.Series, rng) -> Dict[str, float]:
    g = pd.Series(g).astype("object").where(pd.Series(g).notna(), "NA").astype(str).values
    ari, nmi = ARI(g, labels), NMI(g, labels)
    perm = np.array([NMI(g, rng.permutation(labels)) for _ in range(N_PERM)])
    return dict(ari=ari, nmi=nmi, nmi_perm_mean=float(perm.mean()), nmi_perm_p95=float(np.quantile(perm, 0.95)),
                nmi_excess=float(nmi - perm.mean()), p_perm=float((np.sum(perm >= nmi) + 1) / (N_PERM + 1)))


CATEGORICAL = ("era", "transcriptomics_batch", "donor_id", "biological_sex", "structure",
               "full_genotype", "subclass", "t_type")


def confound_frame(df: pd.DataFrame, meta: pd.DataFrame, sel: pd.DataFrame, kind: str) -> pd.DataFrame:
    """One row per neuron, aligned to df. Variables absent from df (e.g. the joint
    table) come out as NaN."""
    m = df[["specimen_id"]].merge(meta, on="specimen_id", how="left").merge(sel, on="specimen_id", how="left")

    def num(src: pd.DataFrame, c: str) -> np.ndarray:
        return pd.to_numeric(src[c], errors="coerce").values if c in src else np.full(len(src), np.nan)

    out = pd.DataFrame(index=df.index)
    out["era"] = (df["meta__era"] if kind == "ramp" else m["era_ls"]).values
    for c in ("transcriptomics_batch", "donor_id", "biological_sex", "structure", "full_genotype"):
        out[c] = m[c].astype(str).where(m[c].notna(), np.nan).values
    out["age_days"] = pd.to_numeric(m["age"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").values
    out["soma_depth"] = num(m, "cell_soma_normalized_depth")
    out["fs_orig"] = num(df, "meta__fs_orig")
    out["baseline_mV"] = num(df, "meta__baseline_mV")
    if kind == "ramp":
        out["recorded_after_first_spike_s"] = num(df, "meta__recorded_after_first_spike_s")
        out["trimmed_fill_s"] = num(df, "meta__trimmed_fill_s")
    else:
        out["pre_noise_dv_std"] = num(df, "meta__pre__dv_std")
        out["ladder_spacing_pA"] = num(m, "ladder_spacing_pA")
        out["rheo40_offset_pA"] = num(m, "rheo40_offset_pA")
        out["amp_pA"] = num(df, "meta__amp_pA")
    return out.loc[:, out.notna().any()]


BIOLOGY = ("subclass", "t_type")


def confound_tables(Y: np.ndarray, pca: PCA, labels: np.ndarray, conf: pd.DataFrame,
                    bio: pd.DataFrame, rng) -> Tuple[pd.DataFrame, pd.DataFrame]:
    w = pca.explained_variance_ratio_[:Y.shape[1]]
    rows, crow = [], []
    allv = pd.concat([conf, bio], axis=1)
    for name in allv.columns:
        g = allv[name]
        numeric = name not in CATEGORICAL and pd.api.types.is_numeric_dtype(g) and g.nunique() > 12
        r2 = [adj_r2_numeric(Y[:, j], g.values.astype(float)) if numeric else adj_eta2(Y[:, j], g)
              for j in range(Y.shape[1])]
        r2c = np.clip(np.nan_to_num(r2), 0, None)
        rows.append(dict(variable=name, kind="biology" if name in BIOLOGY else "confound",
                         type="numeric" if numeric else "categorical",
                         n_levels=int(g.nunique()), weighted_adj_r2=float(np.sum(w * r2c) / np.sum(w)),
                         **{f"PC{j + 1}": r for j, r in enumerate(r2)}))
        gg = pd.qcut(g, 5, duplicates="drop").astype(str) if numeric else g
        crow.append(dict(variable=name, kind="biology" if name in BIOLOGY else "confound",
                         **assoc_with_perm(labels, gg, rng)))
    return (pd.DataFrame(rows).sort_values("weighted_adj_r2", ascending=False),
            pd.DataFrame(crow).sort_values("nmi_excess", ascending=False))


# ---------------------------------------------------------------- figures
def umap_embed(Y: np.ndarray) -> np.ndarray:
    import umap
    return umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(Y)


def cat_colors(values: pd.Series, palette=None, top: int = 20) -> Tuple[List, Dict]:
    vc = values.value_counts()
    cats = list(vc.index[:top])
    cmap = plt.cm.tab20.colors
    lut = {c: (palette.get(c) if palette and c in palette else cmap[i % 20]) for i, c in enumerate(cats)}
    cols = [lut.get(v, "#dddddd") for v in values]
    return cols, lut


def fig_umap(U: np.ndarray, labels: np.ndarray, info: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    k = labels.max() + 1
    for c in range(k):
        m = labels == c
        ax[0].scatter(U[m, 0], U[m, 1], s=3, color=plt.cm.tab10.colors[c % 10], label=f"C{c} (n={m.sum()})")
    ax[0].legend(markerscale=4, fontsize=8)
    ax[0].set_title("clusters")
    cols, lut = cat_colors(info["subclass"], SUBCLASS_COLORS)
    ax[1].scatter(U[:, 0], U[:, 1], s=3, c=cols)
    for c_, col in lut.items():
        ax[1].scatter([], [], color=col, label=f"{c_} (n={(info['subclass'] == c_).sum()})")
    ax[1].legend(markerscale=2, fontsize=8)
    ax[1].set_title("t-type subclass")
    era_col = info["era"].map({"new": "#1f77b4", "old": "#ff7f0e"}).fillna("#cccccc")
    ax[2].scatter(U[:, 0], U[:, 1], s=3, c=era_col)
    for e, col in (("new", "#1f77b4"), ("old", "#ff7f0e")):
        ax[2].scatter([], [], color=col, label=f"{e} (n={(info['era'] == e).sum()})")
    ax[2].legend(markerscale=2, fontsize=8)
    ax[2].set_title("protocol era")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_umap_ttype(U: np.ndarray, info: pd.DataFrame, title: str, path: Path) -> None:
    subs = [s for s in ("Sst", "Pvalb", "Vip", "Lamp5", "Sncg", "Serpinf1") if (info["subclass"] == s).sum() >= 10]
    n = len(subs)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 6 * nrow), squeeze=False)
    for a, s in zip(axes.flat, subs):
        a.scatter(U[:, 0], U[:, 1], s=2, c="#e5e5e5")
        m = (info["subclass"] == s).values
        tt = info.loc[m, "t_type"]
        cols, lut = cat_colors(tt, top=12)
        a.scatter(U[m, 0], U[m, 1], s=5, c=cols)
        for c_, col in lut.items():
            a.scatter([], [], color=col, label=f"{c_} ({(tt == c_).sum()})")
        a.legend(fontsize=6.5, markerscale=2, loc="best")
        a.set_title(f"{s}: t-types (top 12; grey = other)")
        a.set_xticks([])
        a.set_yticks([])
    for a in list(axes.flat)[n:]:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_selection(curves: pd.DataFrame, k: int, title: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].plot(curves.k, curves.silhouette, "o-")
    ax[0].set_title("silhouette (Ward)")
    ax[1].errorbar(curves.k, curves.stability_ari, curves.stability_sd, fmt="o-")
    ax[1].axhline(STABLE_ARI, ls="--", c="r", lw=0.8)
    ax[1].set_title("bootstrap stability (ARI, 80 %)")
    ax[2].plot(curves.k, curves.gmm_bic, "o-")
    ax[2].set_title("GMM BIC")
    for a in ax:
        a.axvline(k, c="k", ls=":", lw=0.8)
        a.set_xlabel("k")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_composition(labels: np.ndarray, info: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5), gridspec_kw=dict(width_ratios=[2, 1, 3]))
    for a, col in zip(ax[:2], ("subclass", "era")):
        ct = pd.crosstab(labels, info[col])
        frac = ct.div(ct.sum(1), axis=0)
        im = a.imshow(frac.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        a.set_xticks(range(ct.shape[1]))
        a.set_xticklabels(ct.columns, rotation=45, ha="right")
        a.set_yticks(range(ct.shape[0]))
        a.set_yticklabels([f"C{i} (n={n})" for i, n in zip(ct.index, ct.sum(1))])
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                a.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=7,
                       color="w" if frac.values[i, j] < 0.5 else "k")
        a.set_title(f"cluster x {col} (row fraction; counts)")
    plt.colorbar(im, ax=ax[1])
    # subclass x cluster, column fraction (where each subclass goes)
    ct = pd.crosstab(info["subclass"], labels)
    frac = ct.div(ct.sum(1), axis=0)
    ax[2].imshow(frac.values, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax[2].set_yticks(range(ct.shape[0]))
    ax[2].set_yticklabels([f"{s} (n={n})" for s, n in zip(ct.index, ct.sum(1))])
    ax[2].set_xticks(range(ct.shape[1]))
    ax[2].set_xticklabels([f"C{c}" for c in ct.columns])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax[2].text(j, i, f"{frac.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="w" if frac.values[i, j] < 0.5 else "k")
    ax[2].set_title("subclass -> cluster (row fraction)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def top_features(df: pd.DataFrame, labels: np.ndarray, n: int = 25) -> pd.DataFrame:
    cols = [c for c in df.columns if family(c) in FAMILIES]
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        groups = [x[labels == k].dropna().values for k in np.unique(labels)]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) < 2 or x.nunique() < 3:
            continue
        try:
            h = kruskal(*groups).statistic
        except ValueError:
            continue
        eps2 = h / (len(x.dropna()) - 1)
        rows.append(dict(feature=c, epsilon2=eps2))
    if not rows:
        return pd.DataFrame(columns=["feature", "epsilon2"])
    return pd.DataFrame(rows).sort_values("epsilon2", ascending=False).head(n)


def fig_top_features(df: pd.DataFrame, labels: np.ndarray, tf: pd.DataFrame, title: str, path: Path) -> None:
    feats = tf["feature"].tolist()
    Z = df[feats].apply(pd.to_numeric, errors="coerce").apply(rank_gauss)
    med = Z.groupby(labels).median()
    fig, ax = plt.subplots(figsize=(1.0 + 0.45 * len(med), 0.3 * len(feats) + 1.5))
    im = ax.imshow(med.T.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f"{f}  (e2={e:.2f})" for f, e in zip(feats, tf["epsilon2"])], fontsize=7)
    ax.set_xticks(range(len(med)))
    ax.set_xticklabels([f"C{c}" for c in med.index])
    plt.colorbar(im, ax=ax, label="median rank-Gauss score")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_medoid_traces(signal: str, Y: np.ndarray, labels: np.ndarray, df: pd.DataFrame,
                      sel: pd.DataFrame, info: pd.DataFrame, path: Path) -> None:
    col = {"ls_rheo": "rheo_npz_path", "ls_rheo40": "rheo40_npz_path", "ramp": "ramp_npz_path"}[signal]
    k = labels.max() + 1
    fig, axes = plt.subplots(k, 1, figsize=(11, 1.9 * k), squeeze=False)
    s_idx = sel.set_index("specimen_id")
    for c, ax in zip(range(k), axes[:, 0]):
        m = np.flatnonzero(labels == c)
        cen = Y[m].mean(0)
        order = m[np.argsort(((Y[m] - cen) ** 2).sum(1))][:3]
        for j, i in enumerate(order):
            sid = int(df["specimen_id"].iloc[i])
            try:
                t, v, _, meta = load_npz(s_idx.loc[sid, col])
            except Exception:
                continue
            on = int(meta.get("onset_idx", 0))
            tt = t - t[on]
            if signal == "ramp":
                lat = float(df["meta__first_spike_latency_s"].iloc[i])
                msk = (tt > lat - 2.0) & (tt < lat + 1.0)
                tt = tt - lat
            else:
                msk = (tt > -0.1) & (tt < 1.1)
            ax.plot(tt[msk], v[msk] + 120 * j, lw=0.4, c=plt.cm.tab10.colors[c % 10])
            ax.text(tt[msk][0], v[msk][0] + 120 * j + 10,
                    f"{sid} {info['t_type'].iloc[i]} ({info['era'].iloc[i]})", fontsize=6)
        ax.set_ylabel(f"C{c}\n(n={len(m)})")
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("s from first spike" if signal == "ramp" else "s from step onset")
    fig.suptitle(f"{signal}: 3 neurons nearest each cluster centre (PC space)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- driver
def analyse(name: str, Y: np.ndarray, pca: PCA, df: pd.DataFrame, info: pd.DataFrame,
            conf: pd.DataFrame, Zw: pd.DataFrame, out: Path, sel: pd.DataFrame,
            raw_for_top: pd.DataFrame, rng, kind: str, prep_log=None) -> Dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    k, curves, full = choose_k(Y, rng)
    labels = full[k]
    curves.to_csv(out / "k_selection.csv", index=False)
    gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=SEED).fit(Y)
    k_bic = int(curves.sort_values("gmm_bic").iloc[0]["k"])

    bio = info[["subclass", "t_type"]].reset_index(drop=True)
    conf = conf.reset_index(drop=True)
    pc_tab, cl_tab = confound_tables(Y, pca, labels, conf, bio, rng)
    pc_tab.to_csv(out / "confounds_pc_r2.csv", index=False)
    cl_tab.to_csv(out / "confounds_cluster_assoc.csv", index=False)

    # era handling
    era = info["era"].values
    era_res = {}
    if Zw is not None and len(np.unique(era[pd.notna(era)])) == 2:
        Zr = Zw.copy()
        for e in np.unique(era):
            m = era == e
            Zr.values[m] = Zw.values[m] - Zw.values[m].mean(0)
        Yr, pr = pca_scores(Zr)
        lr = ward_labels(Yr, [k])[k]
        era_res["residualised"] = dict(ari_vs_unresidualised=ARI(labels, lr), nmi_era=NMI(era, lr),
                                       nmi_subclass=NMI(info["subclass"].values, lr),
                                       n_pcs=int(Yr.shape[1]))
        for e in ("new", "old"):
            m = era == e
            if m.sum() < 100:
                continue
            Ye, pe = pca_scores(Zw[m])
            ke, ce, fe = choose_k(Ye, rng)
            era_res[f"stratified_{e}"] = dict(n=int(m.sum()), k=ke,
                                              silhouette=float(ce.set_index("k").loc[ke, "silhouette"]),
                                              stability=float(ce.set_index("k").loc[ke, "stability_ari"]),
                                              nmi_subclass=NMI(info["subclass"].values[m], fe[ke]),
                                              nmi_subclass_at_main_k=NMI(info["subclass"].values[m],
                                                                         ward_labels(Ye, [k])[k]))
    else:
        Yr = None

    U = umap_embed(Y)
    pd.DataFrame(dict(specimen_id=df["specimen_id"].values, cluster=labels,
                      gmm_cluster=gm.predict(Y), umap1=U[:, 0], umap2=U[:, 1],
                      era=era, subclass=info["subclass"].values, t_type=info["t_type"].values)) \
        .to_csv(out / "assignments.csv", index=False)
    pd.DataFrame(Y, columns=[f"PC{j + 1}" for j in range(Y.shape[1])]) \
        .assign(specimen_id=df["specimen_id"].values).to_csv(out / "pc_scores.csv", index=False)

    ttl = f"{name}: n={len(Y)}, {Y.shape[1]} PCs, Ward k={k}"
    fig_umap(U, labels, info, ttl, out / "umap_clusters_subclass_era.png")
    fig_umap_ttype(U, info, f"{name}: UMAP by t-type within subclass", out / "umap_ttype.png")
    fig_selection(curves, k, f"{name}: choice of k", out / "k_selection.png")
    fig_composition(labels, info, f"{name}: cluster composition", out / "composition.png")
    if raw_for_top is not None:
        tf = top_features(raw_for_top, labels)
        tf.to_csv(out / "top_features.csv", index=False)
        fig_top_features(raw_for_top, labels, tf, f"{name}: top features by Kruskal epsilon^2",
                         out / "top_features.png")
    else:
        tf = pd.DataFrame()
    if kind in SIGNALS:
        fig_medoid_traces(kind, Y, labels, df, sel, info, out / "medoid_traces.png")

    rep = dict(signal=name, n=int(len(Y)), n_pcs=int(Y.shape[1]),
               pca_var_explained=float(pca.explained_variance_ratio_.sum()) if pca is not None else None,
               preprocessing=prep_log, k=k, k_gmm_bic=k_bic,
               silhouette=float(curves.set_index("k").loc[k, "silhouette"]),
               stability_ari=float(curves.set_index("k").loc[k, "stability_ari"]),
               gmm_vs_ward_ari_at_k=float(curves.set_index("k").loc[k, "gmm_vs_ward_ari"]),
               cluster_sizes=np.bincount(labels).tolist(),
               era_handling=era_res,
               top_confounds_pc=pc_tab.head(8)[["variable", "kind", "weighted_adj_r2"]].round(4).to_dict("records"),
               cluster_assoc=cl_tab[["variable", "kind", "ari", "nmi", "nmi_excess", "p_perm"]].round(4).to_dict("records"),
               top_features=tf.head(10)[["feature", "epsilon2"]].round(3).to_dict("records") if len(tf) else [],
               seeds=dict(seed=SEED, n_boot=N_BOOT, n_perm=N_PERM))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=json_default))
    print(json.dumps({kk: rep[kk] for kk in ("signal", "n", "n_pcs", "k", "k_gmm_bic", "silhouette",
                                             "stability_ari", "cluster_sizes")}, default=json_default), flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-tag", default=TAG)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    base = OUT_DIR / a.out_tag
    out_root = base / "clusters"
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    meta = load_metadata()
    meta["subclass"] = meta["subclass"].fillna("NA")
    meta["t_type"] = meta["t_type"].replace("", np.nan).fillna("NA")
    sel = pd.read_csv(base / "selection.csv")
    reports, blocks = {}, {}
    for s in SIGNALS:
        df = pd.read_csv(base / f"features_{s}.csv")
        if s == "ramp":
            df = df[pd.to_numeric(df["F3__n_spikes"], errors="coerce") >= 1]
        df = df.reset_index(drop=True)
        m = df[["specimen_id"]].merge(meta[["specimen_id", "subclass", "t_type"]], on="specimen_id", how="left")
        conf = confound_frame(df, meta, sel, "ramp" if s == "ramp" else "ls")
        info = pd.DataFrame(dict(subclass=m["subclass"].fillna("NA").values, t_type=m["t_type"].fillna("NA").values,
                                 era=conf["era"].values))
        Zw, log = preprocess(df)
        Y, pca = pca_scores(Zw)
        reports[s] = analyse(s, Y, pca, df, info, conf, Zw, out_root / s, sel, df, rng, s, log)
        blocks[s] = pd.DataFrame(Y / np.sqrt(Y.var(0).sum()), index=df["specimen_id"].values)

    # joint: neurons with all three signals; each block scaled to unit total variance
    common = sorted(set.intersection(*[set(b.index) for b in blocks.values()]))
    J = pd.concat([blocks[s].loc[common].add_prefix(f"{s}_") for s in SIGNALS], axis=1)
    dfj = pd.DataFrame(dict(specimen_id=common))
    m = dfj.merge(meta[["specimen_id", "subclass", "t_type"]], on="specimen_id", how="left")
    confj = confound_frame(dfj.assign(**{"meta__era": np.nan}), meta, sel, "ls")
    infoj = pd.DataFrame(dict(subclass=m["subclass"].fillna("NA").values, t_type=m["t_type"].fillna("NA").values,
                              era=confj["era"].values))
    pj = PCA(random_state=SEED).fit(J.values)
    nj = int(min(PCA_MAX, np.searchsorted(np.cumsum(pj.explained_variance_ratio_), PCA_VAR) + 1))
    pj = PCA(n_components=nj, random_state=SEED).fit(J.values)
    Yj = pj.transform(J.values)
    Zj = pd.DataFrame(J.values, columns=J.columns)
    reports["joint"] = analyse("joint (rheo + rheo40 + ramp)", Yj, pj, dfj, infoj, confj, Zj,
                               out_root / "joint", sel, None, rng, "joint",
                               dict(n_blocks=3, block_pcs={s: int(blocks[s].shape[1]) for s in SIGNALS}))
    (out_root / "summary.json").write_text(json.dumps(reports, indent=1, default=json_default))
    print("done", out_root)


if __name__ == "__main__":
    main()
