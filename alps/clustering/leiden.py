"""
Leiden on the UMAP graph at a fixed number of clusters, k = 3..7, compared with
PCA-space Ward at the same k.

For each signal (and joint), on the 10 PC scores:
  - UMAP (n_neighbors=30) is fitted with 5 seeds; for each seed and each target k,
    the Leiden resolution is found by bisection (log scale, 1e-4..3) so that the
    partition has exactly k clusters (nearest k recorded if not reachable);
  - quality per k, for Leiden (seed 0) and for Ward at the same k:
      modularity      Newman modularity (resolution 1) of the partition on the
                      seed-0 UMAP graph: the objective graph clustering optimises
      silhouette_pc   silhouette in the 10-PC space (same 3,000-neuron subsample
                      for both methods)
      stability       Leiden: mean pairwise ARI across the 5 seeds;
                      Ward: bootstrap ARI from k_selection.csv
      nmi_subclass / nmi_t_type
      min_cluster

    python -m alps.clustering.leiden

The paper uses the Leiden partitions with k = 5 (rheo+40) and k = 7 (rheobase):
clusters/<signal>/leiden_k_assignments.csv, columns leiden_k5 / leiden_k7.
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.metrics import silhouette_score

from ..ephys.common import OUT_DIR, json_default
from ..paths import TAG
from .embedding import SEED, SIGNALS, fig_composition, ward_labels

N_SEEDS = 5
NAMES = {"ls_rheo": "LS rheo", "ls_rheo40": "LS rheo+40", "ramp": "Ramp", "joint": "Joint"}


def umap_fit(Y, seed):
    import umap
    return umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=seed).fit(Y)

K_TARGETS = range(3, 8)
N_SIL = 3000


def to_igraph(graph):
    import igraph as ig
    g = graph.tocoo()
    m = g.row < g.col
    return ig.Graph(n=graph.shape[0], edges=list(zip(g.row[m], g.col[m])), edge_attrs={"weight": g.data[m]})


def leiden_at(G, res, seed):
    import leidenalg
    p = leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                 resolution_parameter=res, seed=seed)
    return np.array(p.membership)


def leiden_k(G, k, seed, iters=40):
    lo, hi = np.log10(1e-4), np.log10(3.0)
    best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        lab = leiden_at(G, 10 ** mid, seed)
        n = lab.max() + 1
        if best is None or abs(n - k) < abs(best[1] - k):
            best = (lab, n, 10 ** mid)
        if n == k:
            return lab, n, 10 ** mid
        if n < k:
            lo = mid
        else:
            hi = mid
    return best


def analyse(name, clu_dir, rng):
    a = pd.read_csv(clu_dir / "assignments.csv")
    Y = pd.read_csv(clu_dir / "pc_scores.csv").drop(columns="specimen_id").values
    n = len(Y)
    fits = [umap_fit(Y, SEED + s) for s in range(N_SEEDS)]
    graphs = [to_igraph(f.graph_) for f in fits]
    G0 = graphs[0]
    sidx = rng.choice(n, min(n, N_SIL), replace=False)
    ward = ward_labels(Y, K_TARGETS)
    kw = pd.read_csv(clu_dir / "k_selection.csv").set_index("k")
    sub, tt = a["subclass"].astype(str).values, a["t_type"].astype(str).values

    rows, labs_out = [], {}
    for k in K_TARGETS:
        per_seed = [leiden_k(Gs, k, SEED + s) for s, Gs in enumerate(graphs)]
        lab0, n0, res0 = per_seed[0]
        labs_out[f"leiden_k{k}"] = lab0
        labs_out[f"ward_k{k}"] = ward[k]
        stab = float(np.mean([ARI(x[0], y[0]) for x, y in itertools.combinations(per_seed, 2)]))
        for method, lab, extra in (("Leiden (UMAP graph)", lab0, dict(resolution=res0, k_obtained=int(n0),
                                                                      k_per_seed=[int(p[1]) for p in per_seed],
                                                                      stability=stab)),
                                   ("Ward (PCA space)", ward[k], dict(resolution=np.nan, k_obtained=k,
                                                                      stability=float(kw.loc[k, "stability_ari"])))):
            rows.append(dict(signal=name, method=method, k=k,
                             modularity=float(G0.modularity(lab.tolist(), weights="weight")),
                             silhouette_pc=float(silhouette_score(Y[sidx], lab[sidx])),
                             nmi_subclass=NMI(sub, lab), nmi_t_type=NMI(tt, lab),
                             nmi_era=NMI(a["era"].astype(str).values, lab),
                             min_cluster=int(np.bincount(lab).min()), **extra))
        print(name, k, rows[-2]["k_obtained"], round(rows[-2]["modularity"], 3), round(rows[-2]["silhouette_pc"], 3),
              round(stab, 3), "| ward", round(rows[-1]["modularity"], 3), round(rows[-1]["silhouette_pc"], 3), flush=True)
    q = pd.DataFrame(rows)
    q.to_csv(clu_dir / "leiden_k_quality.csv", index=False)
    pd.DataFrame(dict(specimen_id=a["specimen_id"], **labs_out)).to_csv(clu_dir / "leiden_k_assignments.csv", index=False)

    # UMAP panels, k = 3..7, Leiden
    fig, axes = plt.subplots(2, 5, figsize=(26, 10))
    for j, k in enumerate(K_TARGETS):
        for i, (key, ttl) in enumerate(((f"leiden_k{k}", "Leiden"), (f"ward_k{k}", "PCA-Ward"))):
            ax = axes[i, j]
            lab = labs_out[key]
            for c in np.unique(lab):
                m = lab == c
                ax.scatter(a.umap1[m], a.umap2[m], s=2, color=plt.cm.tab10.colors[c % 10], label=f"C{c} ({m.sum()})")
            r = q[(q.k == k) & (q.method.str.startswith(ttl.split("-")[-1] if ttl != "Leiden" else "Leiden"))].iloc[0]
            ax.set_title(f"{ttl} k={k}: Q={r.modularity:.2f}, sil={r.silhouette_pc:.2f}, stab={r.stability:.2f}", fontsize=9)
            ax.legend(fontsize=6, markerscale=4)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{NAMES[name]}: Leiden (top) vs PCA-Ward (bottom) for k = 3..7, on the displayed UMAP")
    fig.tight_layout()
    fig.savefig(clu_dir / "leiden_k3to7_umap.png", dpi=95)
    plt.close(fig)
    return q, labs_out, a


def quality_figure(q, path):
    metrics = (("silhouette_pc", "silhouette (10-PC space)"), ("modularity", "modularity (UMAP graph)"),
               ("stability", "stability (ARI: Leiden seeds / Ward bootstrap)"), ("nmi_subclass", "NMI with subclass"),
               ("nmi_t_type", "NMI with t-type"))
    sigs = list(q.signal.unique())
    fig, axes = plt.subplots(len(sigs), len(metrics), figsize=(4.2 * len(metrics), 3.0 * len(sigs)), squeeze=False)
    for i, s in enumerate(sigs):
        for j, (m, lbl) in enumerate(metrics):
            ax = axes[i, j]
            for meth, style in (("Leiden (UMAP graph)", "o-"), ("Ward (PCA space)", "s--")):
                d = q[(q.signal == s) & (q.method == meth)]
                ax.plot(d.k, d[m], style, label=meth)
            if i == 0:
                ax.set_title(lbl, fontsize=10)
            if j == 0:
                ax.set_ylabel(NAMES[s])
            ax.set_xticks(list(K_TARGETS))
            if i == len(sigs) - 1:
                ax.set_xlabel("k")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-tag", default=TAG)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    clu = OUT_DIR / a.out_tag / "clusters"
    rng = np.random.default_rng(SEED)
    qs = []
    for s in list(SIGNALS) + ["joint"]:
        q, labs, asg = analyse(s, clu / s, rng)
        qs.append(q)
        for k in K_TARGETS:
            fig_composition(labs[f"leiden_k{k}"], asg[["subclass", "era"]],
                            f"{NAMES[s]}: Leiden k={k} composition", clu / s / f"composition_leiden_k{k}.png")
    Q = pd.concat(qs, ignore_index=True)
    Q.to_csv(clu / "leiden_k_quality_all.csv", index=False)
    quality_figure(Q, clu / "leiden_k_quality.png")
    print(json.dumps(Q.drop(columns=["k_per_seed"], errors="ignore").round(3).to_dict("records")[:4], default=json_default))


if __name__ == "__main__":
    main()
