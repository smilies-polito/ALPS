"""
Simpler read-out of the cross-type coherence, from the per-type DE tables written by
alps.analysis.pairwise_de (no new DE is computed).

For each stimulus, pair of regimes (a, b) and pair of types (c1, c2):
  n_both / n_same   genes DE (q < 0.05) in both types / of those, with the same sign;
  p_sign            one-sided binomial test of n_same against 1/2; BH over all pairs;
  r_de              Pearson r of the effects (mean log-CPM a - b) over genes DE in at least one type;
  r_both            the same over genes DE in both types.
Sst-Vip deep dive: the shared DE genes of every rheo+40 regime pair, with channel flag.
GO: for every within-type contrast, genes up in a and up in b (q < 0.05, |log2 FC| >= 0.5),
hypergeometric enrichment against the tested genes; terms significant (FDR < 0.05) are then
compared across types for the same regime pair.

    python -m alps.analysis.cross_type
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from ..rna.go_enrich import enrich

from .common import OUT_ROOT

SRC = OUT_ROOT / "pairwise_de"
OUT = OUT_ROOT / "cross_type"
FDR = 0.05
LFC = 0.5 * np.log(2)          # effects are in natural-log CPM
NAMES = {"ls_rheo40__leiden_k5": {"C0": "regular", "C1": "fast-spiking", "C2": "transient",
                                  "C3": "strongly transient", "C4": "late-spiking"},
         "ls_rheo__leiden_k7": {"C0": "immediate single spike", "C1": "delayed single spike", "C2": "early burst",
                                "C3": "delayed repetitive", "C4": "sustained", "C5": "long latency",
                                "C6": "delayed short burst"}}
PAT = re.compile(r"de_(?P<clu>.+?)__(?P<a>C\d)_vs_(?P<b>C\d)__(?P<t>\w+)\.csv\.gz")


def load():
    de = {}
    for f in sorted(SRC.glob("de_*.csv.gz")):
        m = PAT.match(f.name)
        de[(m["clu"], m["a"], m["b"], m["t"])] = pd.read_csv(f, index_col=0)
    return de


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    de = load()
    chan = set(pd.read_csv(OUT_ROOT / "ion_channel_genes.csv").iloc[:, 0])

    # ---------------- sign agreement and correlation on DE genes
    rows = []
    keys = sorted({k[:3] for k in de})
    for clu, a, b in keys:
        types = [k[3] for k in de if k[:3] == (clu, a, b)]
        for t1, t2 in combinations(types, 2):
            d1, d2 = de[(clu, a, b, t1)], de[(clu, a, b, t2)]
            g = d1.index.intersection(d2.index)
            d1, d2 = d1.loc[g], d2.loc[g]
            s1, s2 = d1.q < FDR, d2.q < FDR
            both, either = s1 & s2, s1 | s2
            same = int((np.sign(d1.raw[both]) == np.sign(d2.raw[both])).sum())
            nb = int(both.sum())
            rows.append(dict(stimulus=clu.split("__")[0], a=a, b=b, regime_a=NAMES[clu][a], regime_b=NAMES[clu][b],
                             type1=t1, type2=t2, n_de1=int(s1.sum()), n_de2=int(s2.sum()), n_both=nb, n_same=same,
                             frac_same=same / nb if nb else np.nan,
                             p_sign=binomtest(same, nb, 0.5, alternative="greater").pvalue if nb else np.nan,
                             r_de=d1.raw[either].corr(d2.raw[either]) if either.sum() > 2 else np.nan,
                             r_both=d1.raw[both].corr(d2.raw[both]) if nb > 2 else np.nan,
                             shared_same=",".join(sorted(g[both & (np.sign(d1.raw) == np.sign(d2.raw))])),
                             shared_opposite=",".join(sorted(g[both & (np.sign(d1.raw) != np.sign(d2.raw))]))))
    S = pd.DataFrame(rows)
    ok = S.n_both > 0
    S.loc[ok, "q_sign"] = multipletests(S.loc[ok, "p_sign"], method="fdr_bh")[1]
    S.to_csv(OUT / "sign_agreement.csv", index=False)
    show = S[S.n_both >= 5].sort_values(["stimulus", "q_sign"])
    print(show[["stimulus", "regime_a", "regime_b", "type1", "type2", "n_de1", "n_de2", "n_both", "n_same",
                "p_sign", "q_sign", "r_de", "r_both"]].round(3).to_string(index=False))

    # ---------------- Sst-Vip deep dive (rheo+40)
    dd = []
    for (clu, a, b, t), d in de.items():
        if clu != "ls_rheo40__leiden_k5" or t not in ("Sst", "Vip"):
            continue
        other = de.get((clu, a, b, "Vip" if t == "Sst" else "Sst"))
        if other is None:
            continue
        g = d.index.intersection(other.index)
        sig = d.loc[g].q < FDR
        for gene in g[sig]:
            dd.append(dict(contrast=f"{NAMES[clu][a]} vs {NAMES[clu][b]}", de_in=t, gene=gene,
                           channel=gene in chan, eff_this=d.at[gene, "raw"], q_this=d.at[gene, "q"],
                           eff_other=other.at[gene, "raw"], q_other=other.at[gene, "q"]))
    DD = pd.DataFrame(dd)
    DD["same_sign"] = np.sign(DD.eff_this) == np.sign(DD.eff_other)
    DD.to_csv(OUT / "sst_vip_deep_dive.csv", index=False)
    print("\nSst-Vip: genes DE in one type, direction in the other (all genes / with other q<0.05 / nominal "
          "effect > 0.1 in other)")
    for (c, t), g in DD.groupby(["contrast", "de_in"]):
        big = g[g.eff_other.abs() > 0.1]
        print(f"{c:35s} DE in {t:4s} n={len(g):4d} same sign {g.same_sign.mean():.2f}; "
              f"|other effect|>0.1: n={len(big)} same {big.same_sign.mean() if len(big) else np.nan:.2f}; "
              f"channels same/total {int(g[g.channel].same_sign.sum())}/{int(g.channel.sum())}")

    # ---------------- GO per within-type contrast
    go_rows, terms = [], []
    for (clu, a, b, t), d in de.items():
        for up, sel in ((a, (d.q < FDR) & (d.raw >= LFC)), (b, (d.q < FDR) & (d.raw <= -LFC))):
            genes = d.index[sel]
            if len(genes) < 10:
                continue
            res = enrich(genes, d.index)
            if res.empty:
                continue
            sig = res[res.fdr < FDR].sort_values("fdr")
            for r in sig.itertuples():
                terms.append(dict(stimulus=clu.split("__")[0], a=a, b=b, type=t, up_in=NAMES[clu][up],
                                  contrast=f"{NAMES[clu][a]} vs {NAMES[clu][b]}", go_id=r.go_id, name=r.name,
                                  ontology=r.ontology, overlap=r.overlap, fold=r.fold_enrichment, fdr=r.fdr,
                                  genes=r.genes))
            go_rows.append(dict(stimulus=clu.split("__")[0], contrast=f"{NAMES[clu][a]} vs {NAMES[clu][b]}",
                                type=t, up_in=NAMES[clu][up], n_genes=len(genes), n_terms=len(sig),
                                top=" | ".join(f"{o}:{n}" for o, n in zip(sig.ontology.head(5), sig.name.head(5)))))
    GO = pd.DataFrame(go_rows)
    GO.to_csv(OUT / "go_within_type_summary.csv", index=False)
    T = pd.DataFrame(terms)
    T.to_csv(OUT / "go_within_type_terms.csv", index=False)
    print("\nGO summary")
    print(GO.to_string(index=False, max_colwidth=150))
    if len(T):
        sh = (T.groupby(["stimulus", "contrast", "up_in", "go_id", "name"]).type.agg(lambda x: ",".join(sorted(set(x))))
              .reset_index())
        sh = sh[sh.type.str.contains(",")]
        sh.to_csv(OUT / "go_shared_across_types.csv", index=False)
        print("\nGO terms significant in >= 2 types for the same contrast and direction")
        print(sh.to_string(index=False, max_colwidth=80))
    # ---------------- numbers quoted in the paper (Section 4.3-4.4)
    head = []
    for a_, b_, t1, t2 in (("C1", "C2", "Pvalb", "Sst"), ("C1", "C3", "Pvalb", "Sst"),
                           ("C0", "C2", "Sst", "Vip"), ("C0", "C3", "Sst", "Vip")):
        clu = "ls_rheo40__leiden_k5"
        d1, d2 = de[(clu, a_, b_, t1)], de[(clu, a_, b_, t2)]
        g = d1.index.intersection(d2.index)
        d1, d2 = d1.loc[g], d2.loc[g]
        both, either = (d1.q < FDR) & (d2.q < FDR), (d1.q < FDR) | (d2.q < FDR)
        head.append(dict(contrast=f"{NAMES[clu][a_]} vs {NAMES[clu][b_]}", types=f"{t1},{t2}",
                         n_both=int(both.sum()),
                         n_same=int((np.sign(d1.raw[both]) == np.sign(d2.raw[both])).sum()),
                         n_same_adjusted=int((np.sign(d1.adj[both]) == np.sign(d2.adj[both])).sum()),
                         r_de=d1.raw[either].corr(d2.raw[either]),
                         r_de_adjusted=d1.adj[either].corr(d2.adj[either]),
                         slope_both=float(np.polyfit(d1.raw[both], d2.raw[both], 1)[0]) if both.sum() > 2 else np.nan))
    H = pd.DataFrame(head)
    H.to_csv(OUT / "paper_numbers_cross_type.csv", index=False)
    print("\nPaper numbers (cross-type)")
    print(H.round(3).to_string(index=False))

    # potassium-channel subunits at threshold: fold change (late / immediate firing) per type
    genes = ["Kcnd2", "Kcnd3", "Kcna4", "Kcna1", "Kcna2", "Kcnq3", "Kcnq4", "Kcnq5", "Kcnc1", "Kcnc4"]
    kv = []
    for pair in (("C0", "C3"), ("C0", "C1")):
        for t_ in ("Sst", "Vip", "Lamp5", "Sncg"):
            d = de.get(("ls_rheo__leiden_k7",) + pair + (t_,))
            if d is None:
                continue
            for gname in genes:
                if gname in d.index:
                    kv.append(dict(contrast=f"{NAMES['ls_rheo__leiden_k7'][pair[0]]} vs "
                                            f"{NAMES['ls_rheo__leiden_k7'][pair[1]]}",
                                   type=t_, gene=gname, fold_late_over_immediate=float(np.exp(-d.at[gname, "raw"])),
                                   q=float(d.at[gname, "q"])))
    pd.DataFrame(kv).to_csv(OUT / "potassium_subunits_rheobase.csv", index=False)
    print("COHERENCE_V2_DONE")


if __name__ == "__main__":
    main()
