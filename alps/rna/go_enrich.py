"""
Offline Gene Ontology over-representation analysis (no external service).

Data: go-basic.obo and mgi.gaf.gz of the Gene Ontology release used in the paper
(data/go/, see data/README.md; the release is recorded in the output).
Method: annotations (excluding NOT qualifiers) are propagated to all ancestors
via is_a and part_of; one-sided hypergeometric test of the query list against a
user-supplied background (the genes actually tested); terms with 10..500
background genes; Benjamini-Hochberg FDR per ontology (BP, MF, CC).
"""
from __future__ import annotations

import gzip
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Set

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

from ..paths import GO_DIR
ASPECT = {"P": "BP", "F": "MF", "C": "CC"}
MIN_TERM, MAX_TERM = 10, 500


@lru_cache(maxsize=None)
def load_ontology():
    terms, parents, cur = {}, {}, None
    release = ""
    with open(GO_DIR / "go-basic.obo") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("data-version:"):
                release = line.split(":", 1)[1].strip()
            if line == "[Term]":
                cur = {"is_obsolete": False, "parents": set()}
                continue
            if line.startswith("[") and line != "[Term]":
                cur = None
                continue
            if cur is None or not line:
                if cur is not None and not line and "id" in cur:
                    terms[cur["id"]] = cur
                    parents[cur["id"]] = cur["parents"]
                    cur = None
                continue
            k, _, v = line.partition(": ")
            if k == "id":
                cur["id"] = v
            elif k == "name":
                cur["name"] = v
            elif k == "namespace":
                cur["namespace"] = v
            elif k == "is_a":
                cur["parents"].add(v.split(" ")[0])
            elif k == "relationship" and v.startswith("part_of "):
                cur["parents"].add(v.split(" ")[1])
            elif k == "is_obsolete" and v == "true":
                cur["is_obsolete"] = True
    return terms, parents, release


@lru_cache(maxsize=None)
def ancestors_map():
    _, parents, _ = load_ontology()
    memo: Dict[str, Set[str]] = {}

    def anc(t):
        if t in memo:
            return memo[t]
        out = set()
        for p in parents.get(t, ()):
            out.add(p)
            out |= anc(p)
        memo[t] = out
        return out

    for t in parents:
        anc(t)
    return memo


@lru_cache(maxsize=None)
def gene_to_terms():
    anc = ancestors_map()
    g2t: Dict[str, Set[str]] = {}
    with gzip.open(GO_DIR / "mgi.gaf.gz", "rt") as f:
        for line in f:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or "NOT" in c[3]:
                continue
            gene, go = c[2], c[4]
            s = g2t.setdefault(gene, set())
            s.add(go)
            s |= anc.get(go, set())
    return g2t


def enrich(query: Iterable[str], background: Iterable[str]) -> pd.DataFrame:
    terms, _, release = load_ontology()
    g2t = gene_to_terms()
    bg = sorted({g for g in background if g in g2t})
    q = sorted({g for g in query if g in g2t} & set(bg))
    if len(q) == 0:
        return pd.DataFrame()
    t2bg: Dict[str, list] = {}
    for g in bg:
        for t in g2t[g]:
            t2bg.setdefault(t, []).append(g)
    qs = set(q)
    rows = []
    N, n = len(bg), len(q)
    for t, genes in t2bg.items():
        K = len(genes)
        if not (MIN_TERM <= K <= MAX_TERM) or t not in terms or terms[t]["is_obsolete"]:
            continue
        hits = [g for g in genes if g in qs]
        k = len(hits)
        if k < 2:
            continue
        rows.append(dict(go_id=t, name=terms[t].get("name", ""), ontology={
            "biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}.get(
            terms[t].get("namespace", ""), "?"), n_query=n, n_background=N, term_size=K, overlap=k,
                         fold_enrichment=(k / n) / (K / N), p=hypergeom.sf(k - 1, N, K, n),
                         genes=",".join(sorted(hits))))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["fdr"] = np.nan
    for o, d in df.groupby("ontology"):
        df.loc[d.index, "fdr"] = multipletests(d["p"], method="fdr_bh")[1]
    df["go_release"] = release
    return df.sort_values(["fdr", "p"])
