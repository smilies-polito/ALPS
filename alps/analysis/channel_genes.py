"""
Ion-channel gene list for the ALPS interneurons, from Gene Ontology and MGI annotations.

A gene is included if it is annotated (directly or through a descendant term, NOT
qualifiers excluded) to any of
  GO:0005216 monoatomic ion channel activity   pore-forming subunits
  GO:0034702 monoatomic ion channel complex    also auxiliary subunits
  GO:0005243 gap junction channel activity     connexins, pannexins
Columns: family (from gene nomenclature), role (pore / auxiliary / other), dataset_symbol
(the name in the expression matrix, through MGI synonyms where it differs from GO), evidence (experimental if any matching annotation has an experimental code),
location (plasma membrane annotated or not), detection and mean log-CPM in the 3,576
interneurons, overall and per class.

    python -m alps.analysis.channel_genes
"""
from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd

from ..rna.ephys_de import load as load_rna
from ..rna.go_enrich import GO_DIR, ancestors_map, load_ontology

from .common import OUT_ROOT

ROOTS = {"GO:0005216": "ion channel activity", "GO:0034702": "ion channel complex",
         "GO:0005243": "gap junction channel activity"}
PLASMA = "GO:0005886"
EXPERIMENTAL = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}
CLASSES = ("Pvalb", "Sst", "Vip", "Lamp5", "Sncg")

# (family, role, pattern); first match wins
FAMILIES = [
    ("Nav (voltage-gated sodium)", "auxiliary", r"^Scn[1-4]b$"),
    ("Nav (voltage-gated sodium)", "pore", r"^Scn\d+a$"),
    ("ENaC (epithelial sodium)", "pore", r"^Scnn1"),
    ("NALCN (sodium leak)", "pore", r"^Nalcn$"),
    ("NALCN (sodium leak)", "auxiliary", r"^(Unc79|Unc80|Fam155a|Nalf1)$"),
    ("Kv (voltage-gated potassium)", "auxiliary", r"^(Kcnab\d|Kcne\d|Kcnip\d|Dpp6|Dpp10|Lgi1)"),
    ("Kv (voltage-gated potassium)", "pore", r"^Kcn[abcdfghqsv]\d"),
    ("Kir (inward rectifier)", "pore", r"^Kcnj\d"),
    ("K2P (two-pore leak)", "pore", r"^Kcnk\d"),
    ("KCa / KNa (calcium- or sodium-activated K)", "auxiliary", r"^Kcnmb\d"),
    ("KCa / KNa (calcium- or sodium-activated K)", "pore", r"^(Kcnma1|Kcnn\d|Kcnt\d|Kcnu1)$"),
    ("Cav (voltage-gated calcium)", "auxiliary", r"^(Cacna2d\d|Cacnb\d|Cacng\d)$"),
    ("Cav (voltage-gated calcium)", "pore", r"^Cacna1"),
    ("HCN (hyperpolarisation-activated)", "pore", r"^Hcn\d"),
    ("HCN (hyperpolarisation-activated)", "auxiliary", r"^Pex5l$"),
    ("CNG (cyclic nucleotide-gated)", "pore", r"^Cng[abn]"),
    ("TRP", "pore", r"^(Trp[acmpv]\d|Mcoln\d|Pkd2)"),
    ("AMPA receptor", "pore", r"^Gria\d"),
    ("NMDA receptor", "pore", r"^Grin\d"),
    ("Kainate receptor", "pore", r"^Grik\d"),
    ("Delta glutamate receptor", "pore", r"^Grid\d"),
    ("GABA-A receptor", "pore", r"^Gabr"),
    ("Glycine receptor", "pore", r"^Glr[ab]"),
    ("Nicotinic acetylcholine receptor", "pore", r"^Chrn"),
    ("5-HT3 receptor", "pore", r"^Htr3"),
    ("P2X (ATP-gated)", "pore", r"^P2rx"),
    ("ASIC (acid-sensing)", "pore", r"^Asic\d"),
    ("Chloride / anion", "pore", r"^(Clcn|Clcc|Clic|Ano\d|Best\d|Ttyh|Lrrc8|Bsnd|Tweety|Gja)"),
    ("Mechanosensitive", "pore", r"^(Piezo|Tmc\d|Tmem63|Tmem87|Tmem150c)"),
    ("Proton", "pore", r"^(Hvcn1|Otop)"),
    ("Gap junction", "pore", r"^(Gj[abcde]\d|Panx)"),
    ("Intracellular calcium release", "pore", r"^(Ryr\d|Itpr\d)$"),
    ("Mitochondrial / organellar", "pore", r"^(Vdac|Mcu|Tpcn|Letm|Tmem175|Tmem38|Micu)"),
    ("Store-operated calcium", "pore", r"^(Orai\d|Stim\d|Calhm)"),
]


def family(g: str):
    for fam, role, pat in FAMILIES:
        if re.match(pat, g):
            return fam, role
    return "Other / unassigned", "other"


def annotations():
    terms, _, release = load_ontology()
    anc = ancestors_map()
    hit, plasma, name, syn = {}, set(), {}, {}
    with gzip.open(GO_DIR / "mgi.gaf.gz", "rt") as f:
        for line in f:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or "NOT" in c[3]:
                continue
            g, go, ev = c[2], c[4], c[6]
            if len(c) > 10 and c[10]:
                syn.setdefault(g, set()).update(c[10].split("|"))
            up = anc.get(go, set()) | {go}
            if PLASMA in up:
                plasma.add(g)
            for r in ROOTS:
                if r in up:
                    h = hit.setdefault(g, dict(roots=set(), exp=False, leaf=set()))
                    h["roots"].add(r)
                    h["exp"] |= ev in EXPERIMENTAL
                    if go in terms:
                        h["leaf"].add(terms[go]["name"])
            name.setdefault(g, c[9] if len(c) > 9 else "")
    return hit, plasma, name, release, syn


def main() -> None:
    hit, plasma, name, release, syn = annotations()
    ad, _, _ = load_rna()
    ad = ad[~ad.obs.rna_bad].copy()
    genes = sorted(hit)
    # GO and the dataset can use different symbols (Scn2a / Scn2a1): match through the MGI synonyms
    var = set(ad.raw.var_names)
    symbol = {g: g if g in var else next((s for s in sorted(syn.get(g, ())) if s in var), None) for g in genes}
    present = sorted({s for s in symbol.values() if s})
    X = pd.DataFrame(ad.raw[:, present].X.toarray(), columns=present, index=ad.obs_names)
    sub = ad.obs.subclass.astype(str).values
    rows = []
    for g in genes:
        fam, role = family(g)
        h = hit[g]
        r = dict(gene=g, name=name.get(g, ""), family=fam, role=role,
                 in_activity="GO:0005216" in h["roots"], in_complex="GO:0034702" in h["roots"],
                 in_gap_junction="GO:0005243" in h["roots"], evidence="experimental" if h["exp"] else "computational",
                 plasma_membrane=g in plasma, dataset_symbol=symbol[g], in_dataset=symbol[g] is not None)
        if symbol[g]:
            v = X[symbol[g]].values
            r.update(det_all=float((v > 0).mean()), mean_all=float(v.mean()))
            for c in CLASSES:
                r[f"det_{c}"] = float((v[sub == c] > 0).mean())
                r[f"mean_{c}"] = float(v[sub == c].mean())
        rows.append(r)
    T = pd.DataFrame(rows)
    T["expressed"] = T.det_all.fillna(0) >= 0.10
    T = T.sort_values(["family", "role", "gene"])
    T.round(3).to_csv(OUT_ROOT / "ion_channel_genes.csv", index=False)
    print("release", release, "genes", len(T), "in dataset", int(T.in_dataset.sum()), "expressed", int(T.expressed.sum()))
    print(T.groupby("family").agg(n=("gene", "size"), expressed=("expressed", "sum")).to_string())
    print("UNASSIGNED expressed:", ", ".join(T[(T.family.str.startswith("Other")) & T.expressed].gene))
    print("WITHIN_TYPE_CHANNELS_DONE")


if __name__ == "__main__":
    main()
