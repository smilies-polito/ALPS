"""
Expression table and covariates shared by the gene analyses.

Cells: the QC-passing interneuron transcriptomes of stage 07 (non-interneuron RNA clusters
removed), keyed by specimen_id. Genes: log-CPM, detected in >= 10 % of cells, contamination
and low-quality markers removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..rna.ephys_de import load as load_rna
from .common import GROUP, dummies

MIN_DETECT = 0.10


def rna_table():
    ad, contam, lowq = load_rna()
    ad = ad[~ad.obs.rna_bad].copy()
    X = ad.raw.X
    det = np.asarray((X > 0).mean(0)).ravel()
    genes = ad.raw.var_names[(det >= MIN_DETECT)]
    genes = genes[~genes.isin(contam | lowq)]
    G = pd.DataFrame(ad.raw[:, genes].X.toarray().astype(np.float32), index=ad.obs.specimen_id.values,
                     columns=genes)
    contam_cols = [c for c in ad.obs.columns if c.startswith("contam_") and c.endswith("log1pcpm")]
    obs = ad.obs.set_index("specimen_id")
    cov = pd.DataFrame(dict(log_counts=np.log(obs.total_counts), log_genes=np.log(obs.n_genes_by_counts)),
                       index=obs.index).join(obs[contam_cols])
    info = obs[["t_type", "subclass", "donor_id", "ephys_era"]].rename(columns={"ephys_era": "era"})
    info["t_type"] = info.t_type.astype(str).replace("nan", "NA")
    info["subclass"] = info.subclass.astype(str).replace("nan", "NA")
    info["group"] = info[GROUP]
    return G, cov, info, ad


def covariate_design(info: pd.DataFrame, cov: pd.DataFrame) -> np.ndarray:
    """Intercept + group (t-type or type) + era + standardised technical covariates."""
    C = cov.values
    C = C[:, C.std(0) > 0]
    C = (C - C.mean(0)) / C.std(0)
    return np.column_stack([np.ones(len(info)), dummies(info.group), dummies(info.era), C])
