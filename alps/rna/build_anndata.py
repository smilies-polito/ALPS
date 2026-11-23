#!/usr/bin/env python3
"""
Stage 07a: build the AnnData object (sparse raw counts + Allen metadata) from the
Allen Patch-seq count matrix (gene x cell CSV) and metadata.

    python -m alps.rna.build_anndata        # -> output/rna/patchseq_mouse_counts_v2.h5ad
"""
import argparse
import os
import pandas as pd
import scanpy as sc
from scipy import sparse

from ..paths import COUNTS_CSV, COUNTS_H5AD, METADATA_CSV

def main():
    ap = argparse.ArgumentParser(description="Build AnnData (sparse X) from Patch-seq counts + metadata.")
    ap.add_argument("--counts_csv", default=str(COUNTS_CSV), help="Counts CSV (gene x cell)")
    ap.add_argument("--meta_csv", default=str(METADATA_CSV), help="Allen Patch-seq metadata CSV")
    ap.add_argument("--out_h5ad", default=str(COUNTS_H5AD), help="Output .h5ad path")

    ap.add_argument("--cell_id_col", default="transcriptomics_sample_id",
                    help="Metadata column matching counts columns. Default: transcriptomics_sample_id")
    ap.add_argument("--ttype_col", default="corresponding_AIT2.3.1_alias",
                    help="Metadata column with t-type label. Default: corresponding_AIT2.3.1_alias")

    ap.add_argument("--keep_obs_cols", default="",
                    help="Comma-separated list of metadata columns to keep in adata.obs. "
                         "If empty, keeps all columns. Example: project,cell_specimen_id,full_genotype")
    args = ap.parse_args()

    # ---- Load counts (gene x cell) ----
    print("Loading counts:", args.counts_csv)
    expr = pd.read_csv(args.counts_csv, index_col=0)
    expr.columns = expr.columns.map(str)
    print("Counts shape (genes x cells):", expr.shape)

    # ---- Load metadata ----
    print("Loading metadata:", args.meta_csv)
    meta = pd.read_csv(args.meta_csv, low_memory=False)

    if args.cell_id_col not in meta.columns:
        raise ValueError(f"cell_id_col '{args.cell_id_col}' not in metadata columns.")
    if args.ttype_col not in meta.columns:
        raise ValueError(f"ttype_col '{args.ttype_col}' not in metadata columns.")

    meta[args.cell_id_col] = meta[args.cell_id_col].astype(str)
    meta = meta.set_index(args.cell_id_col)

    # Add standardized labels for convenience
    meta["t_type"] = meta[args.ttype_col].astype(str)
    meta["subclass"] = meta["t_type"].str.split().str[0]

    # Optionally reduce obs columns
    if args.keep_obs_cols.strip():
        keep = [c.strip() for c in args.keep_obs_cols.split(",") if c.strip()]
        # ensure t_type/subclass are kept
        for c in ["t_type", "subclass"]:
            if c not in keep:
                keep.append(c)
        # keep only columns that actually exist
        keep = [c for c in keep if c in meta.columns]
        meta = meta[keep]

    # ---- Align cells ----
    common = expr.columns.intersection(meta.index)
    if len(common) == 0:
        raise ValueError("No overlapping cell IDs between counts columns and metadata index. "
                         "Check --cell_id_col and counts header.")
    print(f"Matched cells: {len(common)} / counts_cells={expr.shape[1]} / meta_cells={meta.shape[0]}")

    expr = expr[common]        # gene x cell
    meta = meta.loc[common]    # obs aligned

    # ---- Build AnnData: X must be cell x gene ----
    X = sparse.csr_matrix(expr.T.values)   # cell x gene
    var = pd.DataFrame(index=expr.index.astype(str))
    obs = meta.copy()

    adata = sc.AnnData(X=X, obs=obs, var=var)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    print("Writing h5ad:", args.out_h5ad)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_h5ad)), exist_ok=True)
    adata.write_h5ad(args.out_h5ad)

    print("Done.")
    print("AnnData shape (cells x genes):", adata.shape)
    print("X type:", type(adata.X))
    print("obs columns sample:", list(adata.obs.columns[:10]))

if __name__ == "__main__":
    main()