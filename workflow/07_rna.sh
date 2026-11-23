#!/usr/bin/env bash
# Stage 07: AnnData from the Allen counts (07a), scanpy QC/normalisation/clustering (07b),
# DE between regimes inside each type (07c) -> output/rna/.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS="${THREADS:-16}" NUMBA_NUM_THREADS="${THREADS:-16}"
[ -s "$ALPS_OUTPUT/rna/patchseq_mouse_counts_v2.h5ad" ] || $PYTHON -m alps.rna.build_anndata
$PYTHON -m alps.rna.workflow
$PYTHON -m alps.rna.within_type_de
