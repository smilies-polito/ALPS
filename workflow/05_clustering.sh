#!/usr/bin/env bash
# Stage 05: preprocessing + PCA + UMAP (05a), Leiden regimes at k = 3..7 (05b).
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS="${THREADS:-8}" NUMBA_NUM_THREADS="${THREADS:-8}"
$PYTHON -m alps.clustering.embedding
$PYTHON -m alps.clustering.leiden
