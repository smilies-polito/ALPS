#!/usr/bin/env bash
# Stage 08: the analyses behind the Results -> output/analysis/.
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS="${THREADS:-16}" OPENBLAS_NUM_THREADS="${THREADS:-16}" NUMBA_NUM_THREADS="${THREADS:-16}"
for m in window_rationale feature_drivers variance_partition reproducibility channel_genes partition_overlap \
         pairwise_de cross_type channel_enrichment scala passive_regimes; do
  log "alps.analysis.$m"
  $PYTHON -m "alps.analysis.$m"
done
