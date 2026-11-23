#!/usr/bin/env bash
# Stage 04: synthetic checks, then the dynamic features of every neuron (rheobase, rheo+40, ramp)
# in N_SHARDS shards run JOBS at a time, then the merge -> output/dynamics/full/.
source "$(dirname "$0")/env.sh"
$PYTHON -m alps.ephys.synthetic_checks
N="${N_SHARDS:-128}"
mkdir -p "$ALPS_OUTPUT/logs/features"
seq 0 $((N - 1)) | xargs -P "$JOBS" -I{} sh -c \
  '$PYTHON -m alps.ephys.build_tables --shard $1 --n-shards '"$N"' > "$ALPS_OUTPUT/logs/features/shard_$1.log" 2>&1 || echo "FAILED shard $1"' _ {}
$PYTHON -m alps.ephys.build_tables --merge
