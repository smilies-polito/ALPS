#!/usr/bin/env bash
# Stage 06: NSS first-spike features of the ramp (for the comparison with NSS) -> output/nss/.
source "$(dirname "$0")/env.sh"
N="${N_SHARDS:-$JOBS}"
mkdir -p "$ALPS_OUTPUT/logs/nss"
seq 0 $((N - 1)) | xargs -P "$JOBS" -I{} sh -c \
  '$PYTHON -m alps.nss.first_spike --shard $1 --n-shards '"$N"' > "$ALPS_OUTPUT/logs/nss/shard_$1.log" 2>&1 || echo "FAILED shard $1"' _ {}
$PYTHON -m alps.nss.first_spike --merge
