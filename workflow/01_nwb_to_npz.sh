#!/usr/bin/env bash
# Stage 01: NWB -> per-sweep .npz crops (output/npz, or $ALPS_NPZ; ~150 GB). One process per subject.
source "$(dirname "$0")/env.sh"
SUBJ="$ALPS_DATA/dandi/000020/0.210913.1639"
mkdir -p "$ALPS_OUTPUT/logs/npz"
ls -d "$SUBJ"/sub-* | xargs -P "$JOBS" -I{} sh -c \
  '$PYTHON -m alps.ephys.nwb_to_npz --in_root "$1" --skip_existing > "$ALPS_OUTPUT/logs/npz/$(basename "$1").log" 2>&1 || echo "FAILED $1"' _ {}
log "stage 01 done"
