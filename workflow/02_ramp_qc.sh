#!/usr/bin/env bash
# Stage 02: ramp-sweep quality control -> output/ephys/ramp_qc.csv (nothing is moved or deleted).
source "$(dirname "$0")/env.sh"
$PYTHON -m alps.ephys.ramp_qc --jobs "$JOBS"
