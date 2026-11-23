#!/usr/bin/env bash
# Stage 03: one ramp sweep per neuron -> output/ephys/best_ramp_sweeps_per_neuron.csv.
source "$(dirname "$0")/env.sh"
$PYTHON -m alps.ephys.best_ramp --jobs "$JOBS"
