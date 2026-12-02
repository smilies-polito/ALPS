#!/usr/bin/env bash
# Stage 04b: passive membrane properties (input resistance, time constant, sag, resting potential)
# from the hyperpolarising long squares, and access resistance (bridge balance) from the NWB lab
# notebook -> output/ephys/passive_properties.csv. Needs stage 01 (and the NWB files).
source "$(dirname "$0")/env.sh"
$PYTHON -m alps.ephys.passive --jobs "$JOBS"
