#!/usr/bin/env bash
# Stage 09: the paper's figures and Table 1 -> figures/paper/.
source "$(dirname "$0")/env.sh"
$PYTHON -m alps.figures.paper "$@"
