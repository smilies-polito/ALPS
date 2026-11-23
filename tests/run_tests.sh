#!/usr/bin/env bash
# Quick checks that need no data: imports, and the synthetic-signal checks of the feature code.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
for m in $(find alps -name "*.py" ! -name "__init__.py" ! -name "synthetic_checks.py" | sed 's|/|.|g; s|\.py$||' | sort); do
  $PY -c "import $m" || { echo "IMPORT FAILED: $m"; exit 1; }
done
echo "imports OK"
$PY -m alps.ephys.synthetic_checks
