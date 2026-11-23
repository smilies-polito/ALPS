# Sourced by every stage script. Override any of these in your shell before running.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON="${PYTHON:-python3}"           # the interpreter of environment/ (venv or container)
export ALPS_DATA="${ALPS_DATA:-$REPO/data}"
export ALPS_OUTPUT="${ALPS_OUTPUT:-$REPO/output}"
export JOBS="${JOBS:-$(nproc)}"              # parallel workers per stage
# Single-threaded BLAS inside the parallel stages; the analysis stages use more threads.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# OpenBLAS 0.3.20 selects wrong kernels on some Intel Sapphire Rapids CPUs (wrong results for
# skinny matrix products); alps.analysis.common.check_blas stops if this happens. Forcing the
# Haswell kernels avoids it and is harmless elsewhere on x86-64:
#   export OPENBLAS_CORETYPE=Haswell
cd "$REPO"
log() { echo "[$(date +%H:%M:%S)] $*"; }
