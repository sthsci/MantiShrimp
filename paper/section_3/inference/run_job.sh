#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${INFERENCE_PYTHON:-$here/.venv/bin/python}
case "${1:-}" in
  prepare) cmd=("$here/prepare_counts.py") ;;
  infer)     cmd=("$here/infer_models.py" infer) ;;
  maps)    cmd=("$here/plot_maps.py") ;;
  *) echo 'Usage: bash run_job.sh prepare|infer|maps [arguments]' >&2; exit 2 ;;
esac
shift
if [[ -n ${INFERENCE_CACHE:-} ]]; then
  cache=$INFERENCE_CACHE
else
  cache=$(mktemp -d "${TMPDIR:-/tmp}/s3infer.XXXXXXXX")
  trap 'rm -rf -- "$cache"' EXIT
fi
mkdir -p "$cache"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR="$cache/mpl" NUMBA_CACHE_DIR="$cache/numba" XDG_CACHE_HOME="$cache/xdg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
flags="base_compiledir=$cache/pt"
if [[ $(uname -s) == Darwin ]]; then flags="$flags,cxx=$here/pytensor-clang++"; fi
export PYTENSOR_FLAGS="$flags${PYTENSOR_FLAGS:+,$PYTENSOR_FLAGS}"
"$py" "${cmd[@]}" "$@"
