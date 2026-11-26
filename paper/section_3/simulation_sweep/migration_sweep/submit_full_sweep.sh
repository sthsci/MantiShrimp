#!/usr/bin/env bash
# Run on the Imperial login node, beside run_sweep.sh.
set -euo pipefail
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec python "$bundle/submit_full_sweep.py" "$@"
