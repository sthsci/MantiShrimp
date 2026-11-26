#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec "${INFERENCE_PYTHON:-$here/.venv/bin/python}" "$here/submit_inference.py" "$@"
