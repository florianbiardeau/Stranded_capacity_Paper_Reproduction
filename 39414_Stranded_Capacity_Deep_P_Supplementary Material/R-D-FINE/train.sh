#!/usr/bin/env bash
# Start a complete training run. A positional argument selects the model.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT=visdrone_l
case "${1:-}" in
  visdrone_l|visdrone_m|visdrone_s|tt100k_l) EXPERIMENT="$1"; shift ;;
esac
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON_BIN="$CONDA_PREFIX/bin/python"
  elif [[ -x "$HOME/miniconda3/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniconda3/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    PYTHON_BIN=python
  fi
fi
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -d "$ROOT/data" ]]; then
    DATA_ROOT="$ROOT/data"
  elif [[ -d "$ROOT/../VisDrone" ]]; then
    DATA_ROOT="$(cd "$ROOT/.." && pwd)"
  else
    DATA_ROOT="$ROOT/data"
  fi
fi
exec "$PYTHON_BIN" -B "$ROOT/run.py" train --experiment "$EXPERIMENT" --data-root "$DATA_ROOT" "$@"

