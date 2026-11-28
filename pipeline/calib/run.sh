#!/usr/bin/env bash
set -euo pipefail
RS="${RS:-$HOME/dev/reality-splat}"
if [[ -z "${CALIB_CONFIG:-}" && "${CALIB_PROFILE:-}" != "legacy-model3" ]]; then
  echo "Set CALIB_CONFIG to an explicit per-run JSON, or CALIB_PROFILE=legacy-model3 for the historical drive." >&2
  exit 2
fi
export RS OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$RS"
P="${CALIB_CODE_DIR:-$RS/pipeline/calib}"; PY="${PYTHON:-$RS/.venv/bin/python}"; BUILD="$RS/work/calib/build"
cmake -S "$P" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j4
"$PY" "$P/features.py"
for split in all A B; do "$PY" "$P/solve.py" "$split"; done
"$PY" "$P/ground.py"
"$PY" "$P/scale.py"
"$PY" "$P/deliver.py"
