#!/bin/bash
# Use a fresh output path. The archived files are never training inputs.
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo 'Usage: bash scripts/reproduce.sh NEW_DIRECTORY [--offline]' >&2
    exit 2
fi
out=$1
shift
if (( $# )) && [[ $1 != --offline ]]; then
    echo "Unsupported option" >&2
    exit 2
fi
mkdir -- "$out"
out=$(cd "$out" && pwd -P)
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for scale in 8B 4B 14B; do
    python3 scripts/train_adapter.py --scale "$scale" --out "$out" "$@"
    sleep 4
done
python3 scripts/initial.py --out "$out" "$@"
sleep 4
python3 scripts/long_run.py --out "$out" "$@"
python3 scripts/replay.py --out "$out" --tables > "$out/tables.tex"
diff -u paper/revision/tables.tex "$out/tables.tex"
python3 scripts/replay.py --out "$out"
