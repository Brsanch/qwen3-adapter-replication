#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -m unittest discover -s tests -v
python3 scripts/replay.py
