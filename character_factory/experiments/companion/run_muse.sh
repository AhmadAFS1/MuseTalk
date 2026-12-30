#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/packages:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MUSETALK_VAE_DECODE_TIMING=0
exec ../runtime/venv/bin/python -u "$@"
