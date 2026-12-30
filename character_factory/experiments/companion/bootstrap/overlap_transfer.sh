#!/usr/bin/env bash
set -Eeuo pipefail
T=/workspace/companion
python3.10 -m venv "$T/transfer-venv"
"$T/transfer-venv/bin/python" -m pip install --no-deps --require-hashes --only-binary=:all: -r "$T/transfer-requirements.lock.txt"
exec "$T/transfer-venv/bin/python" "$T/download_parallel_remote.py"
