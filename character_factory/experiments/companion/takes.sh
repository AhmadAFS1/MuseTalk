#!/bin/bash
# Render gesture takes, each written as prompt:seed:steps.
# bash takes.sh "$DEADLINE" mei_open-palm:44:8 mei_open-palm:44:20
set -euo pipefail
cd /workspace/companion
rm -f takes.exit
trap 'echo $? > takes.exit' EXIT
deadline="${1:?Pass the rental deadline as Unix seconds}"
shift
test "$(cat setup.exit)" = 0
(cd job && sha256sum -c --quiet sha256.txt)
for i in {1..60}; do
  curl -fsS 'http://127.0.0.1:8188/system_stats' >/dev/null 2>&1 && break
  sleep 3
done
for take in "$@"; do
  IFS=: read -r key seed steps <<< "$take"
  runtime/venv/bin/python -u generate.py --deadline "$deadline" --frames 158 --seed "$seed" --steps "$steps" --keys "$key"
done
