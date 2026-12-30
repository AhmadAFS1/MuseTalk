#!/bin/bash
set -euo pipefail
cd /workspace/companion
trap 'echo $? > batch.exit' EXIT
deadline="${1:?Pass the rental deadline as Unix seconds}"
until [ -f setup.exit ]; do
  [ "$(date +%s)" -lt "$((deadline-1200))" ] || exit 2
  sleep 10
done
test "$(cat setup.exit)" = 0
for i in {1..60}; do
  curl -fsS 'http://127.0.0.1:8188/system_stats' >/dev/null 2>&1 && break
  sleep 3
done
for name in blair_wide mei_wide blair_close mei_close; do
  while ! (cd job && grep -F "inputs/$name.png" sha256.txt | sha256sum -c --status -); do
    [ "$(date +%s)" -lt "$((deadline-1200))" ] || exit 2
    sleep 8
  done
  runtime/venv/bin/python -u generate.py --deadline "$deadline" --keys "$name"
done
