#!/bin/bash
# The ComfyUI queue is private to this job. Release the GPU before loading MuseTalk.
set -euo pipefail
cd /workspace/companion
trap 'echo $? > /workspace/companion/finish.exit' EXIT
while [ ! -f batch.exit ]; do sleep 6; done
test "$(cat batch.exit)" = 0
test "$(cat muse/muse-setup.exit)" = 0
(cd job && sha256sum -c sha256.txt)
runtime/venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'runtime-src/lib/h3')
from run_h3_lowvram import request_json
q = request_json('http://127.0.0.1:8188', '/queue')
if q["queue_running"] or q["queue_pending"]:
    raise RuntimeError("There are unfinished jobs")
PY
curl -fsS http://127.0.0.1:8188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'
sleep 6
cd muse
mkdir -p ../job/bundles
bash run_muse.sh render.py blair_wide blair_close mei_wide mei_close
for name in blair_wide blair_close mei_wide mei_close; do
  python3.10 pack_phone_bundle.py "../job/$name/avatar" --out ../job/bundles
done
bash run_muse.sh compare.py
cd ../job
sha256sum review/* bundles/* */{idle,talk,raw}.mp4 */{render,state,graph,probe,colour,qa}.json > checksums.txt
echo REVIEW_READY
