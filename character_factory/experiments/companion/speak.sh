#!/bin/bash
# Release H3's memory, then join one woman's chosen takes under the speech.
# bash speak.sh mei mei_idle_s44_n20 mei_open-palm_s44_n20 mei_both-hands_s45_n20 mei_hand-on-chest_s44_n20
set -euo pipefail
cd /workspace/companion
test "$(cat takes.exit)" = 0
test "$(cat muse/muse-setup.exit)" = 0
curl -fsS http://127.0.0.1:8188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'
sleep 6
cd muse
bash run_muse.sh gestures.py "$@"
