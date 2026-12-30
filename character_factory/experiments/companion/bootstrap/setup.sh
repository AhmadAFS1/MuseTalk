#!/bin/bash
set -euo pipefail
cd /workspace/companion
T="$PWD"
trap 'echo $? > setup.exit' EXIT
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h .
export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential python3-dev git curl ffmpeg python3.10 python3.10-venv libgl1 libglib2.0-0
mkdir -p runtime-src runtime/models
tar -zxf runtime-e3b9b442.tar.gz -C runtime-src
nohup bash "$T/overlap_transfer.sh" > transfer.log 2>&1 < /dev/null &
transfer=$!
export H3_RUNTIME="$T/runtime" H3_MODEL_PROFILE=character-fl2va H3_PORT=8188
source runtime-src/scripts/paths.sh
export UV_CACHE_DIR="$T/uv-cache" UV_CONCURRENT_DOWNLOADS=20 UV_HTTP_TIMEOUT=200 UV_LINK_MODE=copy
python3.10 -m venv tools
tools/bin/python -m pip install 'uv==0.9.17'
python3.10 -m venv "$H3_VENV"
commit=$(python3.10 -c 'import json;print(json.load(open("runtime-src/locks/comfyui.lock.json"))["commit"])')
if [ ! -e "$H3_COMFY" ]; then
 git init "$H3_COMFY"
 git -C "$H3_COMFY" fetch --depth=1 https://github.com/Comfy-Org/ComfyUI.git "$commit"
 git -C "$H3_COMFY" checkout --detach "$commit"
fi
test "$(git -C "$H3_COMFY" rev-parse HEAD)" = "$commit"
tools/bin/uv pip install --python "$H3_VENV/bin/python" --no-deps --require-hashes --only-binary :all: -r "$H3_ROOT/locks/bootstrap.lock.txt"
tools/bin/uv pip install --python "$H3_VENV/bin/python" --no-deps --require-hashes --only-binary :all: --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 -r "$H3_ROOT/locks/wheels-linux-py310.lock.txt"
"$H3_VENV/bin/python" -m pip check
"$H3_VENV/bin/python" "$H3_ROOT/scripts/doctor.py" --profile character-fl2va --environment-only
nohup bash "$T/serve_remote.sh" > "$T/comfy.log" 2>&1 < /dev/null &
echo $! > comfy.pid
wait "$transfer"
"$H3_VENV/bin/python" "$H3_ROOT/scripts/doctor.py" --profile character-fl2va --models
echo SETUP_COMPLETE
