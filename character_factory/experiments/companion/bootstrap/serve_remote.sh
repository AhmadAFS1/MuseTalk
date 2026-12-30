#!/usr/bin/env bash
set -Eeuo pipefail
export H3_RUNTIME=/workspace/companion/runtime
export H3_MODEL_PROFILE=character-fl2va
export H3_PORT=8188
source /workspace/companion/runtime-src/scripts/paths.sh
"$H3_VENV/bin/python" "$H3_ROOT/scripts/doctor.py" --environment-only
"$H3_VENV/bin/python" - <<'PY'
import os,socket
from pathlib import Path
import yaml
with socket.socket() as sock:
    sock.bind(('127.0.0.1',int(os.environ['H3_PORT'])))
config={'minimax_h3':{'base_path':str(Path(os.environ['H3_MODEL_DIR']).resolve()),
    'diffusion_models':'diffusion_models','unet':'diffusion_models',
    'text_encoders':'text_encoders','vae':'vae','loras':'loras'}}
Path(os.environ['H3_CONFIG']).write_text(yaml.safe_dump(config,sort_keys=False))
PY
cd "$H3_COMFY"
exec "$H3_VENV/bin/python" main.py --listen 127.0.0.1 --port "$H3_PORT" \
  --reserve-vram 0.8 --fast-disk --disable-pinned-memory --cache-none \
  --extra-model-paths-config "$H3_CONFIG"
