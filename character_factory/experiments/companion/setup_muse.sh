#!/bin/bash
# Run from the separate MuseTalk staging directory, beside the H3 runtime.
set -euo pipefail
trap 'echo $? > muse-setup.exit' EXIT
python3.10 fetch.py > fetch.log 2>&1 &
dl=$!
# Isolate the Speech/UNet Python dependencies while reusing the CUDA PyTorch binaries.
../tools/bin/uv pip install --python ../runtime/venv/bin/python --target ./packages --only-binary :all: --no-deps \
  diffusers==0.30.2 transformers==4.39.2 huggingface-hub==0.30.2 tokenizers==0.15.2 \
  opencv-python-headless==4.10.0.84 onnxruntime==1.22.1 flatbuffers==25.2.10 \
  coloredlogs==15.0.1 humanfriendly==10.0 importlib-metadata==8.7.0 zipp==3.23.0 \
  lazy-loader==0.4 librosa==0.11.0 soundfile==0.13.1 soxr==0.5.0.post1 \
  numpy==1.26.4 protobuf==5.29.5
wait "$dl"
