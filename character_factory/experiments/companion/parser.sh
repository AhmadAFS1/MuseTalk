#!/bin/bash
set -euo pipefail
mkdir -p models/face-parse-bisent
cd models/face-parse-bisent
curl -fsSL --retry 4 --connect-timeout 15 -o 79999_iter.pth https://huggingface.co/ManyOtherFunctions/face-parse-bisent/resolve/0073b233a5a3c4b1377d4dbf49245017938a72b5/79999_iter.pth
echo '468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567  79999_iter.pth' | sha256sum -c -
curl -fsSL --retry 4 --connect-timeout 15 -o legacy.pth https://download.pytorch.org/models/resnet18-5c106cde.pth
echo '5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8  legacy.pth' | sha256sum -c -
