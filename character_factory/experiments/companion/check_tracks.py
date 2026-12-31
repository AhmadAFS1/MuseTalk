"""Smoke-test DWPose on the inputs before processing the moving clips."""
from pathlib import Path
import cv2
import numpy as np
from track import Pose, geometry

p = Pose()
print(p.input.shape)
for src in sorted(Path("../job/inputs").glob("*.png")):
    image = cv2.imread(str(src))
    if image is None:
        continue
    h, w = image.shape[:2]
    lm, score = p.track([image])
    print(src.name, np.round(lm[0, [30, 48, 54, 8]]).astype(int).tolist(),
          score.min(), score.mean(), geometry(lm, w, h))
