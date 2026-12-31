"""Single-person DWPose tracking with a face-centred second pass for both crops."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d


class Pose:
    """The factory's 68 COCO face points. ONNX SimCC indices represent half pixels."""
    def __init__(self, models=Path("models")):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(models / "dwpose/dw-ll_ucoco_384.onnx"),
                                            sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        if self.input.shape[-2:] != [384, 288]:
            raise ValueError(self.input.shape)

    def landmarks(self, bgr, center, span):
        center = np.asarray(center, dtype=np.float32)
        scale = 288 / span
        offset = np.array([144, 192]) - center * scale
        matrix = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
        sample = cv2.warpAffine(bgr, matrix, (288, 384), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(sample, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb -= np.array([123.675, 116.28, 103.53], dtype=np.float32)
        rgb /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
        x, y = self.session.run(None, {self.input.name: rgb.transpose(2, 0, 1)[None]})
        points = np.stack([x[0].argmax(-1), y[0].argmax(-1)], axis=1)[23:91] / 2
        scores = np.minimum(x[0].max(-1), y[0].max(-1))[23:91]
        return (points - offset) / scale, scores

    def track(self, frames):
        # Estimate the face once, then hold the second crop fixed for the whole loop.
        h, w = frames[0].shape[:2]
        rough, _ = self.landmarks(frames[0], [w / 2, h / 2], max(w, h * .75) * 1.14)
        span = float(np.ptp(rough[:, 0]))
        center = (rough.min(0) + rough.max(0)) / 2
        if not .10 * w < span < .90 * w or not .10 * h < center[1] < .65 * h:
            raise ValueError(f"Initial DWPose detection invalid {center}, {span}")
        points, scores = zip(*(self.landmarks(f, center, span * 1.95) for f in frames))
        return np.stack(points), np.stack(scores)


def geometry(lm, width, height):
    """Mirror the v1.5 nose-line crop and 10px lower margin, with periodic smoothing."""
    if not np.isfinite(lm).all() or lm.shape[1:] != (68, 2):
        raise ValueError("Invalid landmarks")
    x, y = lm[:, :, 0], lm[:, :, 1]
    bottom = y.max(1)
    raw = np.stack([x.min(1), 2*y[:, 29] - bottom, x.max(1), bottom + 10], axis=1)
    smooth = gaussian_filter1d(raw, 1.4, axis=0, mode="wrap")
    boxes = np.rint(smooth).astype(int)
    span = x[:, 42:48].mean(1) - x[:, 36:42].mean(1)
    if (np.any(span < width * .05) or np.any(np.abs(span / np.median(span)-1) > .22)
            or np.any(boxes < 0) or np.any(boxes[:, 2:] > [width, height])
            or np.any(boxes[:, 2:] - boxes[:, :2] < 60)):
        raise ValueError("Unexpected face scale, crop outside frame or loss of track")
    lips = lm[:, 48:68]
    if np.any(lips <= boxes[:, None, :2]) or np.any(lips >= boxes[:, None, 2:]):
        raise ValueError("Mouth escaped crop")
    return boxes
