"""Optional offline A/B. Use the underlying idle during sustained silence."""
from pathlib import Path
import json
import wave

import cv2
import numpy as np

from compare import mount, panels, register
from track import Pose
from video import encode, decode, sha


def gate(pcm, threshold=.005, min_frames=7):
    """Avoid gating small intra-word gaps. Ease 3 frames on each side of speech."""
    rms = np.sqrt((pcm.reshape(-1, 640)**2).mean(1))
    quiet = rms < threshold
    bounds = np.flatnonzero(np.diff(np.r_[0, quiet, 0]))
    weights = np.ones(len(quiet), dtype=np.float32)
    for start, end in bounds.reshape(-1, 2):
        if end - start < min_frames:
            continue
        ramp = np.arange(start, end)
        distance = np.full(end-start, 4)
        if start > 0:
            distance = np.minimum(distance, ramp - start + 1)
        if end < len(quiet):
            distance = np.minimum(distance, end - ramp)
        weights[start:end] = (1 + np.cos(np.pi*distance/4))/2
    return weights


def main():
    root = Path("../job")
    out = root/"pauses"
    out.mkdir(exist_ok=True)
    wav = root/"speech.wav"
    with wave.open(str(wav)) as stream:
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    weights = gate(pcm)
    proof = {"source_wav": sha(wav), "mouth_mix": weights.tolist(), "takes": {}}
    tracker = Pose()
    for who in ("blair", "mei"):
        parts = []
        for framing in ("close", "wide"):
            name = f"{who}_{framing}"
            folder = root / name
            receipt = json.loads((folder/"render.json").read_text())
            if sha(wav) != receipt["wav"] or len(weights) != receipt["output_frames"]:
                raise ValueError("Wrong speech source")
            original = decode(folder/"talk.mp4", 704, 1248)
            idle = decode(folder/"idle.mp4", 704, 1248)
            indices = receipt["source_indices"]
            mix = original.copy()
            for i, w in enumerate(weights):
                if w < 1:
                    mix[i] = cv2.addWeighted(original[i], float(w), idle[indices[i]], 1-float(w), 0)
            if not np.array_equal(mix[weights == 1], original[weights == 1]):
                raise RuntimeError("Speech was modified")
            output = out / (name + ".mp4")
            encode(output, mix, 25, wav)
            data = decode(output, 704, 1248)
            landmarks, _ = tracker.track(data)
            after, _, _ = register(landmarks)
            source, span, center = register(np.load(folder/"track.npz")["landmarks"][indices])
            before = np.load(folder/"review.npz")["gap_eye_spans"]
            adjusted = after[:, 66, 1] - after[:, 62, 1]
            delta = (after[:, :17, 0] - source[:, :17, 0]).mean(1)
            quiet = weights == 0
            proof["takes"][name] = dict(
                sha256=sha(output), silent_frames=int(quiet.sum()),
                median_quiet_gap_pct_before=float(100*np.median(abs(before[quiet]))),
                median_quiet_gap_pct_after=float(100*np.median(abs(adjusted[quiet]))),
                jaw_center_lateral_p95_px=float(np.percentile(abs(delta)*span,95)))
            parts.append((data, center, float(np.median(span))))
            print(name, proof["takes"][name])
        comparison = out / (who + "-pauses.mp4")
        encode(comparison, list(panels(parts, mount(who, False), False)), 25, wav)
    (out / "receipt.json").write_text(json.dumps(proof, indent=2)+"\n")


if __name__ == "__main__":
    main()
