"""Create two framing comparisons and a matched-scale face detail view for each subject."""
import argparse
import json
from pathlib import Path
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from track import Pose
from video import decode, encode, sha


def describe(values):
    q = np.percentile(values, [50, 95, 100])
    return dict(zip(("median", "p95", "max"), map(float, q)))


def register(lm):
    a, b = lm[:, 36:42].mean(1), lm[:, 42:48].mean(1)
    center = (a + b) / 2
    span = np.linalg.norm(b - a, axis=1)
    axis = (b - a)/span[:, None]
    down = np.stack([-axis[:, 1], axis[:, 0]], axis=1)
    rotation = np.stack([axis, down], axis=2)
    return ((lm - center[:, None]) @ rotation) / span[:, None, None], span, center


def audit(folder, wav, tracker):
    receipt = json.loads((folder / "render.json").read_text())
    meta = json.loads((folder / "avatar/avatar.json").read_text())
    w, h = meta["frame_width"], meta["frame_height"]
    speech = folder / "talk.mp4"
    if sha(speech) != receipt["output"] or sha(wav) != receipt["wav"]:
        raise ValueError("Source changed after rendering")
    rendered = decode(speech, w, h)
    indices = np.asarray(receipt["source_indices"])
    src = np.load(folder / "track.npz")["landmarks"]
    if not np.array_equal(indices, np.arange(len(rendered)) * 24 // 25 % len(src)):
        raise ValueError("Frame cadence differs from 24 -> 25 fps map")
    dst, scores = tracker.track(rendered)
    source, span, center = register(src[indices])
    target, outspan, _ = register(dst)
    if np.max(np.abs(outspan / span - 1)) > .12 or not np.isfinite(target).all():
        raise ValueError("Unstable landmark tracking")
    # 0:17 are jaw points. Compare each generated frame to its actual idle source.
    delta = target[:, :17] - source[:, :17]
    lateral = delta[:, :, 0].mean(1)
    outgap = target[:, 66, 1] - target[:, 62, 1]
    ingap = source[:, 66, 1] - source[:, 62, 1]
    with wave.open(str(wav)) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)/32768
    rms = np.sqrt((pcm.reshape(-1, 640)**2).mean(1))
    quiet = rms < .005
    voiced = rms > .025
    if len(rms) != len(rendered) or not quiet.any() or not voiced.any():
        raise ValueError("Comparison needs both speech and pauses")
    stats = dict(
        tracked_frames=len(dst), source_frames=len(src), output_sha256=receipt["output"],
        median_eye_span_px=float(np.median(span)), min_landmark_score=float(np.min(scores)),
        mouth_width_px=float(np.median(src[:, 54, 0] - src[:, 48, 0])),
        lateral_jaw_center_px=describe(np.abs(lateral) * span),
        lateral_jaw_center_pct_eye_span=describe(100 * np.abs(lateral)),
        lateral_jaw_points_mean_abs_px=describe(np.abs(delta[:, :, 0]).mean(1)*span),
        chin_vertical_change_px=describe(np.abs(delta[:, 8, 1])*span),
        quiet_frames=int(quiet.sum()), voiced_frames=int(voiced.sum()),
        source_gap_pct_eye_span=describe(100 * ingap),
        speech_gap_pct_eye_span=describe(100 * outgap[voiced]),
        quiet_gap_pct_eye_span=describe(100 * outgap[quiet]),
        p05_p95_eye_midpoint_range_px=np.ptp(np.percentile(center, [5, 95], axis=0), axis=0).tolist(),
        worst_jaw_frame=int(np.argmax(np.abs(lateral)*span)),
        widest_mouth_frame=int(np.argmax(outgap)),
        scope="2D DWPose estimate of differences between source and output, normalized by the eyes. The same tracker prepares the cache. Includes articulation and detection error. No A/V score or long-term drift claim.")
    (folder / "qa.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.savez_compressed(folder / "review.npz", points=dst, score=scores, rms=rms,
                        lateral_eye_spans=lateral, gap_eye_spans=outgap)
    return rendered, center, float(np.median(span))


def mount(who, detail):
    # Same panel geometry and no overlays on either source.
    h = 736 if detail else 1248
    bg = Image.new("RGB", (1440, h+112), "#12151c")
    pen = ImageDraw.Draw(bg)
    f = ImageFont.truetype("Jakarta-SemiBold.ttf", 34)
    small = ImageFont.truetype("Jakarta-SemiBold.ttf", 24)
    for x, label, color in [(12, "Head & shoulders", "#a6c8f9"), (724, "Standing", "#84ebc8")]:
        pen.rounded_rectangle((x+9, 35, x+16, 65), radius=3, fill=color)
        pen.text((x+34, 49), label, font=f, anchor="lm", fill="white")
        pen.text((x+688, 51), who.title() + ("   /   Detail" if detail else ""), font=small, fill=color, anchor="rm")
    return np.ascontiguousarray(np.asarray(bg)[:, :, ::-1])


def panels(inputs, template, detail):
    # Use a constant crop for each face. Framewise recentering could obscure jitter.
    matrices = []
    for _, center, span in inputs:
        scale = 222 / span
        x, y = np.median(center, axis=0)
        matrices.append(np.array([[scale, 0, 352-scale*x], [0, scale, 235-scale*y]]))
    for i in range(len(inputs[0][0])):
        frame = template.copy()
        for x, bundle, matrix in zip([12, 724], inputs, matrices):
            src = bundle[0][i]
            if detail:
                src = cv2.warpAffine(src, matrix, (704, 736), flags=cv2.INTER_LANCZOS4,
                                     borderMode=cv2.BORDER_REPLICATE)
            if src.shape != frame[100:-12, x:x+704].shape:
                raise ValueError("This review layout expects 704 x 1248 sources")
            frame[100:-12, x:x+704] = src
        yield frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", type=Path, default=Path("../job"))
    args = p.parse_args()
    cv2.setNumThreads(3)
    out = args.job / "review"
    out.mkdir(exist_ok=True)
    wav = args.job / "speech.wav"
    model = Pose()
    for who in ["blair", "mei"]:
        values = []
        for view in ["close", "wide"]:
            folder = args.job / f"{who}_{view}"
            print("Inspecting", folder)
            values.append(audit(folder, wav, model))
        if len(values[0][0]) != len(values[1][0]):
            raise ValueError("Mismatched panel lengths")
        for detail in (False, True):
            name = who + ("-detail" if detail else "-comparison")
            tpl = mount(who, detail)
            frames = list(panels(values, tpl, detail))
            target = out / (name + ".mp4")
            encode(target, frames, 25, wav)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(target), "-vf",
                            "select='eq(n,8)+eq(n,21)+eq(n,48)+eq(n,84)+eq(n,98)+eq(n,120)',scale=540:-2,tile=2x3",
                            "-frames:v", "1", "-q:v", "2", str(out / (name+".jpg"))], check=True)
            del frames
            print("Verified", target)
        del values


if __name__ == "__main__":
    main()
