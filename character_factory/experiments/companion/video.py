"""Keep the H3 colour matrix explicit, and avoid a PNG-to-video exposure cut at the seam."""
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Without these flags the 8-bit conversion rounds down and leaves a slight green tint.
ROUND = "flags=bicubic+accurate_rnd+full_chroma_int"
TAGS = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "iec61966-2-1"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decode(path, w, h):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(path),
                                    "-an", "-vf", f"scale=in_color_matrix=bt709:out_range=pc:{ROUND}",
                                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    return np.frombuffer(data, np.uint8).reshape((-1, h, w, 3))


def encode(path, frames, fps, speech=None):
    h, w = frames[0].shape[:2]
    tmp = path.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-y", "-nostdin", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if speech:
        cmd += ["-i", str(speech), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd += ["-vf", f"scale=in_range=pc:out_range=tv:out_color_matrix=bt709:{ROUND},format=yuv420p", *TAGS,
            "-c:v", "libx264", "-preset", "fast", "-threads", "5"]
    if speech:
        cmd += ["-crf", "15"]
    else:
        # Force an IDR at the loop return, use inter prediction inside for temporal stability.
        cmd += ["-qp", "14", "-x264-params", f"keyint={len(frames)-1}:min-keyint=1:scenecut=0:bframes=0:ipratio=1"]
    cmd += ["-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for frame in frames:
            pipe.stdin.write(frame.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encode failed")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(tmp),
                    "-f", "null", "-"], check=True)
    tmp.replace(path)


def quantiles(frames):
    return np.stack([np.percentile(frame[::6, ::6].reshape(-1, 3), [8, 30, 50, 72, 92], axis=0)
                     for frame in frames])


def wall(frames):
    """The still background on both sides of her head, above anything that moves."""
    h, w = frames.shape[1:3]
    return np.concatenate((frames[:, :h // 3, :w // 8], frames[:, :h // 3, -(w // 8):]), axis=2)


def stabilize(frames, first=None, reference=None):
    """Even out colour drift and close the loop.

    first: picture both ends ease into, so several clips can follow one another.
    reference: region to judge the drift from. Moving hands change the whole picture's colours.
    """
    # Bound channel corrections. Keep genuine motion and local texture intact.
    tables = quantiles(frames if reference is None else reference(frames))
    target = np.median(tables[8:-8], axis=0)
    # A one-code-value histogram fluctuation should not introduce a colour pulse.
    drift = target - tables
    correction = np.sign(drift) * np.clip(np.abs(drift) - 1, 0, 10)
    correction = gaussian_filter1d(correction, 0.8, axis=0, mode="nearest")
    out = np.empty_like(frames)
    levels = np.arange(256)
    for i, frame in enumerate(frames):
        for c in range(3):
            anchors, indices = np.unique(tables[i, :, c], return_index=True)
            delta = np.interp(levels, anchors, correction[i, indices, c])
            lut = np.rint(np.clip(levels + delta, 0, 255)).astype(np.uint8)
            out[i, :, :, c] = np.maximum.accumulate(lut)[frame[:, :, c]]
    # FL2VA sometimes holds almost identical frames at either edge while leaving
    # a small change between the two ends. Ease into the first decoded frame.
    if first is not None:
        out[0] = first
    for side, duration in ((1, 4), (-1, 8)):
        for i in range(1, duration):
            t = i / duration
            weight = t * t * (3 - 2 * t)
            j = i if side == 1 else -1 - i
            out[j] = np.rint(weight * out[j].astype(np.float32) + (1-weight) * out[0]).astype(np.uint8)
    out[-1] = out[0]
    return out


def colour_report(frames):
    table = quantiles(frames)
    sample = frames[:, ::6, ::6].astype(np.float32)
    step = np.abs(np.diff(sample, axis=0)).mean(axis=(1, 2, 3))
    strip = np.concatenate((sample[:, :, :4], sample[:, :, -4:]), axis=2)
    return dict(channel_quantile_temporal_std=float(table.std(0).mean()),
                edge_strip_mean_colour_range_bgr=np.ptp(strip.mean((1, 2)), axis=0).tolist(),
                first_step=float(step[0]), last_step=float(step[-1]),
                median_step=float(np.median(step)), max_step=float(step.max()),
                loop_exact=bool(np.array_equal(frames[0], frames[-1])))
