"""Join one woman's silent clips, idle first, and let MuseTalk speak over the whole take."""
import argparse
import json
from pathlib import Path
import wave

import cv2
import numpy as np

from pauses import gate
from video import encode, sha, wall


def join(clips):
    """Every clip ends on the picture the next one starts with, so show that picture once."""
    parts = [c[:-1] for c in clips[:-1]] + [clips[-1]]
    if isinstance(clips[0], list):
        return [item for part in parts for item in part]
    if isinstance(clips[0], np.ndarray):
        return np.concatenate(parts)
    import torch
    return torch.cat(parts)


def fit(pcm, frames):
    """Cut the silence after the last word, so the sound ends with the last picture."""
    kept = pcm[:frames * 640]
    if len(kept) < len(pcm) and np.abs(pcm[len(kept):]).max() > .02:
        raise ValueError("Speech is longer than the clips")
    return kept


def close_pauses(spoken, images, indices, weights):
    """Show the untouched closed mouth while she is silent."""
    for i, w in enumerate(weights):
        if w < 1:
            spoken[i] = cv2.addWeighted(spoken[i], float(w), images[indices[i]], 1 - float(w), 0)
    return spoken


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("takes", nargs="+", help="Take folders in playing order")
    p.add_argument("--job", type=Path, default=Path("../job"))
    args = p.parse_args()
    import torch
    import render
    cv2.setNumThreads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the rented CUDA worker")
    for record in json.loads(Path("verified.json").read_text()):
        if sha(Path("models") / record["path"]) != record["sha256"]:
            raise ValueError("Model input changed")
    wav = args.job / "speech.wav"
    with wave.open(str(wav)) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    with torch.inference_mode():
        cond = render.audio_features(wav)
        tracker, parser = render.Pose(), render.parser_model()
        vae = render.VAE("models/sd-vae", use_float16=True)
        vae.vae.eval()
        network = render.UNet("models/musetalkV15/musetalk.json", "models/musetalkV15/unet.pth", use_float16=True)
        network.model.eval()
        network.pe.cuda().half().eval()
        clips, caches, first = [], [], None
        for take in args.takes:
            folder = args.job / take
            print("Preparing", take, flush=True)
            images = render.get_loop(folder, first, wall)
            first = images[0] if first is None else first
            points, scores = tracker.track(images)
            np.savez_compressed(folder / "track.npz", landmarks=points, scores=scores)
            clips.append(images)
            caches.append(render.cache_avatar(folder, images, points, vae, parser))
        starts = np.cumsum([0] + [len(c) - 1 for c in clips[:-1]]).tolist()
        images, cache = join(clips), [join(list(part)) for part in zip(*caches)]
        del clips, caches
        # Show each 24 fps picture once at 25 fps. Repeating one a second makes moving hands hitch.
        pcm = fit(pcm, len(images))
        cond = cond[:len(pcm) // 640]
        print("Speaking", len(cond), "frames over", len(images), flush=True)
        spoken, indices = render.animate(images, cache, cond, network, vae, indices=list(range(len(cond))))
    # Shorter pauses keep the speaking mouth. Switching to the closed one and back looks like a flash.
    weights = gate(pcm, min_frames=12)
    out = args.job / "talk"
    out.mkdir(exist_ok=True)
    wav = out / f"{args.name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", None))
        f.writeframes((pcm * 32768).astype("<i2").tobytes())
    encode(out / f"{args.name}.mp4", close_pauses(spoken, images, indices, weights), 25, wav)
    render.write(out / f"{args.name}.json", dict(
        takes=args.takes, clip_starts=starts, source_indices=indices, mouth_mix=weights.tolist(),
        sources=[sha(args.job / t / "idle.mp4") for t in args.takes],
        wav=sha(wav), output=sha(out / f"{args.name}.mp4")))
    print("Ready", args.name, flush=True)


if __name__ == "__main__":
    main()
