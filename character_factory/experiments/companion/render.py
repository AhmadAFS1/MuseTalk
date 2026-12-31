"""Prepare loopable MuseTalk avatars and render a controlled CUDA comparison."""
import argparse
import json
from pathlib import Path
import time
import wave

import cv2
import numpy as np
import torch
from transformers import WhisperModel
from musetalk.models.unet import UNet
from musetalk.models.vae import VAE
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.blending import get_image_blending, get_image_prepare_material
from musetalk.utils.face_parsing import FaceParsing

from track import Pose, geometry
from video import colour_report, decode, encode, sha, stabilize


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def audio_features(audio):
    processor = AudioProcessor("models/whisper")
    whisper = WhisperModel.from_pretrained("models/whisper", local_files_only=True).eval().half().cuda()
    with wave.open(str(audio)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError("16 kHz mono PCM16 required")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if len(data) % 640 or len(data) > 30*16000:
        raise ValueError("Expected whole 25 fps frames up to 30 seconds")
    inputs = processor.feature_extractor(data, sampling_rate=16000, return_tensors="pt").input_features
    features = processor.get_whisper_chunk([inputs], torch.device("cuda"), torch.float16,
                                           whisper, len(data), fps=25)
    if features.shape != (len(data)//640, 50, 384):
        raise ValueError(features.shape)
    return features.cuda().half()


def parser_model():
    root = Path("models/face-parse-bisent")
    legacy = root / "legacy.pth"
    if sha(legacy) != "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8":
        raise ValueError("Wrong ResNet file")
    if sha(root / "79999_iter.pth") != "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567":
        raise ValueError("Wrong face parser")
    # The pinned 2017 ResNet uses the legacy Torch archive. Re-serialize its state only.
    torch.save(torch.load(legacy, map_location="cpu", weights_only=False), root / "resnet18-5c106cde.pth")
    return FaceParsing(left_cheek_width=90, right_cheek_width=90)


def get_loop(folder, first=None, reference=None):
    state = json.loads((folder / "state.json").read_text())
    if not state["complete"] or state["raw_sha256"] != sha(folder / "raw.mp4"):
        raise ValueError(f"Incomplete source {folder}")
    meta = json.loads((folder / "graph.json").read_text())["7"]["inputs"]
    w, h = meta["width"], meta["height"]
    raw = decode(folder / "raw.mp4", w, h)
    clean = stabilize(raw, first, reference)
    path = folder / "idle.mp4"
    encode(path, clean, 24)
    images = decode(path, w, h)
    if len(images) != meta["length"] or not np.array_equal(images[0], images[-1]):
        raise RuntimeError("Loop endpoints or length do not match")
    write(folder / "colour.json", dict(raw=colour_report(raw), idle=colour_report(images)))
    return images


def cache_avatar(folder, images, points, vae, parser):
    n, h, w, _ = images.shape
    boxes = geometry(points, w, h)
    root = folder / "avatar"
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(exist_ok=True)
    masks, regions, tensors = [], [], []
    names = [f"frames/{i:04d}.jpg" for i in range(n)]
    matte = [f"masks/{i:04d}.png" for i in range(n)]
    torch.manual_seed(42)
    for i, (image, box) in enumerate(zip(images, boxes.tolist())):
        x, y, right, bottom = box
        crop = cv2.resize(image[y:bottom, x:right], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        tensors.append(vae.get_latents_for_unet(crop))
        mask, region = get_image_prepare_material(image, box, fp=parser, mode="jaw")
        if mask.max() < 128 or np.count_nonzero(mask) < 100:
            raise ValueError(f"Empty jaw mask in frame {i}")
        masks.append(mask)
        regions.append(region)
        if not (cv2.imwrite(str(root / names[i]), image, [cv2.IMWRITE_JPEG_QUALITY, 96]) and
                cv2.imwrite(str(root / matte[i]), mask)):
            raise OSError("Avatar cache write failed")
    tensor = torch.cat(tensors).half()
    if tensor.shape != (n, 8, 32, 32) or not torch.isfinite(tensor).all():
        raise ValueError("Invalid avatar latents")
    tensor.cpu().numpy().astype("<f2").tofile(root / "latents_f16.bin")
    write(root / "avatar.json", dict(
        avatar_id=folder.name, fps=24, video_fps=24, frame_width=w, frame_height=h,
        unique_frames=n, cycle_length=n, ping_pong=False, frames=names, masks=matte,
        mask_width=masks[0].shape[1], mask_height=masks[0].shape[0],
        coords=boxes.tolist(), mask_coords=regions,
        latents=dict(file="latents_f16.bin", shape=list(tensor.shape), dtype="float16"),
        window=dict(padding_left_steps=4, padding_right_steps=12, steps=10, layers=5,
                    feature_fps=50, layout="(step, layer) -> 50 rows of 384"),
        blend=dict(fixed_point=True, shrink_mask_bbox=True, face_resize="cv2 INTER_LINEAR"),
        experiment="DWPose ONNX with face-centred second pass and periodic smoothing",
        source_sha256=sha(folder / "idle.mp4")))
    return tensor, boxes.tolist(), masks, regions


def animate(images, cache, cond, network, vae, batch=4, indices=None):
    latents, boxes, masks, regions = cache
    if indices is None:
        indices = [(n * 24 // 25) % len(images) for n in range(len(cond))]
    results = []
    step = torch.zeros(1, device="cuda", dtype=torch.long)
    for i in range(0, len(cond), batch):
        idx = indices[i:i+batch]
        speech = network.pe(cond[i:i+batch])
        face = network.model(latents[idx], step, encoder_hidden_states=speech).sample
        if not torch.isfinite(face).all():
            raise ValueError("Nonfinite UNet output")
        for j, patch in zip(idx, vae.decode_latents(face)):
            x, y, right, bottom = boxes[j]
            patch = cv2.resize(patch, (right-x, bottom-y), interpolation=cv2.INTER_LINEAR)
            results.append(get_image_blending(images[j].copy(), patch, boxes[j], masks[j], regions[j]))
    if len(results) != len(cond):
        raise RuntimeError("Missing speech frames")
    return results, indices


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", type=Path, default=Path("../job"))
    args = p.parse_args()
    cv2.setNumThreads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the rented CUDA worker")
    for record in json.loads(Path("verified.json").read_text()):
        if sha(Path("models") / record["path"]) != record["sha256"]:
            raise ValueError("Model input changed")
    print("Loading models", torch.cuda.get_device_name())
    wav = args.job / "speech.wav"
    cond = audio_features(wav)
    tracker = Pose()
    parser = parser_model()
    vae = VAE("models/sd-vae", use_float16=True)
    vae.vae.eval()
    network = UNet("models/musetalkV15/musetalk.json", "models/musetalkV15/unet.pth", use_float16=True)
    network.model.eval()
    network.pe.cuda().half().eval()
    for key in args.keys:
        out = args.job / key
        print("Packaging", key)
        start = time.monotonic()
        images = get_loop(out)
        print("Tracking", key, images.shape)
        lm, scores = tracker.track(images)
        print("Building avatar", key)
        cache = cache_avatar(out, images, lm, vae, parser)
        print("Rendering", key, len(cond))
        result, indices = animate(images, cache, cond, network, vae)
        clip = out / "talk.mp4"
        encode(clip, result, 25, wav)
        write(out / "render.json", dict(model="MuseTalk v1.5 UNet + SD-VAE", device=torch.cuda.get_device_name(),
             seconds=time.monotonic()-start, render_fps=25, source_frames=len(images), output_frames=len(indices),
             source_indices=indices, source=sha(out/"idle.mp4"), wav=sha(wav), output=sha(clip)))
        np.savez_compressed(out / "track.npz", landmarks=lm, scores=scores)
        print("Ready", key, sha(clip))
        del cache, images, result


if __name__ == "__main__":
    main()
