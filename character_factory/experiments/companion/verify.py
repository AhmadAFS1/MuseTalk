"""Verify downloaded hashes, streams, and archive layout without executing remote code."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile

from retrieve import KEYS, names, digest


def require(condition, path):
    if not condition:
        raise ValueError(str(path))


def streams(path, expected, audio):
    output = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    parsed = json.loads(output)["streams"]
    frames, fps, w, h = expected
    video, = [s for s in parsed if s["codec_type"] == "video"]
    sound = [s for s in parsed if s["codec_type"] == "audio"]
    require(video["codec_name"] == "h264" and int(video["nb_frames"]) == frames, path)
    require(video["width"] == w and video["height"] == h and video["avg_frame_rate"] == f"{fps}/1", path)
    require(len(sound) == int(audio), path)
    if audio:
        require(abs(float(sound[0]["duration"]) - frames/fps) < 0.05, path)
    if fps == 25:
        return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
            "-map", "0:a:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"]).strip()


def check_tar(folder, key, source):
    package = folder / f"{key}.tar"
    record = json.loads((folder / f"{key}.json").read_text())
    require(digest(package) == record["sha256"] and package.stat().st_size == record["bytes"], key)
    with tarfile.open(package) as archive:
        items = archive.getmembers()
        require(all(x.isfile() or x.isdir() for x in items), key)
        require(len(items) == len({x.name for x in items}), key)
        require(all(".." not in Path(x.name).parts and not Path(x.name).is_absolute() for x in items), key)
        meta = json.load(archive.extractfile("avatar.json"))
        require(meta["source_sha256"] == source and meta["avatar_id"] == key, key)
        require(meta["unique_frames"] == meta["cycle_length"] == record["frames"] == 124, key)
        require(not meta["ping_pong"] and meta["video_fps"] == 24, key)
        require((meta["frame_width"], meta["frame_height"]) == (704, 1248), key)
        require(meta["latents"]["shape"] == [124, 8, 32, 32], key)
        require(archive.getmember("latents_f16.bin").size == 124*8*32*32*2, key)
        for kind in ("coords", "mask_coords", "masks", "frames"):
            require(len(meta[kind]) == 124, key)
        for file in meta["frames"] + meta["masks"]:
            require(archive.getmember(file).isfile() and archive.getmember(file).size > 0, file)
        require(len([x for x in items if x.isfile()]) == 250, key)


def verify(root, include_pauses, inputs=None):
    batches = KEYS + ["review", "talk", "bundles"] + (["pauses"] if include_pauses else [])
    hashes = {}
    for batch in batches:
        files = {}
        for line in (root / f"{batch}.sha256").read_text().splitlines():
            value, name = line.split()
            require(name in names(batch) and digest(root / name) == value, name)
            files[name] = value
        require(set(files) == set(names(batch)), batch)
        hashes.update(files)
    require(not list(root.rglob("*.downloading")), "Interrupted download")
    audio = set()
    speech = set()
    if inputs:
        speech.add(digest(inputs/"speech.wav"))
    if include_pauses:
        pauses = json.loads((root/"pauses"/"receipt.json").read_text())
        speech.add(pauses["source_wav"])
        weights = pauses["mouth_mix"]
        require(len(weights) == 128 and all(0 <= x <= 1 for x in weights), "Invalid pause envelope")
    for key in KEYS:
        folder = root / key
        state = json.loads((folder / "state.json").read_text())
        require(state["complete"] and state["raw_sha256"] == digest(folder / "raw.mp4"), key)
        history = json.loads((folder / "history.json").read_text())
        require(history["status"]["status_str"] == "success" and history["prompt"][1] == state["prompt_id"], key)
        require(history["prompt"][2] == json.loads((folder/"graph.json").read_text()), key)
        if inputs:
            who, view = key.split("_")
            require(state["source_sha256"] == digest(inputs/who/view/"source.png"), key)
        if include_pauses:
            record = pauses["takes"][key]
            require(record["sha256"] == hashes[f"pauses/{key}.mp4"] and
                    record["silent_frames"] == weights.count(0), key)
        require(state["graph_sha256"] == digest(folder / "graph.json"), key)
        require(json.loads((folder / "colour.json").read_text())["idle"]["loop_exact"], key)
        require(json.loads((folder / "qa.json").read_text())["tracked_frames"] == 128, key)
        receipt = json.loads((folder / "render.json").read_text())
        speech.add(receipt["wav"])
        require(receipt["source_indices"] == [i * 24 // 25 for i in range(128)], key)
        require(receipt["source"] == digest(folder / "idle.mp4") and receipt["output"] == digest(folder / "talk.mp4"), key)
        streams(folder/"raw.mp4", (124, 24, 704, 1248), True)
        streams(folder/"idle.mp4", (124, 24, 704, 1248), False)
        check_tar(root/"bundles", key, receipt["source"])
        print("Verified", key)
    for name in hashes:
        if name.endswith(".mp4") and not name.endswith(("/raw.mp4", "/idle.mp4")):
            w, h = ((1440, 848) if "detail" in name else (1440, 1360)
                    if any(s in name for s in ("comparison", "-pauses")) else (704, 1248))
            audio.add(streams(root / name, (128, 25, w, h), True))
    require(len(speech) == 1, "Speech sources differ")
    require(len(audio) == 1, "Encoded audio differs across recordings")
    print(len(hashes), "files match the rental. One common speech stream:", audio.pop().decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pauses", action="store_true")
    p.add_argument("--inputs", type=Path, help="Check the four original portraits and speech.wav")
    args = p.parse_args()
    verify(args.root, args.pauses, args.inputs)
