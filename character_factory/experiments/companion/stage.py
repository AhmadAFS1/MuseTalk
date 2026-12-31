"""Collect an allowlist of inputs for a fresh, private CUDA worker. No local inference."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import wave

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
H3_COMMIT = "e3b9b442ccb5efcdade72ba689920b11d2ddc580"


def stage(h3, assets, font, target):
    inputs = {(who+"_"+view+".png"): assets/who/view/"source.png"
              for who in ["blair", "mei"] for view in ["wide", "close"]}
    with wave.open(str(assets/"speech.wav")) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) != (16000, 1, 2, 81920):
            raise ValueError("Use the original 5.12 s mono 16 kHz PCM16 reference for this trial")
    if not all(f.is_file() for f in [*inputs.values(), font]):
        raise FileNotFoundError("Missing portrait or font")
    target.mkdir(parents=True, exist_ok=False)
    job = target/"job"
    (job/"inputs").mkdir(parents=True)
    for key, source in inputs.items():
        shutil.copyfile(source, job/"inputs"/key)
    shutil.copyfile(assets/"speech.wav", job/"speech.wav")
    paths = [job/"inputs"/k for k in sorted(inputs)] + [job/"speech.wav"]
    (job/"sha256.txt").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(job)}\n" for f in paths))
    stage_code(h3, font, target)


def stage_code(h3, font, target):
    for part in ["generate.py", "finish.sh", "queue.sh", "takes.sh", "speak.sh"]:
        shutil.copyfile(HERE/part, target/part)
    for part in ["setup.sh", "download_parallel_remote.py", "overlap_transfer.sh",
                 "serve_remote.sh", "transfer-requirements.lock.txt"]:
        shutil.copyfile(HERE/"bootstrap"/part, target/part)
    subprocess.run(["git", "-C", str(h3.resolve()), "archive", "--format=tar.gz",
                    "-o", str((target/"runtime-e3b9b442.tar.gz").resolve()), H3_COMMIT,
                    "install.sh", "lib/h3", "locks", "run.sh", "scripts", "start.sh"], check=True)
    muse = target/"muse"
    muse.mkdir()
    shutil.copyfile(font, muse/"Jakarta-SemiBold.ttf")
    for part in ["check_tracks.py", "compare.py", "cuda-model-pins.json", "fetch.py", "parser.sh",
                 "render.py", "pauses.py", "test_companion.py", "run_muse.sh", "setup_muse.sh", "track.py", "video.py",
                 "gestures.py"]:
        shutil.copyfile(HERE/part, muse/part)
    shutil.copyfile(REPO/"scripts/ios/pack_phone_bundle.py", muse/"pack_phone_bundle.py")
    for part in ["models/vae.py", "models/unet.py", "utils/audio_processor.py", "utils/blending.py",
                 "utils/face_parsing/__init__.py", "utils/face_parsing/model.py", "utils/face_parsing/resnet.py"]:
        output = muse/"musetalk"/part
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO/"musetalk"/part, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("h3", "assets", "font", "target"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    stage(a.h3, a.assets, a.font, a.target)
