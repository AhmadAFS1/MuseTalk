"""Collect the inputs for the hand gesture clips: one picture, four prompts and one longer speech file."""
import argparse
import hashlib
from pathlib import Path
import shutil
import wave

from stage import stage_code

CLIPS = ["idle", "open-palm", "both-hands", "hand-on-chest"]
FRAMES = 158


def spoken_frames(clips, frames=FRAMES):
    """25 fps speech frames that fit over 24 fps clips joined without their repeated last frame."""
    total = clips * (frames - 1) + 1
    return (total * 25 - 1) // 24 + 1


def pad_speech(source, target, clips=len(CLIPS)):
    """She listens through the idle clip and starts to talk when the first gesture clip starts."""
    with wave.open(str(source)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Use mono 16 kHz PCM16 speech")
        speech = f.readframes(f.getnframes())
    lead = b"\0" * (-(-(FRAMES - 1) * 25 // 24) * 1280)
    total = spoken_frames(clips) * 1280
    if len(lead) + len(speech) > total:
        raise ValueError("Speech is longer than the clips")
    with wave.open(str(target), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes((lead + speech).ljust(total, b"\0"))


def stage(h3, stills, prompts, speech, font, target):
    people = sorted(p.stem for p in stills.glob("*.png"))
    if not people:
        raise FileNotFoundError(f"No pictures in {stills}")
    job = target / "job"
    (job / "inputs").mkdir(parents=True)
    (job / "prompts").mkdir()
    for who in people:
        shutil.copyfile(stills / f"{who}.png", job / "inputs" / f"{who}.png")
        for clip in CLIPS:
            shutil.copyfile(prompts / f"{who}-{clip}.txt", job / "prompts" / f"{who}_{clip}.txt")
    pad_speech(speech, job / "speech.wav")
    paths = sorted(p for p in job.rglob("*") if p.is_file())
    (job / "sha256.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(job)}\n" for p in paths))
    stage_code(h3, font, target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("h3", "stills", "prompts", "speech", "font", "target"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    stage(a.h3, a.stills, a.prompts, a.speech, a.font, a.target)
