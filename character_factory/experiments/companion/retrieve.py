"""Pull only known outputs via SSH, verifying each SHA-256 before publishing locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
import time

KEYS = ["blair_wide", "mei_wide", "blair_close", "mei_close"]


def names(batch):
    if batch == "pauses":
        return ["pauses/receipt.json", "pauses/blair-pauses.mp4", "pauses/mei-pauses.mp4"] + [f"pauses/{k}.mp4" for k in KEYS]
    if batch == "review":
        return [f"review/{who}-{view}.{ext}" for ext in ["mp4", "jpg"]
                for view in ["comparison", "detail"] for who in ["blair", "mei"]]
    if batch == "bundles":
        return [f"bundles/{key}.{ext}" for ext in ["json", "tar"] for key in KEYS]
    if batch == "talk":
        return [f"{key}/{name}" for name in ["talk.mp4", "idle.mp4", "render.json",
                "colour.json", "qa.json", "track.npz", "review.npz"] for key in KEYS]
    return [f"{batch}/{name}" for name in ["raw.mp4", "graph.json", "probe.json", "state.json", "history.json"]]


def label(value):
    # These names go into a remote shell command.
    if not re.fullmatch(r"[a-z0-9_-]+(/[a-z0-9_-]+)*(\.[a-z0-9]+)?", value):
        raise argparse.ArgumentTypeError(f"Unexpected name {value}")
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(options, listing, root, remote):
    def fetch(name):
        target = root / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.is_file():
            if digest(target) == listing[name]:
                return
            raise RuntimeError(f"Existing file differs, inspect before replacing {target}")
        part = target.with_suffix(target.suffix + ".downloading")
        for attempt in range(4):
            offset = part.stat().st_size if part.exists() else 0
            with part.open("ab") as stream:
                try:
                    subprocess.run(options + [f"cd {remote} && tail -c +{offset+1} {name}"], stdout=stream,
                                   check=True, timeout=1100)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    time.sleep(3)
                    continue
            if digest(part) == listing[name]:
                part.replace(target)
                print("Verified", name, target.stat().st_size, flush=True)
                return
            part.unlink()
        raise ValueError(f"Incomplete or incorrect {name}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, listing))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=label, help="A shot, or review, bundles, talk or pauses")
    p.add_argument("output", type=Path)
    p.add_argument("--files", nargs="+", type=label, help="Fetch these job files in place of the usual set")
    p.add_argument("--ssh", required=True, help="SSH host alias or user@address")
    p.add_argument("--options", default="", help="Trusted local SSH options")
    args = p.parse_args()
    if args.ssh.startswith("-"):
        p.error("Expected a host")
    paths = args.files or names(args.batch)
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", *shlex.split(args.options), args.ssh]
    remote = "/workspace/companion/job"
    manifest = subprocess.check_output(cmd + [f"cd {remote} && sha256sum " + " ".join(paths)], text=True)
    listing = dict()
    for line in manifest.splitlines():
        value, key = line.split()
        if not re.fullmatch("[a-f0-9]{64}", value) or key not in paths:
            raise ValueError("Unexpected remote file")
        listing[key] = value
    if set(paths) != set(listing):
        raise ValueError("Remote manifest incomplete")
    download(cmd, listing, args.output, remote)
    (args.output / f"{args.batch}.sha256").write_text(manifest)


if __name__ == "__main__":
    main()
