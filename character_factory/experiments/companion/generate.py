"""Render matching FL2VA clips on a private ComfyUI worker. Resume by prompt ID."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

SERVER = "http://127.0.0.1:8188"
SUBJECTS = {
    "blair": "a platinum blonde woman with a straight bob, silver earrings, black T-shirt and black leather blazer against a slate blue-grey wall",
    "mei": "a woman with straight black hair behind her shoulders, tiny gold studs and a dark chocolate knit top in the warm taupe room",
}
FRAMES = {
    "close": "Chest-up portrait with the exact same shoulders and headroom as the supplied frame.",
    "wide": "Standing portrait from the crown down to the thighs as in the supplied frame. A tiny relaxed weight shift through the hips returns smoothly. Hands stay in the pockets throughout.",
}
KEYS = [f"{who}_{view}" for view in ("wide", "close") for who in SUBJECTS]


def describe(key):
    who, view = key.split("_")
    return f"""visual_style: A single photorealistic vertical portrait of {SUBJECTS[who]}. The supplied first and last frames are identical. {FRAMES[view]} Locked tripod, constant focal length, framing and distance.

integrated_multimodal_description: [Shot 1] She listens attentively, with a little warmth in her eyes. Her lips rest gently together and her jaw stays relaxed. Her gaze rests on the lens. Her head drifts very slightly to one side and eases back toward center, smooth and slow. Face stays nearly frontal with both eyes visible, chin level. She blinks naturally once and reopens her eyes promptly. One easy breath lifts the upper chest and neckline very slightly, followed by a longer gradual exhale. The head follows that rise just perceptibly. The sideways movement is independent of her breath. Shoulders stay relaxed. She eases back into the opening position with eyes open. The background, skin and hair colors, clothes, lighting, white balance and exposure stay constant.

overall_soundscape: Quiet room tone.
non_diegetic_music: N/A"""


def shot(job, key, seed, steps):
    """Prompt, source picture and output name. A staged prompt file gets a folder per take."""
    file = job / "prompts" / f"{key}.txt"
    if not file.is_file():
        return describe(key), job / "inputs" / f"{key}.png", key
    picture = job / "inputs" / (key.split("_")[0] + ".png")
    return file.read_text().strip(), picture, f"{key}_s{seed}_n{steps}"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def graph_for(h3, name, prompt, filename, args):
    g = h3.graph(filename, prompt, args.frames, args.seed, f"companion/{name}")
    config = SimpleNamespace(width=args.width, height=args.height, mode="fl2va", steps=args.steps)
    return h3.adapt_graph(g, config, filename, filename)


def render(h3, key, job, comfy_input, args):
    prompt, src, key = shot(job, key, args.seed, args.steps)
    out = job / key
    out.mkdir(exist_ok=True)
    done = out / "state.json"
    raw = out / "raw.mp4"
    anchor = out / "anchor.png"
    if not anchor.exists():
        size = f"{args.width}:{args.height}"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src),
                        "-vf", f"scale={size}:force_original_aspect_ratio=increase:flags=lanczos,crop={size},setsar=1",
                        "-frames:v", "1", str(anchor)], check=True)
    name = "portrait_" + sha(anchor)[:16] + ".png"
    image = comfy_input / name
    if not image.exists():
        image.write_bytes(anchor.read_bytes())
    if sha(image) != sha(anchor):
        raise RuntimeError("Conditioning image mismatch")
    graph = graph_for(h3, key, prompt, name, args)
    graph_file = out / "graph.json"
    if done.exists():
        state = json.loads(done.read_text())
        if (state["source_sha256"] != sha(src) or graph != json.loads(graph_file.read_text())
                or state["graph_sha256"] != sha(graph_file)):
            raise RuntimeError("Use a new output folder for changed parameters")
        if state.get("complete") and raw.exists() and sha(raw) == state["raw_sha256"]:
            return
        if "prompt_id" not in state:
            raise RuntimeError("Interrupted submission. Check ComfyUI history before another request.")
    else:
        h3.preflight(SERVER, graph)
        queue = h3.request_json(SERVER, "/queue")
        if queue["queue_running"] or queue["queue_pending"]:
            raise RuntimeError("Expected an empty private queue")
        h3.atomic_json(graph_file, graph)
        state = dict(start=time.time(), key=key, source_sha256=sha(src), anchor_sha256=sha(anchor),
                     graph_sha256=sha(graph_file), client_id=str(uuid.uuid4()))
        h3.atomic_json(done, state)
        reply = h3.request_json(SERVER, "/prompt", {"prompt": graph, "client_id": state["client_id"]})
        if reply.get("node_errors") or not reply.get("prompt_id"):
            raise RuntimeError(str(reply))
        state["prompt_id"] = reply["prompt_id"]
        h3.atomic_json(done, state)
    print(key, state["prompt_id"], flush=True)
    history = h3.wait_prompt(SERVER, state["prompt_id"], min(2400, args.deadline - time.time() - 180))
    h3.atomic_json(out / "history.json", history)
    if history["status"]["status_str"] != "success" or history["prompt"][2] != graph:
        raise RuntimeError("GPU job failed or unexpected graph ran. Inspect history.json.")
    h3.completed_video(SERVER, history, raw)
    proof = h3.probe(raw, args.frames, args.width, args.height)
    h3.atomic_json(out / "probe.json", proof)
    state.update(complete=True, elapsed=time.time()-state["start"], raw_sha256=sha(raw))
    h3.atomic_json(done, state)
    print("Verified", key, state["elapsed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/workspace/companion"))
    p.add_argument("--width", type=int, default=704)
    p.add_argument("--height", type=int, default=1248)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--keys", nargs="+", default=KEYS, help="A standing-trial shot, or the name of a file in job/prompts")
    p.add_argument("--deadline", type=float, required=True, help="UTC epoch seconds for GPU shutdown")
    args = p.parse_args()
    if args.width % 32 or args.height % 32 or args.frames % 17 != 5 or min(args.width, args.height, args.frames) < 32:
        p.error("Expected multiples of 32 and length of 17k + 5")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "runtime-src/lib/h3"))
    import run_h3_lowvram as h3
    job = root / "job"
    unknown = [k for k in args.keys if k not in KEYS and not (job / "prompts" / f"{k}.txt").is_file()]
    if unknown:
        p.error(f"No prompt for {unknown}")
    with (job / "generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in args.keys:
            if time.time() > args.deadline - 900:
                raise RuntimeError("Reserved remaining time for retrieval and shutdown")
            render(h3, key, job, root / "runtime/ComfyUI/input", args)


if __name__ == "__main__":
    main()
