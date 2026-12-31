# Matched standing and close-up avatars

This opt-in comparison uses a private Linux GPU worker. It leaves the production factory, poses and app catalog unchanged. It generates four H3 listening loops, feeds each through the release MuseTalk modules with identical speech, and exports two comparisons with optional magnified detail. The wide view ends at the thighs, as in the supplied composition reference.

## Prepare the input set

Use a folder with the layout below. The wide portrait should already show the same person as the close portrait, including their hairstyle, lighting, expression, room and outfit. For this run, Codex generated the wider views from the close portraits and saved the prompts alongside the PNGs.

```
blair/close/source.png
blair/wide/source.png
mei/close/source.png
mei/wide/source.png
speech.wav
```

The pilot uses a shared 5.12 s, 16 kHz mono 16-bit voice fixture. Each source is a separate first-and-last-frame render, 124 frames at 24 fps, 704 × 1248, seed 44, eight steps. The first 128 speech frames cover 5.12 s at 25 fps. Camera distance is the intended difference. Independently sampled motion and slight identity changes from expanding the image are possible confounders.

From this directory, set the paths to the local H3 repo, the input folder and the LumaTalk font. Stage into a new folder outside the source tree. The staging script only copies the selected files and exports the pinned H3 code. It does not access cloud credentials or run a model.

```bash
python3 stage.py "$H3" "$INPUTS" "$LINGUA/assets/fonts/Jakarta-SemiBold.ttf" "$STAGE"
```

## Run on the rented GPU

Use an empty private worker with a CUDA 13 capable driver, Ubuntu 22.04, Python 3.10, outbound HTTPS and room for the models and packages. The trial used 120 GB disk, a 16 GB RTX 5060 Ti and approximately 60 GB host RAM. The staging scripts assume the worker is disposable and install system packages. The rental and its billing cutoff are managed separately. Set an independent shutdown deadline before starting. Never send local account credentials to the GPU.

Copy only the contents of the staging folder into `/workspace/companion` on the GPU. All commands in the following block run on the worker. Set `DEADLINE` to that rental's absolute shutdown time in Unix seconds.

```bash
set -euo pipefail
cd /workspace/companion
(cd job && sha256sum -c sha256.txt)
bash setup.sh > setup.log 2>&1
(cd muse && bash setup_muse.sh && bash parser.sh && bash run_muse.sh check_tracks.py && bash run_muse.sh test_companion.py)
bash queue.sh "$DEADLINE" > batch.log 2>&1
bash finish.sh > finish.log 2>&1
# Optional second pass to A/B the idle mouth during longer silences
(cd muse && bash run_muse.sh pauses.py > pause.log 2>&1)
```

The first script starts loopback-only ComfyUI, checks the pinned MiniMax FL2VA weights, and writes `setup.exit`. The H3 worker uses the existing graph builder and fetches the MP4 from the exact prompt's SaveVideo result. It checks the graph recorded in history and probes the file before marking a shot complete. `generate.py` resumes known prompt IDs and refuses to guess after an ambiguous submission. Inspect the private queue and job history before retrying. A take with changed inputs needs a new directory.

The worker tests check crop geometry, periodic smoothing, rejection of unstable tracking, colour and seam handling, and the pause envelope. The queue order is Blair standing, Mei standing, Blair close, Mei close. The server releases H3 weights before loading the MuseTalk UNet. The comparison uses the actual v1.5 SD-VAE, Whisper, positional encoding, face parser and jaw compositing code. This pilot uses DWPose ONNX with a fixed second crop and periodic smoothing. It differs from the default production MMPose box. It also differs from the shipping phone renderer, which uses a distilled student and TAESD. Each avatar is packaged with the existing iOS exporter for later testing. This is an offline evaluation only.

## Hand gesture clips

A second trial on the same setup. Each woman has one picture with her hands out, `{who}.png`, and one prompt file per clip, `{who}-{idle,open-palm,both-hands,hand-on-chest}.txt`. Clips are 158 frames.

```bash
python3 stage_gestures.py "$H3" "$STILLS" "$PROMPTS" "$SPEECH" "$LINGUA/assets/fonts/Jakarta-SemiBold.ttf" "$STAGE"
```

On the worker, run the same two setup lines as above, then the takes, written as prompt:seed:steps. Start with one gesture at two step counts and look at the fingers before rendering the rest.

```bash
bash takes.sh "$DEADLINE" mei_open-palm:44:8 mei_open-palm:44:20
bash speak.sh mei mei_idle_s44_n20 mei_open-palm_s44_n20 mei_both-hands_s44_n20 mei_hand-on-chest_s44_n20
```

On the Mac, fetch a finished take and make its contact sheet. `hands.jpg` shows 16 frames. The printed number compares the last frames with the opening pose; compare it with the idle clip's number.

```bash
python3 retrieve.py mei_open-palm_s44_n8 "$OUTPUT" --ssh "$GPU"
python3 check_takes.py "$OUTPUT/mei_open-palm_s44_n8"
python3 retrieve.py talk-mei "$OUTPUT" --ssh "$GPU" --files talk/mei.mp4 talk/mei.json
```

## Evaluate pauses

The standard recording preserves the model output. The optional offline pass computes a 40 ms RMS for each audio frame and finds at least seven consecutive frames below 0.005 full scale. It blends each frame toward its matching idle frame using a three-frame cosine transition at the speech boundaries. This requires future audio. A streaming implementation would need silence timing from the TTS scheduler or separate testing of the lookahead cost.

Keep both recordings. Visually check the teeth, closed lip line and any sudden change in sharpness as the idle fades back. The gap between two estimated inner-lip landmarks is unreliable at this scale. The pause pass is a video fix for review only. The phone bundle has the unchanged idle, face data and latents.

## Retrieve and verify

After `finish.exit` reads zero and `finish.log` says `REVIEW_READY`, use the following from a trusted workstation. Set `GPU` to the SSH alias for that exact worker, or pass a user and address plus `--options` for the port, known hosts and key. The downloader resumes partial transfers, verifies the SHA-256 of each file and refuses to replace an existing different result.

```bash
for batch in review blair_wide mei_wide blair_close mei_close talk bundles; do
  python3 retrieve.py "$batch" "$OUTPUT" --ssh "$GPU"
done
# Include pauses only when the optional pass ran
python3 retrieve.py pauses "$OUTPUT" --ssh "$GPU"
python3 -B verify.py "$OUTPUT" --inputs "$INPUTS" --pauses
# Optional macOS data validation with the real MuseTalkStudentQA parser
bash verify_phone.sh "$OUTPUT"
```

The Python verifier uses Python 3.10+, FFmpeg and ffprobe. Omit the pauses retrieval and the `--pauses` flag for the standard batch alone. The Swift check uses Xcode command-line tools to validate the tar layout, every image header and bounds, and every FP16 latent via the existing loader. It extracts into a temporary directory and does not launch the app.

Watch `review/*-comparison.mp4` and `pauses/*-pauses.mp4` at phone size. Check `review/*-detail.mp4` for mouth and jaw artifacts using the same eye scale on both sides and a constant crop per clip. The per-shot folders contain the workflow, native H3 output, silent loop, talking recording, tracking arrays, colour report and jaw measurements. The raw H3 audio is discarded from the delivered videos. The signed production catalog is independent of the archives in `bundles/`.

Review the results and verify retrieval before releasing the worker. Confirm that the task-owned instance has disappeared from inventory. A process exit alone does not end billing.
