# Edge vs. Cloud Inference for Real-Time Gesture Recognition

A hand-gesture recognition pipeline that runs in three places: on a laptop, on a Raspberry Pi 5, and
as a cloud service. The project measures where it should run to feel instant: latency per stage,
frame rate, accuracy, bytes sent and cost, and how many players one cloud instance can serve.

**Question:** when does offloading inference to the cloud beat running on the device, and at what cost?

## What the pipeline does

```
camera frame ─► hand landmarks ─► gesture state ─► stroke ─► sigil
   (JPEG)      MediaPipe hand      zoom to start,   fingertip   template matcher
               landmarker (DNN)    pinch to draw,   path        over 26 sigils
                                   fist to lock
```

* The hand landmarker is a neural network (MediaPipe Tasks, 21 landmarks per hand).
* Gestures, stroke capture and sigil recognition are plain Python on top of those landmarks.
* Player state (gesture phase, stroke in progress) lives in a **session**, one per player.

## Four configurations

| `--mode` | Runs on this machine | Runs in the cloud | Sent over the network |
| --- | --- | --- | --- |
| `local` | everything | nothing | nothing |
| `remote_frames` | camera, JPEG encoding | hand network, gestures, sigils | every frame (JPEG) |
| `remote_landmarks` | camera, hand network | gestures, sigils | 21 landmarks (JSON) |
| `local_landmarks` | gestures, sigils (from a recorded landmark file) | nothing | nothing |

The same `service/engine.py` runs in-process for `local*` and inside the service for `remote*`, so the
numbers compare like with like.

## Layout

```
tracking/      camera, hand tracker, landmarks, gesture detector, stroke capture
recognition/   sigil recognizer (26 sigils) and its template matcher
service/       engine.py (the pipeline) and app.py (FastAPI service)
client/        backends.py (local / remote), live_demo.py, spellbook.py (scenes) and look.py (drawing)
bench/         record_clip, run_bench, loadtest, summarize
fonts/         optional fonts for the live demo (see scripts/download_fonts.sh)
clips/         recorded landmark clips for quick tests
data/          recorded sigil drawings used as extra templates
results/       benchmark output (CSV, JSON, charts)
tests/         unit tests
Dockerfile     builds the cloud service
```

## Setup

Mac (Apple Silicon, Python 3.12):

```
bash scripts/setup_mac.sh
source .venv/bin/activate
```

Raspberry Pi / Ubuntu:

```
bash scripts/setup_linux.sh
source .venv/bin/activate
```

Check the camera and run the tests:

```
python -m tracking.check_env      # lists cameras; put the right index in config.yaml
python -m pytest
```

Live demo, a small grimoire. It starts asleep; pinch and spread thumb and index quickly to wake it. The
book opens, three spell cards rise out of it and settle in the right-hand column, each showing the shape to
draw (the dot is where to start). Pinch and draw one in the air; when you let go it is cast, and three new
cards rise. A fist held for half a second closes the book. Keys: `q` quit, `r` start over, `n` new cards,
`m` switch mode, `h` hide the small speed readout.

```
bash scripts/download_fonts.sh           # optional: calligraphic fonts (the demo works without them)
python -m client.live_demo --mode local
python -m client.live_demo --mode local --quality low     # lighter drawing, for a Raspberry Pi
```

## The service

Run it locally:

```
pip install -r requirements-service.txt
uvicorn service.app:app --port 8080
```

or with Docker:

```
docker build -t gesture-service .
docker run -d -p 8080:8080 -e API_KEY=choose-a-secret --restart unless-stopped gesture-service
curl http://localhost:8080/health
```

| Endpoint | Body | Query |
| --- | --- | --- |
| `GET /health` | | |
| `POST /recognize/frame` | one JPEG frame, already cropped to 640 by 480 and mirrored | `session`, `t_ms`, optional `hand=false`, optional `candidates` (comma-separated sigils to choose between) |
| `POST /recognize/landmarks` | JSON, see below | |
| `DELETE /session/{id}` | | |

```json
{"session": "player-1", "t_ms": 1234.5,
 "hand": {"label": "Right", "score": 0.98, "points": [[0.51, 0.62, -0.01], "... 21 points in all"]},
 "candidates": ["Ring", "Slash", "Rise"]}
```

`hand` is `null` when no hand was found. `candidates` is optional: when given, the recognizer only chooses between those sigils (the live demo sends the three cards on offer). Both recognize endpoints answer with:

```json
{"session": "player-1", "t_ms": 1234.5, "phase": "drawing", "events": ["pinch_begin"],
 "hand_seen": true, "pinching": true, "fist": false, "point": [0.48, 0.55],
 "stroke": null,
 "timings_ms": {"decode": 0.0, "detect": 0.0, "gesture": 0.03, "recognize": 0.0, "total": 0.05}}
```

When a stroke has just ended, `stroke` holds `{"points", "label", "score", "best_label", "top3"}`
(`label` is `null` if nothing matched well enough). Frames also return the `hand` landmarks so a client can draw them.

Settings (environment variables): `API_KEY` (require this in the `X-API-Key` header), `MODEL_PATH`,
`SIGILS_PATH`, `CONFIG_PATH`, `MAX_SESSIONS`. Run **one** worker: sessions are kept in memory.
The service speaks plain HTTP; always set `API_KEY`, and delete the instance when you are done.

## Deploy on Google Cloud (outline)

Check prices and quotas on the Google Cloud pages before you start, and set a budget alert.

```
gcloud compute instances create gesture-cpu --zone us-east4-a --machine-type e2-standard-4 \
  --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud --tags gesture-service
gcloud compute firewall-rules create allow-gesture-8080 --allow tcp:8080 --target-tags gesture-service
gcloud compute ssh gesture-cpu --zone us-east4-a
# on the VM: install Docker, get the code, then build and run the container (see above)
```

Write down the machine type, zone and hourly price, and pass them to the benchmark with `--note`.
The MediaPipe hand model runs on the CPU in this setup, so a GPU instance may show little or no gain:
measure it and report what you see. Stop or delete instances when you are not testing.

## Benchmark workflow

1. **Record a clip** on the laptop. Start with the zoom gesture, then draw the sigils you list:

   ```
   python -m bench.record_clip clips/draw_guided2.mp4 --seconds 60 --expect Heart,Quake,Buckler,Shield
   ```

   Copy the same clip (`.mp4`, `.times.txt`, `.expect.txt`) to every machine you test from.
   All final results use `clips/draw_guided2.mp4`. `clips/draw.mp4` is our first clip: two of its strokes
   merged, so it scored 25% locally and 0% in the cloud, and we do not use it (its cloud results are kept
   in `results_old_clip/` for reference).

2. **Run each configuration.** Use a different `--label` for every machine or instance:

   ```
   python -m bench.run_bench --label mac  --mode local --video clips/draw_guided2.mp4
   python -m bench.run_bench --label pi5  --mode local --video clips/draw_guided2.mp4
   python -m bench.run_bench --label mac_to_gcp-cpu --mode remote_frames    --video clips/draw_guided2.mp4 --url http://SERVER_IP:8080 --note "e2-standard-4, us-east4-a"
   python -m bench.run_bench --label mac_to_gcp-cpu --mode remote_landmarks --video clips/draw_guided2.mp4 --url http://SERVER_IP:8080 --note "e2-standard-4, us-east4-a"
   ```

   Each command does one warm-up run and 3 measured runs, and writes `results/<label>.csv`.
   Without a camera, `--clip clips/clip_zoom_draw.jsonl` with `local_landmarks` or `remote_landmarks`
   tests the service using a recorded landmark file.

3. **Load test** (several players at once, each at 30 frames per second):

   ```
   python -m bench.loadtest --url http://SERVER_IP:8080 --label gcp-cpu --players 1,2,4,8 --seconds 30
   ```

4. **Summarize**, with charts and optional hourly prices for cost:

   ```
   python -m bench.summarize --plots --price anjali_to_gcp-cpu=0.15094164
   ```

### Final results

One recorded clip (`clips/draw_guided2.mp4`, 1,060 frames), one warm-up and three timed runs, 100% accuracy
in every setup. The cloud runs were sent from a MacBook M1 over wifi to a VM in us-east4-a.

| Setup | fps | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- |
| MacBook Pro M4, local (`mac`) | 156.7 | 5.4 | 10.3 |
| MacBook M1, local (`anjali_mac_local`) | 80.6 | 11.8 | 13.6 |
| Raspberry Pi 5, local (`pi5`) | 33.2 | 28.3 | 32.2 |
| Cloud CPU, landmarks (`anjali_to_gcp-cpu`) | 27.0 | 36.5 | 44.1 |
| Cloud GPU T4, frames (`anjali_to_gcp-gpu`) | 15.7 | 61.7 | 75.1 |
| Cloud CPU, frames (`anjali_to_gcp-cpu`) | 15.6 | 61.4 | 70.1 |

The T4 container was started without GPU access, so the GPU run says nothing about GPU speed.
Load-test results (`results/*_loadtest.csv`): one e2-standard-4 with one worker keeps up with 16 players in
landmarks mode and 1 player in frames mode.

### Studying how strokes come out

```
python -m client.live_demo --mode local --record my_drawing.jsonl     # draw some sigils, press q
python -m bench.stroke_report my_drawing.jsonl
```

The report lists every pinch with its duration, number of points and result, and flags pinches that look like
one drawing cut in two. It judges among all 26 sigils, so it is stricter than the demo, which only chooses
between the three cards on offer.

### What the numbers mean

* `latency_ms` is everything from "frame in hand" to "answer back": JPEG encoding, hand detection
  (wherever it runs), network, gestures and recognition. Camera capture and drawing are not included.
* For remote runs, `network_ms` is the round trip minus the time the server reports for itself.
* Runs replay the clip as fast as possible (one request at a time) unless you pass `--realtime`.
  The first 3 frames of every run, and the warm-up run, are left out of the summary.
* `accuracy` is the share of the `--expect` sigils found, in order, among the recognized strokes.
