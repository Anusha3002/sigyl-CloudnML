"""Replay one clip through one configuration and log per-frame timings to a CSV.

Configurations (--mode):
  local             this machine does everything (hand detection, gestures, recognition)
  local_landmarks   this machine, from a recorded landmark file (no hand-detection network)
  remote_frames     send every frame (JPEG) to the cloud service
  remote_landmarks  find the hand here, send only the landmarks to the cloud service

Examples
  # laptop, everything local, on a recorded video
  python -m bench.run_bench --label mac --mode local --video clips/draw.mp4

  # same video, cloud does everything (frames uploaded)
  python -m bench.run_bench --label mac_to_gcp-cpu --mode remote_frames --video clips/draw.mp4 \\
      --url http://SERVER_IP:8080 --note "e2-standard-4, us-east4"

  # same video, hand found here, landmarks uploaded
  python -m bench.run_bench --label mac_to_gcp-cpu --mode remote_landmarks --video clips/draw.mp4 --url http://SERVER_IP:8080

Use a different --label for every machine/instance you test; keep the same clip for all of them.
Run 1 is a warm-up and is marked as such. Results go to results/<label>.csv (rows),
results/<label>_runs.jsonl (one line per run) and results/<label>_meta.json (machine details).

latency_ms is everything between "frame in hand" and "answer back". Camera capture and
drawing on screen are not included. The first 3 frames of every run are skipped by bench.summarize.
"""
import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2

from client.backends import MODES, LocalBackend, RemoteBackend
from service.engine import Engine
from tracking.camera import fit_frame
from tracking.config import load_config
from tracking.gestures import GestureConfig
from tracking.landmarks import load_landmarks

COLUMNS = ["label", "mode", "clip", "run", "warmup", "frame", "t_ms", "latency_ms", "encode_ms", "client_detect_ms",
           "rtt_ms", "network_ms", "server_total_ms", "server_decode_ms", "server_detect_ms", "server_gesture_ms",
           "server_recognize_ms", "bytes_up", "bytes_down", "phase", "events", "stroke_label", "stroke_score"]


def video_frames(path: str, size, prepare: bool, mirror: bool, fit: str) -> Iterator[Tuple[int, float, Any]]:
    """(index, t_ms, image). Uses <clip>.times.txt (real capture times) when it exists."""
    times: Optional[List[float]] = None
    tpath = path.rsplit(".", 1)[0] + ".times.txt"
    if os.path.exists(tpath):
        with open(tpath, encoding="utf-8") as f:
            times = [float(x) for x in f.read().split()]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if prepare:
                frame = fit_frame(frame, size, fit)
                frame = cv2.flip(frame, 1) if mirror else frame
            t = times[i] if times and i < len(times) else i / fps * 1000.0
            yield i, t, frame
            i += 1
    finally:
        cap.release()


def landmark_frames(path: str) -> Iterator[Tuple[int, float, Any]]:
    _, frames = load_landmarks(path)
    for i, (t, hands) in enumerate(frames):
        yield i, t, (hands[0] if hands else None)


def read_expect(clip_path: str, given: str) -> List[str]:
    if given:
        return [s.strip() for s in given.split(",") if s.strip()]
    p = clip_path.rsplit(".", 1)[0] + ".expect.txt"
    if os.path.exists(p):
        return [s.strip() for s in open(p, encoding="utf-8").read().replace("\n", "").split(",") if s.strip()]
    return []


def ordered_matches(expect: List[str], got: List[Optional[str]]) -> int:
    """How many expected sigils show up, in order, among the recognized strokes (stray or rejected strokes are skipped)."""
    j = hits = 0
    for e in expect:
        k = j
        while k < len(got) and got[k] != e:
            k += 1
        if k < len(got):        # found: continue after it; not found: this one is missed, keep the position
            hits += 1
            j = k + 1
    return hits


def make_row(args, run: int, warm: bool, idx: int, t_ms: float, resp: Dict[str, Any], meta: Dict[str, float]) -> Dict[str, Any]:
    tm = resp.get("timings_ms", {})
    remote = args.mode.startswith("remote")
    stroke = resp.get("stroke")
    return {
        "label": args.label, "mode": args.mode, "clip": os.path.basename(args.video or args.clip), "run": run,
        "warmup": int(warm), "frame": idx, "t_ms": round(t_ms, 1),
        "latency_ms": round(meta["latency_ms"], 3), "encode_ms": round(meta["encode_ms"], 3),
        "client_detect_ms": round(meta["detect_ms"], 3), "rtt_ms": round(meta["rtt_ms"], 3),
        "network_ms": round(meta["rtt_ms"] - tm.get("total", 0.0), 3) if remote else 0.0,
        "server_total_ms": round(tm.get("total", 0.0), 3), "server_decode_ms": round(tm.get("decode", 0.0), 3),
        "server_detect_ms": round(tm.get("detect", 0.0), 3), "server_gesture_ms": round(tm.get("gesture", 0.0), 3),
        "server_recognize_ms": round(tm.get("recognize", 0.0), 3),
        "bytes_up": int(meta["bytes_up"]), "bytes_down": int(meta["bytes_down"]),
        "phase": resp.get("phase", ""), "events": " ".join(resp.get("events", [])),
        "stroke_label": (stroke or {}).get("label") or ("" if stroke is None else "(rejected)"),
        "stroke_score": (stroke or {}).get("score", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="name of this setup, e.g. mac, pi5, mac_to_gcp-cpu")
    ap.add_argument("--mode", required=True, choices=MODES)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="recorded video (from bench.record_clip)")
    src.add_argument("--clip", help="recorded landmark file (.jsonl); only for *_landmarks modes")
    ap.add_argument("--url", help="cloud service address, e.g. http://1.2.3.4:8080 (remote modes)")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"))
    ap.add_argument("--runs", type=int, default=3, help="measured runs (one extra warm-up run is added)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--jpeg-quality", type=int)
    ap.add_argument("--expect", default="", help="comma-separated sigils drawn in the clip, in order")
    ap.add_argument("--realtime", action="store_true", help="send frames at the clip's own pace instead of as fast as possible")
    ap.add_argument("--prepare", action="store_true", help="crop to the working size and mirror (only for videos not made by record_clip)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--note", default="", help="free text for the results, e.g. instance type and region")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    needs_video = args.mode in ("local", "remote_frames")
    if needs_video and not args.video:
        ap.error(f"--mode {args.mode} needs --video")
    if args.clip and args.mode not in ("local_landmarks", "remote_landmarks"):
        ap.error("--clip (landmark file) only works with local_landmarks or remote_landmarks")
    if args.mode.startswith("remote") and not args.url:
        ap.error("remote modes need --url")

    cfg = load_config(args.config)
    quality = args.jpeg_quality or int(cfg.get("jpeg_quality", 80))
    gcfg = GestureConfig.from_dict(cfg.get("gestures"))
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"{args.label}.csv")
    new_file = not os.path.exists(csv_path)
    expect = read_expect(args.video or args.clip, args.expect)

    tracker = None
    if args.mode == "remote_landmarks" and args.video:
        from tracking.hands import HandTracker      # the hand network runs on this machine
        tracker = HandTracker(cfg["model_path"], max_hands=cfg["max_hands"])

    meta: Dict[str, Any] = {
        "label": args.label, "mode": args.mode, "clip": args.video or args.clip, "note": args.note,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "client": {
            "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}, "jpeg_quality": quality, "realtime": args.realtime}
    if args.mode.startswith("remote"):
        probe = RemoteBackend(args.url, "probe", args.api_key)
        try:
            meta["server"] = probe.health()
        except Exception as e:
            raise SystemExit(f"Cannot reach the service at {args.url}: {e}")
        finally:
            probe.http.close()
    with open(os.path.join(args.out_dir, f"{args.label}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    total_runs = args.warmup + args.runs
    with open(csv_path, "a", newline="", encoding="utf-8") as fcsv, \
            open(os.path.join(args.out_dir, f"{args.label}_runs.jsonl"), "a", encoding="utf-8") as fruns:
        writer = csv.DictWriter(fcsv, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for run in range(total_runs):
            warm = run < args.warmup
            sid = f"bench-{args.label}-{run}-{random.randrange(10**6)}"
            engine = None
            if args.mode.startswith("local"):
                engine = Engine(cfg["model_path"], "data/sigils.jsonl", gcfg, cfg["max_hands"])
                engine.prepare(sid, tracker=(args.mode == "local"))
                backend = LocalBackend(engine, sid)
            else:
                backend = RemoteBackend(args.url, sid, args.api_key, quality, tracker=tracker)
            source = (video_frames(args.video, cfg["resolution"], args.prepare, cfg["mirror"], cfg["fit"])
                      if args.video else landmark_frames(args.clip))
            strokes: List[Dict[str, Any]] = []
            n, t_wall0, t_first = 0, time.perf_counter(), None
            for idx, t_ms, payload in source:
                if args.realtime:
                    t_first = t_ms if t_first is None else t_first
                    wait = (t_ms - t_first) / 1000.0 - (time.perf_counter() - t_wall0)
                    if wait > 0:
                        time.sleep(wait)
                if args.mode == "local":
                    resp, m = backend.frame(t_ms, payload)
                elif args.mode == "remote_frames":
                    resp, m = backend.frame(t_ms, payload)
                elif args.mode == "remote_landmarks" and args.video:
                    resp, m = backend.frame_landmarks(t_ms, payload)
                else:
                    resp, m = backend.landmarks(t_ms, payload)
                writer.writerow(make_row(args, run, warm, idx, t_ms, resp, m))
                if resp.get("stroke") is not None:
                    strokes.append({"t_ms": round(t_ms, 1), "label": resp["stroke"]["label"], "score": resp["stroke"]["score"]})
                n += 1
            wall = time.perf_counter() - t_wall0
            backend.close()
            labels = [s["label"] for s in strokes]
            acc = ordered_matches(expect, labels) / len(expect) if expect else None
            fruns.write(json.dumps({"label": args.label, "mode": args.mode, "run": run, "warmup": warm, "frames": n,
                                    "wall_s": round(wall, 3), "fps": round(n / max(wall, 1e-9), 2), "strokes": strokes,
                                    "expected": expect, "accuracy": acc}) + "\n")
            fcsv.flush(); fruns.flush()
            tag = "warm-up" if warm else f"run {run - args.warmup + 1}/{args.runs}"
            print(f"{args.label} {args.mode} {tag}: {n} frames in {wall:.1f}s ({n / max(wall, 1e-9):.1f} fps), "
                  f"strokes {labels}" + (f", accuracy {acc:.0%}" if acc is not None else ""))
    if tracker:
        tracker.close()
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
