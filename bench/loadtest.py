"""Load test: several simulated players hit the cloud service at the same time.

  python -m bench.loadtest --url http://SERVER_IP:8080 --players 1,2,4,8 --seconds 30
  python -m bench.loadtest --url http://SERVER_IP:8080 --mode frames --video clips/draw.mp4 --players 1,2,4

Each player is a thread with its own session. A player sends one request every 1/fps seconds
(default 30 fps, a typical camera rate) and waits for the answer before sending the next, so a
slow server shows up as latency and as frames that could not be sent on time ("late").
The clip is replayed in a loop. `--mode landmarks` replays a landmark file (no hand network on
the server), `--mode frames` uploads video frames (the full pipeline).

For each player count it prints median and 95th percentile latency, throughput, late frames and
errors, and appends every request to results/loadtest.csv. A player count "keeps up" when the
95th percentile stays under --limit-ms (default 100) and fewer than 5% of frames are late.
"""
import argparse
import csv
import os
import threading
import time
from typing import Any, List, Optional

import cv2

from bench.summarize import pct
from client.backends import RemoteBackend
from tracking.landmarks import load_landmarks

COLUMNS = ["players", "player", "request", "sent_s", "latency_ms", "late_ms", "ok", "error"]


def load_payloads(args) -> List[Any]:
    if args.mode == "landmarks":
        _, frames = load_landmarks(args.clip)
        return [(hands[0] if hands else None) for _, hands in frames]
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video {args.video}")
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


def player(idx: int, players: int, args, payloads: List[Any], start_at: float, rows: List[list], lock: threading.Lock) -> None:
    backend = RemoteBackend(args.url, f"load-{players}-{idx}-{os.getpid()}", args.api_key, args.jpeg_quality)
    period = 1.0 / args.fps
    n = 0
    local: List[list] = []
    t_end = start_at + args.seconds
    next_t = start_at
    while next_t < t_end:
        wait = next_t - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        late_ms = max(0.0, (time.perf_counter() - next_t) * 1000.0)
        t_ms = n * period * 1000.0
        payload = payloads[n % len(payloads)]
        ok, err, lat = 1, "", 0.0
        try:
            if args.mode == "landmarks":
                _, meta = backend.landmarks(t_ms, payload)
            else:
                _, meta = backend.frame(t_ms, payload)
            lat = meta["latency_ms"]
        except Exception as e:
            ok, err = 0, type(e).__name__
        local.append([players, idx, n, round(time.perf_counter() - start_at, 3), round(lat, 2), round(late_ms, 1), ok, err])
        n += 1
        next_t += period
        if time.perf_counter() > next_t + period * 3:     # far behind: skip ahead instead of bursting
            next_t = time.perf_counter()
    backend.close()
    with lock:
        rows.extend(local)


def run_level(players: int, args, payloads) -> List[list]:
    rows: List[list] = []
    lock = threading.Lock()
    start_at = time.perf_counter() + 1.0
    threads = [threading.Thread(target=player, args=(i, players, args, payloads, start_at, rows, lock)) for i in range(players)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"))
    ap.add_argument("--mode", choices=("landmarks", "frames"), default="landmarks")
    ap.add_argument("--clip", default="clips/clip_zoom_draw.jsonl", help="landmark file for --mode landmarks")
    ap.add_argument("--video", help="video for --mode frames")
    ap.add_argument("--players", default="1,2,4,8", help="comma-separated player counts, tested one after another")
    ap.add_argument("--seconds", type=float, default=30.0, help="duration of each level")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--limit-ms", type=float, default=100.0)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--label", default="loadtest", help="name of the setup, stored with the results (e.g. gcp-cpu)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if args.mode == "frames" and not args.video:
        ap.error("--mode frames needs --video")

    probe = RemoteBackend(args.url, "probe", args.api_key)
    try:
        info = probe.health()
    except Exception as e:
        raise SystemExit(f"Cannot reach the service at {args.url}: {e}")
    finally:
        probe.http.close()
    print(f"Service ok: {info.get('system')} {info.get('machine')}, {info.get('cpu_count')} cpus")

    payloads = load_payloads(args)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.label}_loadtest.csv")
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        print(f"{'players':>8} {'req/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'late %':>7} {'errors':>7}  keeps up")
        for players in [int(p) for p in args.players.split(",")]:
            rows = run_level(players, args, payloads)
            w.writerows(rows)
            f.flush()
            lat = [r[4] for r in rows if r[6]]
            late = sum(1 for r in rows if r[5] > 1000.0 / args.fps)
            errors = sum(1 for r in rows if not r[6])
            late_pct = 100.0 * late / max(len(rows), 1)
            ok = pct(lat, 95) < args.limit_ms and late_pct < 5.0 and errors == 0
            print(f"{players:>8} {len(rows) / args.seconds:>8.1f} {pct(lat, 50):>8.1f} {pct(lat, 95):>8.1f} "
                  f"{late_pct:>7.1f} {errors:>7}  {'yes' if ok else 'NO'}")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
