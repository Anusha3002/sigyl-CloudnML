"""Live demo: draw spell sigils in the air, with the recognition running here or in the cloud.

  python -m client.live_demo --mode local
  python -m client.live_demo --mode remote_frames    --url http://SERVER_IP:8080
  python -m client.live_demo --mode remote_landmarks --url http://SERVER_IP:8080

How it works: the grimoire starts asleep. Pinch thumb and index finger together, then spread them wide
quickly to wake it: the book opens and three spell cards rise out of it, each showing the shape to draw
(the dot is where to start). Pinch and draw one of those shapes in the air; when you let go, it is cast.
If it is not recognized the ink fades and you can try again. Hold a fist for half a second to close the book.

Keys:  q or Esc quit   r start over   n three new cards   h show or hide the speed readout
       m switch between the modes you started with (local, remote_frames, remote_landmarks)
The speed readout (bottom left, small olive text) shows the frame rate, the latency of the last answer and,
for the cloud modes, how long the server and the network took.
Use --quality low on a Raspberry Pi if the picture is slow.
"""
import argparse
import os
import time

import cv2
import numpy as np

from client.backends import LocalBackend, RemoteBackend
from client.spellbook import CAM_W, H, W, SpellBook
from service.engine import Engine
from tracking.camera import Camera
from tracking.config import load_config
from tracking.gestures import GestureConfig
from tracking.hands import HandTracker
from tracking.landmarks import LandmarkWriter, hand_from_dict

WINDOW = "sigil grimoire (q quit, r restart, n new cards, m mode, h readout)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("local", "remote_frames", "remote_landmarks"), default="local")
    ap.add_argument("--url", help="cloud service address (remote modes)")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"))
    ap.add_argument("--camera", type=int)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--record", metavar="FILE", help="save every frame's hand landmarks (JSON lines) to study how strokes come out; "
                    "then run: python -m bench.stroke_report FILE")
    ap.add_argument("--quality", choices=("high", "low"), default="high", help="low = cheaper glow, for a Raspberry Pi")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds")
    args = ap.parse_args()
    if args.mode.startswith("remote") and not args.url:
        ap.error("remote modes need --url")

    cfg = load_config(args.config)
    cam = Camera(args.camera if args.camera is not None else cfg["camera_index"], cfg["resolution"], cfg["fps"], cfg["mirror"], cfg["fit"])
    gcfg = GestureConfig.from_dict(cfg.get("gestures"))
    quality = int(cfg.get("jpeg_quality", 80))
    modes = [args.mode] + [m for m in ("local", "remote_frames", "remote_landmarks")
                           if m != args.mode and (not m.startswith("remote") or args.url)]
    tracker = HandTracker(cfg["model_path"], max_hands=cfg["max_hands"]) if "remote_landmarks" in modes else None

    def make_backend(mode: str):
        sid = f"live-{os.getpid()}-{int(time.time())}"
        if mode == "local":
            engine = Engine(cfg["model_path"], "data/sigils.jsonl", gcfg, cfg["max_hands"])
            engine.prepare(sid, tracker=True)
            return LocalBackend(engine, sid)
        return RemoteBackend(args.url, sid, args.api_key, quality, tracker=tracker)

    book = SpellBook(quality=args.quality)
    if not book.ts.using_fonts:
        print("Note: fonts/ has no Cinzel or IM Fell font, so plain built-in fonts are used. "
              "Run scripts/download_fonts.sh for the calligraphic look.")
    mode_i = 0
    backend = make_backend(modes[mode_i])
    writer = LandmarkWriter(args.record, {"size": list(cfg["resolution"]), "source": "live demo", "mirror": cfg["mirror"]}) if args.record else None
    canvas = np.zeros((H, W, 3), np.uint8)
    fps = lat = 0.0
    first, show_hud = True, True
    start = last = time.perf_counter()
    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("Camera returned no frame.")
                break
            now = time.perf_counter()
            t_ms = (now - start) * 1000.0
            mode = modes[mode_i]
            cands = book.candidates()
            try:
                if mode == "remote_landmarks":
                    resp, meta = backend.frame_landmarks(t_ms, frame, cands)
                else:
                    resp, meta = backend.frame(t_ms, frame, cands)
            except Exception as e:
                msg = np.zeros((H, W, 3), np.uint8)
                cv2.putText(msg, f"{mode}: request failed ({type(e).__name__}). Is the service running?", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, msg)
                if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
                    break
                continue

            dt = max(now - last, 1e-6)
            last = now
            fps = 1.0 / dt if first else 0.9 * fps + 0.1 / dt
            lat = meta["latency_ms"] if first else 0.9 * lat + 0.1 * meta["latency_ms"]
            first = False

            if writer:
                writer.write(t_ms, [hand_from_dict(resp["hand"])] if resp.get("hand") else [])
                if resp["stroke"]:
                    writer.mark(t_ms, f"stroke {resp['stroke']['label']} {resp['stroke']['score']}")
            if book.update(resp, now) == "reset":
                backend.reset()

            tm = resp["timings_ms"]
            hud = []
            if show_hud:
                hud = [f"{mode}   {fps:4.1f} fps   latency {lat:5.1f} ms"]
                if mode.startswith("remote"):
                    hud.append(f"server {tm['total']:5.1f} ms   network and other {max(meta['rtt_ms'] - tm['total'], 0.0):5.1f} ms")
                else:
                    hud.append(f"hand network {tm['detect']:5.1f} ms   gestures {tm['gesture']:4.2f} ms")
            big = cv2.resize(frame, (CAM_W, H), interpolation=cv2.INTER_LINEAR)
            book.render(canvas, big, resp, now, dt, hud)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                backend.reset()
                book.reset()
            elif key == ord("n"):
                book.new_cards(now)
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("m") and len(modes) > 1:
                backend.close()
                mode_i = (mode_i + 1) % len(modes)
                backend = make_backend(modes[mode_i])
                book.reset()
                first = True
            if args.seconds and now - start >= args.seconds:
                break
    finally:
        if writer:
            writer.close()
            print(f"Landmarks saved to {args.record}. Next: python -m bench.stroke_report {args.record}")
        backend.close()
        cam.release()
        if tracker:
            tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
