"""Record a short camera clip (MP4) to use as repeatable benchmark input.

  python -m bench.record_clip clips/draw_ring_slash.mp4 --seconds 25 --expect Ring,Slash

The frames are saved exactly as the pipeline sees them (cropped to the working size and
mirrored), so every configuration gets identical input. Press q or Esc to stop early.

--expect lists, in order, the sigils you plan to draw. It is saved next to the clip
(clip.expect.txt) and the benchmark uses it to report recognition accuracy.
The real capture time of every frame is saved too (clip.times.txt), because gesture timing
(holding a fist for half a second, for example) depends on true time, not on the video's frame rate.
Start the clip with the zoom gesture (pinch, then spread wide), then pinch to draw and
release between sigils.
"""
import argparse
import time

import cv2

from tracking.camera import Camera
from tracking.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output .mp4 path")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--expect", default="", help="comma-separated sigils you will draw, in order")
    args = ap.parse_args()

    cfg = load_config(args.config)
    size = cfg["resolution"]
    cam = Camera(args.camera if args.camera is not None else cfg["camera_index"], size, cfg["fps"], cfg["mirror"], cfg["fit"])
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), float(cfg["fps"]), size)
    if not writer.isOpened():
        print(f"Could not open {args.out} for writing.")
        return 1
    print(f"Recording {args.seconds:.0f} s to {args.out} ... (q or Esc to stop)")
    start, n, times = time.time(), 0, []
    try:
        while time.time() - start < args.seconds:
            frame = cam.read()
            if frame is None:
                break
            times.append(round((time.time() - start) * 1000.0, 1))
            writer.write(frame)
            n += 1
            shown = frame.copy()
            cv2.putText(shown, f"REC {time.time() - start:4.1f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("recording (q to stop)", shown)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        writer.release()
        cam.release()
        cv2.destroyAllWindows()
    elapsed = time.time() - start
    with open(args.out.rsplit(".", 1)[0] + ".times.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(str(t) for t in times) + "\n")   # real capture time of every frame, in ms
    print(f"{n} frames in {elapsed:.1f} s ({n / max(elapsed, 1e-6):.1f} fps).")
    if args.expect:
        with open(args.out.rsplit(".", 1)[0] + ".expect.txt", "w", encoding="utf-8") as f:
            f.write(args.expect.strip() + "\n")
        print("Saved the expected sigils next to the clip.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
