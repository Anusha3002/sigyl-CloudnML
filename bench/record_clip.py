"""Record a short camera clip (MP4) to use as repeatable benchmark input.

  python -m bench.record_clip clips/draw_ring_slash.mp4 --seconds 25 --expect Ring,Slash

The frames are saved exactly as the pipeline sees them (cropped to the working size and
mirrored), so every configuration gets identical input. Press q or Esc to stop early.

--expect lists, in order, the sigils you plan to draw. The preview window then shows them as a guide under
the picture (not recorded): press SPACE after the zoom and after each sigil to move to the next one. It is saved next to the clip
(clip.expect.txt) and the benchmark uses it to report recognition accuracy.
The real capture time of every frame is saved too (clip.times.txt), because gesture timing
(holding a fist for half a second, for example) depends on true time, not on the video's frame rate.
Start the clip with the zoom gesture (pinch, then spread wide), then pinch to draw and
release between sigils.
"""
import argparse
import time
from typing import List

import cv2
import numpy as np

from client.spellbook import BY_SIGIL, sigil_points
from recognition.sigils import SIGILS
from tracking.camera import Camera
from tracking.config import load_config

GOLD, DIM, WHITE = (70, 190, 240), (120, 120, 120), (245, 245, 245)


def guide_strip(width: int, names: List[str], step: int) -> np.ndarray:
    """A strip under the picture showing the sigils to draw, in order. step = index of the one to draw now
    (-1 = still waking the book, len(names) = all done). Only the preview window shows it, not the recording."""
    h = 150
    strip = np.full((h, width, 3), (34, 28, 40), np.uint8)
    n = len(names)
    cell = width // max(n, 1)
    for i, name in enumerate(names):
        x0 = i * cell
        cur, done = i == step, i < step
        color = GOLD if cur else (DIM if done else WHITE)
        pts = sigil_points(name, 78, (x0 + cell / 2, 62), 60)
        cv2.polylines(strip, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, color, 3 if cur else 2, cv2.LINE_AA)
        cv2.circle(strip, (int(pts[0][0]), int(pts[0][1])), 4, (60, 60, 220), -1, cv2.LINE_AA)    # where to start
        label = f"{i + 1}. {BY_SIGIL[name].name}  [{name}]" if name in BY_SIGIL else f"{i + 1}. {name}"
        cv2.putText(strip, label, (x0 + 8, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        if cur:
            cv2.rectangle(strip, (x0 + 3, 4), (x0 + cell - 4, h - 6), GOLD, 2, cv2.LINE_AA)
    return strip


def guide_text(names: List[str], step: int) -> str:
    if step < 0:
        return "1) Wake the book: pinch, then spread thumb and finger wide.  Then press SPACE"
    if step >= len(names):
        return "All drawn. Press q to finish the recording"
    return f"Draw {step + 1} of {len(names)}: {names[step]}, slowly.  Let go, then press SPACE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output .mp4 path")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--expect", default="", help="comma-separated sigils you will draw, in order")
    args = ap.parse_args()
    names = [n.strip() for n in args.expect.split(",") if n.strip()]
    unknown = [n for n in names if n not in SIGILS]
    if unknown:
        print(f"Unknown sigil name(s): {unknown}. Choose from: {', '.join(sorted(SIGILS))}")
        return 1

    cfg = load_config(args.config)
    size = cfg["resolution"]
    cam = Camera(args.camera if args.camera is not None else cfg["camera_index"], size, cfg["fps"], cfg["mirror"], cfg["fit"])
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), float(cfg["fps"]), size)
    if not writer.isOpened():
        print(f"Could not open {args.out} for writing.")
        return 1
    print(f"Recording {args.seconds:.0f} s to {args.out} ... (q or Esc to stop)")
    step = -1                                       # -1: waking the book, then 0..n-1: the sigils, then done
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
            if names:
                cv2.rectangle(shown, (0, 440), (shown.shape[1], 480), (0, 0, 0), -1)
                cv2.putText(shown, guide_text(names, step), (8, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GOLD, 1, cv2.LINE_AA)
                shown = np.vstack([shown, guide_strip(shown.shape[1], names, step)])
            cv2.imshow("recording (q to stop, SPACE for next step)", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and names and step < len(names):
                step += 1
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
