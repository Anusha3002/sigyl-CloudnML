"""Study how strokes come out: replay a recorded landmark file and list every pinch.

  python -m client.live_demo --mode local --record my_drawing.jsonl      # draw some sigils, then press q
  python -m bench.stroke_report my_drawing.jsonl

For every pinch (from the moment your fingers touch to the moment they open) it shows how long it lasted,
how many points the stroke has, what the recognizer made of it, and warning signs:
  loose %     share of frames where the tracker read the pinch as slightly open (the usual cause of a stroke
              being cut in two)
  no hand     frames in which the tracker lost the hand during the pinch
  gap before  time since the previous pinch ended; a short gap right after a dropped or rejected stroke
              usually means ONE drawing was cut into two
"""
import argparse

from recognition.sigils import SigilRecognizer
from tracking.config import load_config
from tracking.gestures import GestureConfig, GestureDetector
from tracking.landmarks import load_landmarks
from tracking.strokes import StrokeCapture


def analyze(frames, gcfg: GestureConfig):
    det, cap, segs, cur = GestureDetector(gcfg), StrokeCapture(), [], None
    for t, hands in frames:
        hand = hands[0] if hands else None
        state = det.update(t, hand)
        stroke = cap.update(t, state)
        if "pinch_begin" in state.events:
            cur = {"start": t, "frames": 0, "loose": 0, "nohand": 0, "stroke": None}
        if cur is not None:
            cur["frames"] += 1
            if hand is None:
                cur["nohand"] += 1
            elif state.features is not None and state.features.pinch > gcfg.pinch_off:
                cur["loose"] += 1
        if "pinch_end" in state.events and cur is not None:
            cur["end"], cur["stroke"] = t, stroke
            segs.append(cur)
            cur = None
    return segs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gcfg = GestureConfig.from_dict(cfg.get("gestures"))
    _, frames = load_landmarks(args.file)
    segs = analyze(frames, gcfg)
    rec = SigilRecognizer()
    print(f"{len(frames)} frames, {len(segs)} pinches\n")
    print(f"{'#':>2} {'start s':>8} {'dur ms':>7} {'points':>6} {'loose %':>8} {'no hand':>8} {'gap before':>11}  result")
    kept = dropped = suspicious = 0
    prev_end, prev_ok = None, True
    for i, s in enumerate(segs, 1):
        dur = s["end"] - s["start"]
        gap = None if prev_end is None else s["start"] - prev_end
        if s["stroke"] is not None:
            kept += 1
            r = rec.classify(s["stroke"].points)
            result = f"stroke: best {r.best_label} {r.score:.2f}" + ("" if r.label else " (below the acceptance bar)")
            ok = r.label is not None
            pts = len(s["stroke"].points)
        else:
            dropped += 1
            result, ok, pts = "dropped: too short to count as a drawing", False, 0
        warn = ""
        if gap is not None and gap < 700 and (not prev_ok or not ok):
            warn = "  <-- may be one drawing cut in two"
            suspicious += 1
        loose = 100.0 * s["loose"] / max(s["frames"], 1)
        print(f"{i:>2} {s['start'] / 1000:>8.2f} {dur:>7.0f} {pts:>6} {loose:>8.0f} {s['nohand']:>8} "
              f"{'' if gap is None else format(gap, '.0f'):>11}  {result}{warn}")
        prev_end, prev_ok = s["end"], ok
    print(f"\nkept {kept}, dropped {dropped}, possible splits {suspicious}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
