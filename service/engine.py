"""The recognition engine: hand landmarks in, gestures and recognized sigils out.

One Engine holds many independent sessions (one per player). Each session has its own
gesture detector, stroke capture and (when frames are sent) hand tracker, because all three
carry state from frame to frame.

The same Engine runs in two places, so numbers are comparable:
  * inside the cloud service (service/app.py)
  * inside the client, for the "local" configuration (laptop or Raspberry Pi)

Every result carries timings in milliseconds, measured with a monotonic clock:
  decode     JPEG bytes -> image          (frames only)
  detect     image -> hand landmarks      (frames only; the neural network)
  gesture    landmarks -> gesture state and stroke capture
  recognize  finished stroke -> sigil     (only on frames where a stroke ends)
  total      the whole call
"""
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional

from recognition.dollar1 import load_shapes
from recognition.sigils import SigilRecognizer
from tracking.gestures import GestureConfig, GestureDetector
from tracking.landmarks import Hand, hand_from_dict, hand_to_dict
from tracking.strokes import StrokeCapture


class EngineError(RuntimeError):
    """The request cannot be processed (bad image, missing model, too many sessions...)."""


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def build_recognizer(sigils_path: Optional[str]) -> SigilRecognizer:
    """The sigil recognizer, plus any recorded drawings found in `sigils_path`."""
    rec = SigilRecognizer()
    if sigils_path and os.path.exists(sigils_path):
        for label, pts in load_shapes(sigils_path):
            if label in rec.names():
                rec.add_template(label, pts)
    return rec


class _Session:
    def __init__(self, gesture_cfg: GestureConfig):
        self.detector = GestureDetector(gesture_cfg)
        self.capture = StrokeCapture()
        self.tracker = None
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self.frames = 0

    def close(self) -> None:
        if self.tracker is not None:
            try:
                self.tracker.close()
            except Exception:  # closing must never break the caller
                pass
            self.tracker = None


class Engine:
    def __init__(self, model_path: str = "models/hand_landmarker.task",
                 sigils_path: Optional[str] = "data/sigils.jsonl",
                 gesture_cfg: Optional[GestureConfig] = None, max_hands: int = 1,
                 max_sessions: int = 32, session_ttl_s: float = 600.0):
        self.model_path = model_path
        self.gesture_cfg = gesture_cfg or GestureConfig()
        self.max_hands = max_hands
        self.max_sessions = max_sessions
        self.session_ttl_s = session_ttl_s
        self.recognizer = build_recognizer(sigils_path)
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()
        self._lock = threading.Lock()

    # ---- sessions -----------------------------------------------------------
    @property
    def session_count(self) -> int:
        return len(self._sessions)

    def _session(self, sid: str) -> _Session:
        now = time.monotonic()
        with self._lock:
            for old_id in [k for k, s in self._sessions.items() if now - s.last_used > self.session_ttl_s]:
                self._sessions.pop(old_id).close()
            s = self._sessions.get(sid)
            if s is None:
                while len(self._sessions) >= self.max_sessions:   # drop the least recently used
                    self._sessions.popitem(last=False)[1].close()
                s = self._sessions[sid] = _Session(self.gesture_cfg)
            self._sessions.move_to_end(sid)
            s.last_used = now
            return s

    def prepare(self, sid: str, tracker: bool = False) -> None:
        """Create a session (and its hand tracker) ahead of time, so setup cost is not in the first frame."""
        s = self._session(sid)
        with s.lock:
            if tracker and s.tracker is None:
                s.tracker = self._make_tracker()

    def end_session(self, sid: str) -> bool:
        with self._lock:
            s = self._sessions.pop(sid, None)
        if s is None:
            return False
        s.close()
        return True

    def close(self) -> None:
        for sid in list(self._sessions):
            self.end_session(sid)

    # ---- processing ---------------------------------------------------------
    def process_landmarks(self, sid: str, t_ms: float, hand: Optional[Hand],
                          candidates: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """One frame's hand (or None when no hand was found) -> gesture state and stroke result."""
        t0 = time.perf_counter()
        s = self._session(sid)
        with s.lock:
            out = self._step(s, sid, t_ms, hand, candidates)
        out["timings_ms"] = {"decode": 0.0, "detect": 0.0, **out["timings_ms"], "total": _ms(t0)}
        return out

    def process_frame(self, sid: str, t_ms: float, jpeg: bytes, candidates=None,
                      return_hand: bool = True) -> Dict[str, Any]:
        """One camera frame as JPEG bytes (already cropped to the working size and mirrored)."""
        import cv2
        import numpy as np

        t0 = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise EngineError("could not decode the image (expected JPEG bytes)")
        decode_ms = _ms(t0)
        out = self.process_frame_array(sid, t_ms, image, candidates, return_hand)
        out["timings_ms"]["decode"] = decode_ms
        out["timings_ms"]["total"] = _ms(t0)
        return out

    def process_frame_array(self, sid: str, t_ms: float, image_bgr, candidates=None,
                            return_hand: bool = True) -> Dict[str, Any]:
        """Same as process_frame, for a frame that is already decoded (used by the local config)."""
        t0 = time.perf_counter()
        s = self._session(sid)
        with s.lock:
            if s.tracker is None:
                s.tracker = self._make_tracker()
            t1 = time.perf_counter()
            hands = s.tracker.detect(image_bgr, t_ms)
            detect_ms = _ms(t1)
            hand = hands[0] if hands else None
            out = self._step(s, sid, t_ms, hand, candidates)
        out["timings_ms"].update(decode=0.0, detect=detect_ms, total=_ms(t0))
        if return_hand:
            out["hand"] = hand_to_dict(hand) if hand else None
        return out

    def _make_tracker(self):
        if not os.path.exists(self.model_path):
            raise EngineError(f"hand model not found at {self.model_path} (run scripts/download_model.sh)")
        try:
            from tracking.hands import HandTracker
            return HandTracker(self.model_path, max_hands=self.max_hands)
        except ImportError as e:
            raise EngineError(f"mediapipe is not installed here: {e}")

    def _step(self, s: _Session, sid: str, t_ms: float, hand: Optional[Hand], candidates) -> Dict[str, Any]:
        t0 = time.perf_counter()
        state = s.detector.update(t_ms, hand)
        stroke = s.capture.update(t_ms, state)
        gesture_ms = _ms(t0)
        s.frames += 1
        stroke_out: Optional[Dict[str, Any]] = None
        recognize_ms = 0.0
        if stroke is not None:
            t1 = time.perf_counter()
            res = self.recognizer.classify(stroke.points, list(candidates) if candidates else None)
            recognize_ms = _ms(t1)
            stroke_out = {
                "points": len(stroke.points),
                "label": res.label,
                "score": round(res.score, 4),
                "best_label": res.best_label,
                "top3": [[n, round(v, 4)] for n, v in res.ranking[:3]],
            }
        f = state.features
        return {
            "session": sid,
            "t_ms": t_ms,
            "phase": state.phase,
            "events": list(state.events),
            "hand_seen": state.hand_seen,
            "pinching": state.pinching,
            "fist": state.fist,
            "point": [round(f.point[0], 5), round(f.point[1], 5)] if f is not None else None,
            "stroke": stroke_out,
            "timings_ms": {"gesture": gesture_ms, "recognize": recognize_ms},
        }
