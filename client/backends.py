"""The three places the recognition can run, behind one interface.

  local             everything on this machine (the Engine runs in-process)
  remote_frames     send each camera frame (JPEG) to the cloud service
  remote_landmarks  find the hand here, send only the 21 landmarks to the cloud service

Every call returns (response_dict, meta) where meta holds what only the client can measure:
  encode_ms   time spent making the JPEG                      (remote_frames)
  detect_ms   time spent finding the hand on this machine     (remote_landmarks)
  rtt_ms      request sent until answer received              (remote_*)
  bytes_up / bytes_down   request and response body sizes
  latency_ms  everything that happens between "frame in hand" and "answer back"
              (camera capture and drawing on screen are not included)
"""
import itertools
import json
import time
from typing import Any, Dict, Optional, Tuple

import cv2

from service.engine import Engine
from tracking.landmarks import Hand, hand_to_dict

MODES = ("local", "local_landmarks", "remote_frames", "remote_landmarks")
Meta = Dict[str, float]
_counter = itertools.count(1)


def _new_session_id(base: str) -> str:
    return f"{base.rsplit('~', 1)[0]}~{next(_counter)}"


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class LocalBackend:
    """Runs the Engine in this process. `local` takes frames; `local_landmarks` takes recorded landmarks."""

    def __init__(self, engine: Engine, session: str):
        self.engine, self.session = engine, session

    def frame(self, t_ms: float, image_bgr, candidates=None) -> Tuple[Dict[str, Any], Meta]:
        t0 = time.perf_counter()
        resp = self.engine.process_frame_array(self.session, t_ms, image_bgr, candidates)
        total = _ms(t0)
        return resp, {"encode_ms": 0.0, "detect_ms": 0.0, "rtt_ms": 0.0, "bytes_up": 0, "bytes_down": 0, "latency_ms": total}

    def landmarks(self, t_ms: float, hand: Optional[Hand], candidates=None) -> Tuple[Dict[str, Any], Meta]:
        t0 = time.perf_counter()
        resp = self.engine.process_landmarks(self.session, t_ms, hand, candidates)
        total = _ms(t0)
        return resp, {"encode_ms": 0.0, "detect_ms": 0.0, "rtt_ms": 0.0, "bytes_up": 0, "bytes_down": 0, "latency_ms": total}

    def reset(self) -> None:
        """Start a new session (back to "waiting for the zoom gesture")."""
        self.engine.end_session(self.session)
        self.session = _new_session_id(self.session)
        self.engine.prepare(self.session, tracker=True)

    def close(self) -> None:
        self.engine.end_session(self.session)


class RemoteBackend:
    """Talks to the cloud service over HTTP, with one persistent connection (keep-alive)."""

    def __init__(self, base_url: str, session: str, api_key: Optional[str] = None,
                 jpeg_quality: int = 80, timeout: float = 5.0, tracker=None):
        import requests

        self.base = base_url.rstrip("/")
        self.session_id = session
        self.jpeg_quality = int(jpeg_quality)
        self.timeout = timeout
        self.tracker = tracker                 # a HandTracker, only needed for remote_landmarks from frames
        self.http = requests.Session()
        if api_key:
            self.http.headers["X-API-Key"] = api_key

    def health(self) -> Dict[str, Any]:
        r = self.http.get(f"{self.base}/health", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def frame(self, t_ms: float, image_bgr, candidates=None) -> Tuple[Dict[str, Any], Meta]:
        """remote_frames: encode to JPEG and upload the whole frame."""
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        body = buf.tobytes()
        encode_ms = _ms(t0)
        t1 = time.perf_counter()
        params = {"session": self.session_id, "t_ms": t_ms}
        if candidates:
            params["candidates"] = ",".join(candidates)
        r = self.http.post(f"{self.base}/recognize/frame", params=params,
                           data=body, headers={"Content-Type": "image/jpeg"}, timeout=self.timeout)
        rtt = _ms(t1)
        r.raise_for_status()
        meta = {"encode_ms": encode_ms, "detect_ms": 0.0, "rtt_ms": rtt, "bytes_up": len(body),
                "bytes_down": len(r.content), "latency_ms": encode_ms + rtt}
        return r.json(), meta

    def frame_landmarks(self, t_ms: float, image_bgr, candidates=None) -> Tuple[Dict[str, Any], Meta]:
        """remote_landmarks from a camera frame: find the hand here, upload only the landmarks."""
        if self.tracker is None:
            raise RuntimeError("remote_landmarks from frames needs a HandTracker on this machine")
        t0 = time.perf_counter()
        hands = self.tracker.detect(image_bgr, t_ms)
        detect_ms = _ms(t0)
        resp, meta = self.landmarks(t_ms, hands[0] if hands else None, candidates)
        meta["detect_ms"] = detect_ms
        meta["latency_ms"] += detect_ms
        resp["hand"] = hand_to_dict(hands[0]) if hands else None   # found here, so the client can draw it
        return resp, meta

    def landmarks(self, t_ms: float, hand: Optional[Hand], candidates=None) -> Tuple[Dict[str, Any], Meta]:
        """remote_landmarks: upload only the hand landmarks as JSON."""
        t0 = time.perf_counter()
        payload = {"session": self.session_id, "t_ms": t_ms, "hand": hand_to_dict(hand) if hand else None}
        if candidates:
            payload["candidates"] = list(candidates)
        body = json.dumps(payload).encode()
        encode_ms = _ms(t0)
        t1 = time.perf_counter()
        r = self.http.post(f"{self.base}/recognize/landmarks", data=body,
                           headers={"Content-Type": "application/json"}, timeout=self.timeout)
        rtt = _ms(t1)
        r.raise_for_status()
        meta = {"encode_ms": encode_ms, "detect_ms": 0.0, "rtt_ms": rtt, "bytes_up": len(body),
                "bytes_down": len(r.content), "latency_ms": encode_ms + rtt}
        return r.json(), meta

    def reset(self) -> None:
        """Start a new session (back to "waiting for the zoom gesture")."""
        try:
            self.http.delete(f"{self.base}/session/{self.session_id}", timeout=self.timeout)
        except Exception:
            pass
        self.session_id = _new_session_id(self.session_id)

    def close(self) -> None:
        try:
            self.http.delete(f"{self.base}/session/{self.session_id}", timeout=self.timeout)
        except Exception:
            pass
        self.http.close()
