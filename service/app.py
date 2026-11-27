"""HTTP API for the recognition pipeline.

  uvicorn service.app:app --host 0.0.0.0 --port 8080

Endpoints
  GET    /health               status, versions and machine details (used to check a deployment)
  POST   /recognize/frame      body = one JPEG frame (raw bytes); query: session, t_ms, optional candidates (comma-separated sigils)
  POST   /recognize/landmarks  JSON body: session, t_ms, hand (21 landmarks, or null for "no hand")
  DELETE /session/{id}         forget a player's state

Both recognize endpoints return the same JSON: gesture phase and events, the pinch point,
the finished stroke with its recognized sigil (when a stroke just ended) and server timings.

Settings come from environment variables:
  MODEL_PATH    hand model file               (default models/hand_landmarker.task)
  SIGILS_PATH   recorded sigil drawings       (default data/sigils.jsonl)
  CONFIG_PATH   gesture thresholds            (default config.yaml)
  API_KEY       if set, requests must send it in the X-API-Key header
  MAX_SESSIONS  players kept in memory        (default 32)

Run ONE worker process: sessions live in memory, so every frame of a player must reach the same process.
"""
import os
import platform
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from tracking.config import load_config
from tracking.gestures import GestureConfig
from tracking.landmarks import Hand, hand_from_dict

from .engine import Engine, EngineError

VERSION = "1.0"

_cfg = load_config(os.environ.get("CONFIG_PATH", "config.yaml"))
engine = Engine(
    model_path=os.environ.get("MODEL_PATH", _cfg["model_path"]),
    sigils_path=os.environ.get("SIGILS_PATH", "data/sigils.jsonl"),
    gesture_cfg=GestureConfig.from_dict(_cfg.get("gestures")),
    max_hands=int(_cfg["max_hands"]),
    max_sessions=int(os.environ.get("MAX_SESSIONS", "32")),
)

app = FastAPI(title="Gesture recognition service", version=VERSION)


def check_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    wanted = os.environ.get("API_KEY")
    if wanted and x_api_key != wanted:
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


class HandIn(BaseModel):
    label: str = "Unknown"
    score: float = 0.0
    points: List[List[float]] = Field(min_length=21, max_length=21)


class LandmarksIn(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    t_ms: float
    hand: Optional[HandIn] = None
    candidates: Optional[List[str]] = None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "cv2", "mediapipe"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = None
    return out


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service_version": VERSION,
        "sessions": engine.session_count,
        "model_present": os.path.exists(engine.model_path),
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_count": os.cpu_count(),
        "versions": _versions(),
    }


@app.post("/recognize/landmarks", dependencies=[Depends(check_key)])
def recognize_landmarks(body: LandmarksIn):
    hand: Optional[Hand] = hand_from_dict(body.hand.model_dump()) if body.hand else None
    return engine.process_landmarks(body.session, body.t_ms, hand, body.candidates)


@app.post("/recognize/frame", dependencies=[Depends(check_key)])
async def recognize_frame(request: Request, session: str, t_ms: float, hand: bool = True,
                          candidates: Optional[str] = None):
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="empty body: send one JPEG frame")
    cands = [c for c in candidates.split(",") if c] if candidates else None
    try:
        return await run_in_threadpool(engine.process_frame, session, t_ms, data, cands, hand)
    except EngineError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.delete("/session/{session_id}", dependencies=[Depends(check_key)])
def end_session(session_id: str):
    return {"ended": engine.end_session(session_id)}
