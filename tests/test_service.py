"""The HTTP API. Skipped when fastapi / httpx are not installed (pip install -r requirements-dev.txt)."""
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from service.app import app
from tracking.landmarks import hand_to_dict, load_landmarks

DATA = os.path.join(os.path.dirname(__file__), "data")
client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "cpu_count" in body and "versions" in body


def test_landmarks_endpoint_replays_a_clip():
    _, frames = load_landmarks(os.path.join(DATA, "clip_zoom_fist.jsonl"))
    events, strokes = [], []
    for t, hands in frames:
        body = {"session": "api-test", "t_ms": t, "hand": hand_to_dict(hands[0]) if hands else None}
        r = client.post("/recognize/landmarks", json=body)
        assert r.status_code == 200
        out = r.json()
        events += out["events"]
        if out["stroke"]:
            strokes.append(out["stroke"])
    assert [e for e in events if e in ("start", "lock")] == ["start", "lock"]
    assert strokes
    assert client.delete("/session/api-test").json() == {"ended": True}


def test_rejects_a_hand_without_21_points():
    body = {"session": "bad", "t_ms": 0.0, "hand": {"label": "Right", "score": 1.0, "points": [[0, 0, 0]] * 3}}
    assert client.post("/recognize/landmarks", json=body).status_code == 422


def test_frame_endpoint_needs_a_body():
    r = client.post("/recognize/frame", params={"session": "x", "t_ms": 0.0}, content=b"")
    assert r.status_code == 400


def test_frame_endpoint_rejects_garbage_images():
    r = client.post("/recognize/frame", params={"session": "x", "t_ms": 0.0}, content=b"not a jpeg")
    assert r.status_code == 422


def test_api_key_is_enforced_when_set(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    body = {"session": "k", "t_ms": 0.0, "hand": None}
    assert client.post("/recognize/landmarks", json=body).status_code == 401
    assert client.post("/recognize/landmarks", json=body, headers={"X-API-Key": "secret"}).status_code == 200
