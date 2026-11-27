"""The engine, from recorded landmark clips (no camera, no network, no hand model needed)."""
import os

from service.engine import Engine
from tracking.landmarks import load_landmarks

DATA = os.path.join(os.path.dirname(__file__), "data")


def run_clip(name, engine=None, sid="t"):
    engine = engine or Engine(sigils_path=os.path.join(os.path.dirname(__file__), "..", "data", "sigils.jsonl"))
    _, frames = load_landmarks(os.path.join(DATA, name))
    results = [engine.process_landmarks(sid, t, hands[0] if hands else None) for t, hands in frames]
    return engine, results


def test_zoom_and_drawing_clip_gives_one_start_and_recognized_strokes():
    _, results = run_clip("clip_zoom_draw.jsonl")
    events = [e for r in results for e in r["events"]]
    assert events.count("start") == 1 and "lock" not in events
    strokes = [r["stroke"] for r in results if r["stroke"]]
    assert len(strokes) >= 2
    assert all(0.0 <= s["score"] <= 1.0 and s["best_label"] for s in strokes)
    assert any(s["label"] for s in strokes)          # at least one drawing was recognized


def test_fist_clip_locks():
    _, results = run_clip("clip_zoom_fist.jsonl")
    events = [e for r in results for e in r["events"] if e in ("start", "lock")]
    assert events == ["start", "lock"]


def test_every_result_has_timings_and_fields():
    _, results = run_clip("clip_fade.jsonl")
    r = results[100]
    assert set(r["timings_ms"]) >= {"decode", "detect", "gesture", "recognize", "total"}
    assert all(v >= 0 for v in r["timings_ms"].values())
    assert {"session", "phase", "events", "hand_seen", "pinching", "point", "stroke"} <= set(r)


def test_sessions_are_independent():
    engine, a = run_clip("clip_zoom_fist.jsonl", sid="a")
    _, b = run_clip("clip_zoom_fist.jsonl", engine=engine, sid="b")
    assert [r["events"] for r in a] == [r["events"] for r in b]
    assert engine.session_count == 2
    assert engine.end_session("a") and not engine.end_session("a")
    assert engine.session_count == 1


def test_old_sessions_are_dropped_when_there_are_too_many():
    engine = Engine(sigils_path=None, max_sessions=3)
    for i in range(5):
        engine.process_landmarks(f"s{i}", 0.0, None)
    assert engine.session_count == 3


def test_candidates_restrict_the_answer():
    engine, results = run_clip("clip_zoom_draw.jsonl")
    # a stroke recognized as Shield among all 26 must still be answerable among 3 candidates
    _, frames = load_landmarks(os.path.join(DATA, "clip_zoom_draw.jsonl"))
    e2 = Engine(sigils_path=None)
    outs = [e2.process_landmarks("c", t, hands[0] if hands else None, ["Shield", "Rise", "Wall"]) for t, hands in frames]
    names = {s["best_label"] for s in (o["stroke"] for o in outs) if s}
    assert names and names <= {"Shield", "Rise", "Wall"}
