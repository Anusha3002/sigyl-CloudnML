"""The spellbook of the live demo: scenes, timing and drawing (no camera, no window)."""
import numpy as np

from client.spellbook import (CAM_W, CARD_H, CARD_W, H, INTRO_S, SLOTS, SPELLS, W, SpellBook, make_card, sigil_points)
from client import look
from recognition.sigils import SIGILS


def resp(phase="waiting", events=(), pinching=False, point=(0.5, 0.5), stroke=None, hand_seen=True):
    return {"phase": phase, "events": list(events), "pinching": pinching, "point": list(point) if point else None,
            "stroke": stroke, "hand_seen": hand_seen, "session": "t", "t_ms": 0.0, "fist": False, "timings_ms": {}}


def stroke(label):
    return {"points": 30, "label": label, "score": 0.9, "best_label": label or "x", "top3": []}


def run(book, seconds, now, r, canvas=None, cam=None, dt=1 / 30):
    canvas = np.zeros((H, W, 3), np.uint8) if canvas is None else canvas
    cam = np.full((H, CAM_W, 3), 90, np.uint8) if cam is None else cam
    end = now + seconds
    while now < end:
        book.update(r, now)
        book.render(canvas, cam, r, now, dt, ["hud"])
        now += dt
    return now


def awake(seed=1):
    b = SpellBook(seed=seed)
    now = run(b, 0.2, 10.0, resp("waiting"))
    assert b.state == "asleep" and b.candidates() is None
    now = run(b, INTRO_S + 0.3, now, resp("ready"))
    assert b.state == "choosing" and len(set(b.offered)) == 3 and b.candidates() == b.offered
    return b, now


def test_every_sigil_has_a_spell_and_a_card():
    assert sorted(s.sigil for s in SPELLS) == sorted(SIGILS)
    ts = look.Typeset("no-such-folder")
    for s in SPELLS:
        assert make_card(s, ts).bgr.shape == (CARD_H, CARD_W, 3)
    assert len(sigil_points("Ring", 300, (100, 100))) == 160


def test_wake_intro_then_choosing_with_cards_docked_in_the_column():
    b, now = awake()
    pose = b._cards_pose(now)
    assert [(round(c["cx"]), round(c["cy"])) for c in pose] == SLOTS and all(c["alpha"] == 1.0 for c in pose)


def test_drawing_a_card_casts_and_deals_three_new_ones():
    b, now = awake()
    first = list(b.offered)
    now = run(b, 0.1, now, resp("drawing", ["pinch_begin"], True))
    pick = first[0]
    b.update(resp("ready", ["pinch_end"], stroke=stroke(pick)), now)
    assert b.state == "cast" and b.chosen == pick and b.cast_count == 1 and b.candidates() is None
    now = run(b, 4.0, now, resp("ready"))
    assert b.state == "choosing" and not set(b.offered) & set(first)


def test_unrecognized_stroke_fizzles_and_keeps_the_cards():
    b, now = awake(2)
    cards = list(b.offered)
    b.update(resp("ready", ["pinch_end"], stroke=stroke(None)), now)
    assert b.state == "fizzle" and b.candidates() is None
    run(b, 2.5, now, resp("ready"))
    assert b.state == "choosing" and b.offered == cards


def test_a_stroke_during_the_intro_does_not_cast():
    b = SpellBook(seed=3)
    now = run(b, 0.2, 5.0, resp("ready"))
    assert b.state == "intro"
    b.update(resp("ready", ["pinch_end"], stroke=stroke(b.offered[0])), now + 0.5)
    assert b.state == "intro" and b.cast_count == 0


def test_fist_closes_the_book_and_it_can_be_woken_again():
    b, now = awake(4)
    assert b.update(resp("locked", ["lock"]), now) == "reset" and b.state == "closing"
    now = run(b, 1.6, now, resp("waiting"))
    assert b.state == "asleep"
    now = run(b, 0.2, now, resp("ready"))
    assert b.state == "intro"


def test_every_scene_draws_something():
    b = SpellBook(seed=5)
    canvas = np.zeros((H, W, 3), np.uint8)
    now = run(b, 0.5, 1.0, resp("waiting"), canvas)
    assert canvas.any()
    now = run(b, INTRO_S + 0.3, now, resp("ready"), canvas)
    assert canvas[:, CAM_W:].any()
    now = run(b, 0.3, now, resp("drawing", ["pinch_begin"], True, (0.4, 0.4)), canvas)
    b.trail = [(0.3 + 0.01 * i, 0.4) for i in range(30)]
    b.update(resp("ready", ["pinch_end"], stroke=stroke(b.offered[1])), now)
    run(b, 1.5, now, resp("ready"), canvas)
    assert b.state == "cast"
