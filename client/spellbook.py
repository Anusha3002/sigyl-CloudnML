"""The spellbook of the live demo: what to draw, and what was cast.

Not a game: no scores, no opponent. A grimoire offers three spell cards; each shows the shape it needs.
Draw one in the air and, when you let go, it is cast. The recognizer is told which three cards are on
offer, so it only has to tell those three apart.

Scenes
  asleep    a closed grimoire in the middle of a dimmed camera view
  intro     (after the zoom gesture) the book opens, three cards rise out of it, then everything glides
            into the right-hand column and the camera brightens
  choosing  you draw; an ember follows your fingertip and your line is glowing ink
  cast      your line fades while the card's sigil ignites in the middle of the view, its name appears,
            smoke rises, the other cards crumble to ash; then three new cards rise from the book
  fizzle    the ink turns to ash and the same cards stay
  closing   (fist held) the book glides back to the middle and closes
"""
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from client import look
from client.look import (AMBER, AMBER_DEEP, AMBER_LIGHT, ASH, GLOW_WHITE, INK, INK_SOFT, OLIVE_LIGHT, PARCH,
                         Sprite, clamp01, ease_out, lerp, mix, scale_color, smooth)
from recognition.dollar1 import resample
from recognition.sigils import SIGILS

W, H, CAM_W = 1280, 720, 960                    # window; the camera takes the left 960 x 720
COL_X, COL_W = CAM_W, W - CAM_W
CARD_W, CARD_H = 296, 150
SLOTS = [(COL_X + COL_W // 2, 18 + CARD_H // 2 + i * (CARD_H + 12)) for i in range(3)]
BOOK_BIG, BOOK_CENTER = (640, 400), (CAM_W // 2, H // 2)
BOOK_DOCK_SIZE, BOOK_DOCK = (292, 184), (COL_X + COL_W // 2, 612)
INTRO_S, CLOSE_S, CAST_S, FIZZLE_S = 3.9, 1.2, 3.4, 1.9
COVER_TITLE = ("The Book", "of", "Forgotten", "Spells")      # the four lines embossed on the cover


@dataclass(frozen=True)
class Spell:
    sigil: str      # which shape the recognizer must see (a key of recognition.sigils.SIGILS)
    name: str
    line: str       # one line of flavor text


SPELLS: List[Spell] = [
    Spell("Slash", "Falling Star", "A wish on a silver thread."),
    Spell("Fang", "Crow's Wing", "One flap, and the night turns."),
    Spell("Bolt", "Storm Charm", "Bottled thunder. Handle gently."),
    Spell("Rake", "Mountain Rune", "Old stone remembers the way."),
    Spell("Spear", "Witch's Needle", "Stitches a hole in the dark."),
    Spell("Scythe", "Crooked Staff", "Leans on the wind, not on you."),
    Spell("Crush", "Ash Stairway", "Four steps to somewhere cozy."),
    Spell("Bite", "Lantern Beam", "Points at things best left alone."),
    Spell("Talon", "Sparrow's Claw", "Small, brave and a bit sticky."),
    Spell("Quake", "Ripple Rune", "Makes puddles gossip."),
    Spell("Wall", "Hollow Arch", "Step through. Mind your hat."),
    Spell("Shield", "Dewdrop", "Holds one tiny rainbow."),
    Spell("Ring", "Full Moon", "Brightest on cauldron nights."),
    Spell("Cup", "Cauldron", "Bubbling with unfinished business."),
    Spell("Buckler", "Hex Spiral", "Round and round and up it goes."),
    Spell("Aegis", "Witch's Hat", "Pointy, mysterious, slightly bent."),
    Spell("Gate", "Cottage Door", "Knock twice for tea."),
    Spell("Mend", "Pulse Rune", "A heartbeat in the hedge."),
    Spell("Bloom", "Wild Rose", "Pretty, and stubborn about thorns."),
    Spell("Hourglass", "Sandglass", "Dusk pours slowly."),
    Spell("Bowtie", "Ribbon Knot", "Ties up loose spells."),
    Spell("Fade", "Twin Crescents", "Two moons, one secret."),
    Spell("Wisp", "Marsh Wave", "Follows the little marsh light."),
    Spell("Rise", "Tent Peak", "Where the broom lands at night."),
    Spell("Spring", "Curling Fern", "Unfurls when nobody is looking."),
    Spell("Heart", "Potion No. 9", "Smells of roses and trouble."),
]
BY_SIGIL = {s.sigil: s for s in SPELLS}


def sigil_points(sigil: str, box: float, center: Tuple[float, float], n: int = 160) -> List[Tuple[float, float]]:
    """The sigil's shape, evenly spaced, fitted into a box of `box` pixels around `center`."""
    pts = resample([tuple(p) for p in SIGILS[sigil][0]], n)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    s = box / span
    mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return [((x - mx) * s + center[0], (y - my) * s + center[1]) for x, y in pts]


def make_card(spell: Spell, ts: look.Typeset, w: int = CARD_W, h: int = CARD_H) -> Sprite:
    """A parchment card: the sigil to draw on the left, name and a line of flavor on the right."""
    img = look.parchment(w, h, seed=sum(map(ord, spell.sigil)))
    cv2.rectangle(img, (6, 6), (w - 7, h - 7), INK_SOFT, 1, cv2.LINE_AA)
    cv2.rectangle(img, (10, 10), (w - 11, h - 11), AMBER_DEEP, 1, cv2.LINE_AA)
    box = h - 36
    x0 = y0 = 18
    cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + box + 2, y0 + box + 2), INK_SOFT, 1, cv2.LINE_AA)
    pts = sigil_points(spell.sigil, box * 0.66, (x0 + box / 2, y0 + box / 2), 80)
    cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, INK, 3, cv2.LINE_AA)
    cv2.circle(img, (int(pts[0][0]), int(pts[0][1])), 5, AMBER_DEEP, -1, cv2.LINE_AA)       # where to start
    tx = x0 + box + 18
    room = w - tx - 16

    def fit(text: str, kind: str, sizes: Sequence[int], max_lines: int):
        """The largest size at which the text wraps within the room, without being cut or too wide."""
        for px in sizes:
            lines = ts.wrap(text, kind, px, room, max_lines)
            if " ".join(lines) == text and all(ts.width(ln, kind, px) <= room for ln in lines):
                return px, lines
        px = sizes[-1]
        return px, ts.wrap(text, kind, px, room, max_lines)

    y = 46
    px, lines = fit(spell.name, "title", (20, 18, 16, 14), 2)
    for line in lines:
        ts.draw(img, line, tx, y, "title", px, INK, shadow=False)
        y += px + 6
    y += 8
    px, lines = fit(spell.line, "body", (16, 15, 14, 13), 4)
    for line in lines:
        ts.draw(img, line, tx, y, "body", px, INK_SOFT, shadow=False)
        y += px + 4
    return Sprite(img, look.rounded_mask(w, h, 10))


class SpellBook:
    def __init__(self, seed: Optional[int] = None, offer: int = 3, fonts_dir: str = "fonts", quality: str = "high"):
        self.rng = random.Random(seed)
        self.offer = offer
        self.quality = quality
        self.ts = look.Typeset(fonts_dir)
        self.layers = look.Layers(W, H, 4 if quality != "low" else 8)
        self._open_book = look.open_book()
        self._closed_book = look.closed_book(ts=self.ts, title=COVER_TITLE)
        self._column = look.column_background(COL_W, H)
        self._vig = look.vignette(CAM_W, H)
        self._cards: Dict[str, Sprite] = {}
        self.reset()

    def reset(self) -> None:
        self.state = "asleep"
        self.t0 = 0.0
        self.offered: List[str] = []
        self.chosen: Optional[str] = None
        self.cast_count = 0
        self.trail: List[Tuple[float, float]] = []
        self.trail_end: Optional[float] = None
        self.deal_t0: Optional[float] = None
        self.particles: List[list] = []
        self._previous: set = set()
        self._path: List[Tuple[float, float]] = []
        self._ambient = 0.0

    # ---- logic ----------------------------------------------------------------------------------
    def candidates(self) -> Optional[List[str]]:
        """The sigils the recognizer should choose between right now (None = no restriction)."""
        return list(self.offered) if self.state == "choosing" else None

    def new_cards(self, now: float = 0.0) -> None:
        if self.state == "choosing":
            self._deal()
            self.deal_t0 = now

    def _deal(self) -> None:
        pool = [s.sigil for s in SPELLS if s.sigil not in self._previous] or [s.sigil for s in SPELLS]
        self.offered = self.rng.sample(pool, self.offer)
        self._previous = set(self.offered)

    def _enter(self, state: str, now: float) -> None:
        self.state, self.t0 = state, now
        if state == "cast":
            self._path = sigil_points(self.chosen, 330, (CAM_W / 2, 330))

    def update(self, resp: dict, now: float) -> Optional[str]:
        """Feed one result. Returns "reset" when the session should start over (the fist closed the book)."""
        phase, events, s = resp["phase"], resp["events"], self.state
        if s == "choosing":
            if "pinch_begin" in events:
                self.trail, self.trail_end = [], None
            if phase == "drawing" and resp["pinching"] and resp["point"]:
                self.trail.append((resp["point"][0], resp["point"][1]))
            if "pinch_end" in events and self.trail_end is None:
                self.trail_end = now
        if phase == "locked" and s not in ("asleep", "closing"):
            self.trail = []
            self._enter("closing", now)
            return "reset"
        t = now - self.t0
        if s == "closing":
            if t >= CLOSE_S:
                self._enter("asleep", now)
            return None
        if s == "asleep":
            if phase in ("ready", "drawing"):
                self._deal()
                self._enter("intro", now)
                self._embers(BOOK_CENTER, 30, 60.0)
            return None
        if s == "intro":
            if t >= INTRO_S:
                self._enter("choosing", now)
                self.deal_t0 = None
            return None
        if s in ("cast", "fizzle"):
            if t >= (CAST_S if s == "cast" else FIZZLE_S):
                if s == "cast":
                    self._deal()
                    self.deal_t0 = now
                self.trail, self.trail_end, self.chosen = [], None, None
                self._enter("choosing", now)
            return None
        stroke = resp.get("stroke")                             # state is "choosing"
        if stroke:
            if stroke["label"] in self.offered:
                self.chosen = stroke["label"]
                self.cast_count += 1
                if self.trail_end is None:
                    self.trail_end = now
                for i, sigil in enumerate(self.offered):
                    if sigil != self.chosen:
                        self._ash_rect(SLOTS[i], CARD_W, CARD_H, 45)
                self._enter("cast", now)
            else:
                self._ash_trail()
                self.trail, self.trail_end = [], None
                self._enter("fizzle", now)
        return None

    # ---- particles ------------------------------------------------------------------------------
    def _add(self, x, y, vx, vy, life, size, kind) -> None:
        if len(self.particles) > 260:
            self.particles.pop(0)
        self.particles.append([x, y, vx, vy, life, life, size, kind])

    def _embers(self, c, n: int, spread: float) -> None:
        for _ in range(n):
            self._add(c[0] + self.rng.uniform(-spread, spread * 3), c[1] + self.rng.uniform(-spread, spread),
                      self.rng.uniform(-8, 8), self.rng.uniform(-50, -18), self.rng.uniform(1.8, 3.6),
                      self.rng.choice((1, 2)), "ember")

    def _ash_rect(self, c, w: int, h: int, n: int) -> None:
        for _ in range(n):
            self._add(c[0] + self.rng.uniform(-w / 2, w / 2), c[1] + self.rng.uniform(-h / 2, h / 2),
                      self.rng.uniform(-14, 14), self.rng.uniform(4, 26), self.rng.uniform(1.0, 2.2),
                      self.rng.choice((1, 2, 2)), "ash")

    def _ash_trail(self) -> None:
        for x, y in self.trail[::3]:
            for _ in range(2):
                self._add(x * CAM_W + self.rng.uniform(-6, 6), y * H + self.rng.uniform(-6, 6),
                          self.rng.uniform(-14, 14), self.rng.uniform(6, 34), self.rng.uniform(0.9, 1.9),
                          self.rng.choice((1, 2)), "ash")

    def _spawn(self, now: float, dt: float) -> None:
        s = self.state
        pose = self._book_pose(now)
        if s in ("asleep", "intro", "choosing"):
            self._ambient += dt * 2.4
            while self._ambient >= 1.0:
                self._ambient -= 1.0
                self._embers((pose["cx"] - pose["w"] * 0.15, pose["cy"] - pose["h"] * 0.15), 1, pose["w"] * 0.18)
        elif s == "cast" and self._path:
            self._ambient += dt * 14
            while self._ambient >= 1.0:
                self._ambient -= 1.0
                x, y = self.rng.choice(self._path)
                self._add(x, y, self.rng.uniform(-9, 9), self.rng.uniform(-58, -34), self.rng.uniform(1.8, 2.8),
                          self.rng.uniform(5, 9), "smoke")

    def _draw_particles(self, canvas, dt: float) -> None:
        keep = []
        for p in self.particles:
            p[4] -= dt
            if p[4] <= 0:
                continue
            frac = p[4] / p[5]
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            kind = p[7]
            if kind == "ash":
                p[3] += 20 * dt
                cv2.circle(canvas, (int(p[0]), int(p[1])), int(p[6]), scale_color(ASH, 0.4 + 0.8 * frac), -1)
            elif kind == "ember":
                p[0] += math.sin(p[4] * 3 + p[5]) * 6 * dt
                self.layers.glow_circle((p[0], p[1]), 11 * p[6], scale_color(AMBER, 0.75 * math.sin(min(1.0, frac * 1.6) * math.pi / 2)))
                self.layers.sharp_circle((p[0], p[1]), int(p[6]), scale_color(AMBER_LIGHT, frac + 0.2))
            else:                                               # smoke: grows and thins out
                p[6] += 11 * dt
                self.layers.glow_circle((p[0], p[1]), p[6] * 2.2, scale_color(OLIVE_LIGHT, 0.55 * frac))
            keep.append(p)
        self.particles = keep

    # ---- poses ----------------------------------------------------------------------------------
    def _dim(self, now: float) -> float:
        t, s = now - self.t0, self.state
        if s == "asleep":
            return 0.62
        if s == "intro":
            return 0.62 if t < 2.9 else lerp(0.62, 0.0, smooth((t - 2.9) / 1.0))
        if s == "closing":
            return lerp(0.0, 0.62, smooth(t / CLOSE_S))
        if s == "cast":
            return 0.30 * smooth(t / 0.5) * (1 - smooth((t - 2.9) / 0.5))
        return 0.0

    def _book_pose(self, now: float) -> dict:
        t, s = now - self.t0, self.state
        (cx, cy), (bw, bh), (dw, dh) = BOOK_CENTER, BOOK_BIG, BOOK_DOCK_SIZE
        dock = dict(cx=BOOK_DOCK[0], cy=BOOK_DOCK[1], w=dw, h=dh, open=1.0, alpha=1.0, glow=0.35 + 0.1 * math.sin(now * 1.7))
        if s == "asleep":
            return dict(cx=cx, cy=cy, w=bw, h=bh, open=0.0, alpha=1.0, glow=0.35 + 0.12 * math.sin(now * 1.7))
        if s == "intro":
            r = smooth((t - 2.9) / 1.0)
            glow = 1.0 if t < 0.5 else lerp(1.0, 0.5, smooth((t - 0.5) / 1.5))
            return dict(cx=lerp(cx, BOOK_DOCK[0], r), cy=lerp(cy, BOOK_DOCK[1], r), w=lerp(bw, dw, r), h=lerp(bh, dh, r),
                        open=smooth(t / 1.4), alpha=1.0, glow=glow)
        if s == "closing":
            r = smooth(t / 0.9)
            return dict(cx=lerp(BOOK_DOCK[0], cx, r), cy=lerp(BOOK_DOCK[1], cy, r), w=lerp(dw, bw, r), h=lerp(dh, bh, r),
                        open=1 - smooth((t - 0.5) / 0.7), alpha=1.0, glow=0.5)
        if s == "cast" and t < 0.8:
            dock["glow"] = 1.0 - 0.6 * t / 0.8
        return dock

    def _cards_pose(self, now: float) -> List[dict]:
        t, s = now - self.t0, self.state
        out = []
        if not self.offered or s == "asleep":
            return out
        for i, sigil in enumerate(self.offered[:self.offer]):
            slot = SLOTS[i]
            d = dict(spell=BY_SIGIL[sigil], cx=slot[0], cy=slot[1], scale=1.0, alpha=1.0, chosen=False)
            if s == "intro":
                q = ease_out((t - (1.1 + 0.35 * i)) / 0.9)
                hover = (200 + 280 * i, 130)
                r = smooth((t - 2.9) / 1.0)
                x = lerp(lerp(BOOK_CENTER[0], hover[0], q), slot[0], r)
                y = lerp(lerp(BOOK_CENTER[1] - 10, hover[1], q), slot[1], r)
                d.update(cx=x, cy=y, scale=lerp(lerp(0.2, 0.92, q), 1.0, r), alpha=smooth(q * 1.4))
            elif s == "closing":
                d["alpha"] = 1 - clamp01(t / 0.5)
            elif s == "cast":
                if sigil == self.chosen:
                    d["chosen"] = True
                else:
                    d["alpha"] = 1 - smooth(t / 0.9)
            elif self.deal_t0 is not None:
                q = ease_out((now - self.deal_t0 - 0.3 * i) / 0.7)
                if q < 1.0:
                    d.update(cx=lerp(BOOK_DOCK[0], slot[0], q), cy=lerp(BOOK_DOCK[1] - 20, slot[1], q),
                             scale=lerp(0.3, 1.0, q), alpha=smooth(q * 1.5))
            out.append(d)
        return out

    # ---- drawing --------------------------------------------------------------------------------
    def _draw_book(self, canvas, p: dict) -> None:
        o, w, h = p["open"], p["w"], p["h"]
        cross = smooth((o - 0.15) / 0.5)                        # 0 closed ... 1 open
        if cross < 0.999:
            ch = h * 0.95
            cw = ch * self._closed_book.bgr.shape[1] / self._closed_book.bgr.shape[0]
            look.blit(canvas, self._closed_book.resized(cw, ch), p["cx"], p["cy"], p["alpha"] * (1 - cross))
        if cross > 0.001:
            sx = lerp(0.42, 1.0, smooth(o))
            look.blit(canvas, self._open_book.resized(w * sx, h), p["cx"], p["cy"], p["alpha"] * cross)
        self.layers.glow_circle((p["cx"], p["cy"]), max(w, h) * 0.62, scale_color(mix(AMBER, OLIVE_LIGHT, 0.25), p["glow"] * 0.55))

    def _card(self, spell: Spell) -> Sprite:
        if spell.sigil not in self._cards:
            self._cards[spell.sigil] = make_card(spell, self.ts)
        return self._cards[spell.sigil]

    def _draw_cards(self, canvas, now: float) -> None:
        for c in self._cards_pose(now):
            sprite = self._card(c["spell"])
            if abs(c["scale"] - 1.0) > 0.004:
                sprite = sprite.resized(CARD_W * c["scale"], CARD_H * c["scale"])
            look.blit(canvas, sprite, c["cx"], c["cy"], c["alpha"])
            if c["chosen"]:
                x0, y0 = c["cx"] - CARD_W / 2, c["cy"] - CARD_H / 2
                box = [(x0, y0), (x0 + CARD_W, y0), (x0 + CARD_W, y0 + CARD_H), (x0, y0 + CARD_H), (x0, y0)]
                pulse = 0.75 + 0.25 * math.sin(now * 7)
                self.layers.glow_line(box, scale_color(AMBER, pulse), 14)
                self.layers.sharp_line(box, AMBER_LIGHT, 2)

    def _draw_ember(self, resp: dict, now: float) -> None:
        if not resp.get("hand_seen") or not resp.get("point"):
            return
        x, y = resp["point"][0] * CAM_W, resp["point"][1] * H
        pinching = bool(resp.get("pinching"))
        k = 0.45 if self.state == "asleep" else 1.0
        r = (9 if pinching else 6) * (1 + 0.12 * math.sin(now * 9))
        self.layers.glow_circle((x, y), r * 3.0, scale_color(AMBER, k))
        self.layers.sharp_circle((x, y), 3 if pinching else 2, scale_color(GLOW_WHITE, k))

    def _draw_trail(self, now: float) -> None:
        n = len(self.trail)
        if n < 2:
            return
        f = 1.0
        if self.trail_end is not None:
            f = 1.0 - clamp01((now - self.trail_end) / 1.0)
            if f <= 0:
                self.trail, self.trail_end = [], None
                return
        pts = [(x * CAM_W, y * H) for x, y in self.trail[-500:]]
        m = len(pts)
        self.layers.glow_line(pts, scale_color(AMBER, 0.9 * f), 14)
        for i in range(1, m):                                   # cooling ink: hot white-gold at the tip, amber behind
            self.layers.sharp_line(pts[i - 1:i + 1], scale_color(mix(AMBER_DEEP, GLOW_WHITE, i / m), f), 3)

    def _draw_cast_sigil(self, now: float) -> None:
        if self.state != "cast" or not self._path:
            return
        t = now - self.t0
        p = ease_out(t / 1.3)
        n = max(2, int(p * len(self._path)))
        a = (1 - smooth((t - 2.7) / 0.7)) * (0.88 + 0.12 * math.sin(t * 6))
        pts = self._path[:n]
        self.layers.glow_line(pts, scale_color(AMBER, a), 22)
        self.layers.sharp_line(pts, scale_color(AMBER_LIGHT, a), 6)
        self.layers.sharp_line(pts, scale_color(GLOW_WHITE, a), 2)
        if p < 1.0:
            self.layers.glow_circle(pts[-1], 30, scale_color(GLOW_WHITE, 1.0))

    def _draw_text(self, canvas, now: float, hud: Sequence[str]) -> None:
        ts, s, t = self.ts, self.state, now - self.t0
        if s == "asleep":
            ts.draw(canvas, "The grimoire sleeps", CAM_W // 2, 626, "title", 40, AMBER_LIGHT, "c", glow=0.5)
            ts.draw(canvas, "Pinch thumb and finger, then spread them wide to wake it.", CAM_W // 2, 668, "body", 24, PARCH, "c")
        elif s in ("choosing", "fizzle", "cast"):
            canvas[0:100, :CAM_W] = (canvas[0:100, :CAM_W] * 0.62).astype(np.uint8)
            if s == "fizzle":
                ts.draw(canvas, "The ink would not hold.", 28, 46, "title", 32, PARCH)
                ts.draw(canvas, "Try again: draw it a little bigger and slower.", 28, 80, "body", 22, OLIVE_LIGHT)
            else:
                ts.draw(canvas, "Draw one of the sigils in the air.", 28, 46, "title", 30, PARCH)
                ts.draw(canvas, "Pinch to begin. Let go to cast.", 28, 80, "body", 22, OLIVE_LIGHT)
        if s == "cast" and self.chosen:
            a = smooth((t - 0.8) / 0.7) * (1 - smooth((t - 2.8) / 0.6))
            if a > 0.01:
                canvas[520:650, :CAM_W] = (canvas[520:650, :CAM_W] * (1 - 0.4 * a)).astype(np.uint8)
                spell = BY_SIGIL[self.chosen]
                ts.draw(canvas, spell.name.upper(), CAM_W // 2, 588, "title", 48, AMBER_LIGHT, "c", alpha=a, glow=0.8)
                ts.draw(canvas, spell.line, CAM_W // 2, 632, "body", 26, PARCH, "c", alpha=a)
        if self.cast_count:
            ts.draw(canvas, f"Spells cast: {self.cast_count}", CAM_W - 24, 46, "body", 22, AMBER_LIGHT, "r")
        for i, line in enumerate(hud):
            ts.draw(canvas, line, 18, H - 14 - 20 * (len(hud) - 1 - i), "body", 15, OLIVE_LIGHT, shadow=True)

    def render(self, canvas, cam, resp: dict, now: float, dt: float, hud: Sequence[str] = ()) -> None:
        """Draw one frame into canvas (1280 x 720). cam is the camera picture at 960 x 720."""
        self.layers.clear()
        canvas[:, :CAM_W] = look.grade(cam, self._vig, self._dim(now))
        canvas[:, COL_X:] = self._column
        self._spawn(now, dt)
        self._draw_ember(resp, now)
        self._draw_trail(now)
        self._draw_cast_sigil(now)
        self._draw_book(canvas, self._book_pose(now))
        self._draw_cards(canvas, now)
        self._draw_particles(canvas, dt)
        self.layers.apply(canvas)
        self._draw_text(canvas, now, hud)
