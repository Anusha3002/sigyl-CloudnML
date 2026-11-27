"""Look of the spellbook: palette, fonts, procedural textures and small drawing helpers.

Everything here is drawn in code (no image files), in warm amber with olive green as the only accent.
Text uses Pillow with the fonts in fonts/ (see scripts/download_fonts.sh); without them it falls back to
OpenCV's built-in fonts, so the demo always runs.
"""
import glob
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Color = Tuple[int, int, int]      # BGR

# ---- palette: amber and parchment, olive green as the accent ----------------------------------
INK = (28, 36, 58)
INK_SOFT = (56, 72, 104)
PARCH = (182, 218, 236)
PARCH_MID = (142, 186, 216)
PARCH_DARK = (92, 134, 172)
LEATHER = (24, 36, 44)
LEATHER_LIGHT = (42, 60, 70)
AMBER = (44, 158, 238)
AMBER_LIGHT = (120, 205, 252)
AMBER_DEEP = (24, 92, 170)
GLOW_WHITE = (205, 238, 255)
OLIVE = (70, 128, 112)
OLIVE_LIGHT = (108, 164, 150)
OLIVE_DARK = (44, 72, 66)
ASH = (120, 132, 136)


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def smooth(x: float) -> float:
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_out(x: float) -> float:
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1: Color, c2: Color, t: float) -> Color:
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))      # type: ignore


def scale_color(c: Color, f: float) -> Color:
    return tuple(int(min(255, max(0, v * f))) for v in c)         # type: ignore


# ---- text -------------------------------------------------------------------------------------
class Typeset:
    """Draws text with Pillow fonts when available, OpenCV fonts otherwise. Masks are cached."""

    def __init__(self, fonts_dir: str = "fonts"):
        self._pil = None
        try:
            from PIL import Image, ImageDraw, ImageFont
            self._pil = (Image, ImageDraw, ImageFont)
        except ImportError:
            pass
        self.paths = {"title": self._find(fonts_dir, "cinzel"), "body": self._find(fonts_dir, "imfell")}
        self._fonts: Dict[Tuple[str, int], object] = {}
        self._masks: Dict[Tuple[str, str, int], Tuple[np.ndarray, int]] = {}

    @staticmethod
    def _find(folder: str, key: str) -> Optional[str]:
        for path in sorted(glob.glob(os.path.join(folder, "*.[to]tf"))):
            if key in os.path.basename(path).lower():
                return path
        return None

    @property
    def using_fonts(self) -> bool:
        return bool(self._pil and (self.paths["title"] or self.paths["body"]))

    def _font(self, kind: str, px: int):
        key = (kind, px)
        if key not in self._fonts:
            font = None
            path = self.paths.get(kind)
            if self._pil and path:
                try:
                    font = self._pil[2].truetype(path, px)
                    if kind == "title":
                        try:
                            font.set_variation_by_axes([600])      # a variable font: medium-bold weight
                        except Exception:
                            pass
                except Exception:
                    font = None
            self._fonts[key] = font
        return self._fonts[key]

    def mask(self, text: str, kind: str, px: int) -> Tuple[np.ndarray, int]:
        """(alpha mask uint8, baseline row). The mask has 4 px of padding on every side."""
        key = (text, kind, px)
        hit = self._masks.get(key)
        if hit is not None:
            return hit
        if len(self._masks) > 600:
            self._masks.clear()
        font = self._font(kind, px)
        if font is not None:
            Image, ImageDraw, _ = self._pil
            ascent, descent = font.getmetrics()
            w, h = int(font.getlength(text)) + 8, ascent + descent + 8
            img = Image.new("L", (max(w, 1), h), 0)
            ImageDraw.Draw(img).text((4, 4), text, font=font, fill=255)
            out = (np.asarray(img, dtype=np.uint8).copy(), 4 + ascent)
        else:
            face = cv2.FONT_HERSHEY_DUPLEX if kind == "title" else cv2.FONT_HERSHEY_SIMPLEX
            scale = px / 26.0
            thick = 2 if (kind == "title" and px >= 30) else 1
            (tw, th), base = cv2.getTextSize(text, face, scale, thick)
            m = np.zeros((th + base + 8, tw + 8), np.uint8)
            cv2.putText(m, text, (4, 4 + th), face, scale, 255, thick, cv2.LINE_AA)
            out = (m, 4 + th)
        self._masks[key] = out
        return out

    def width(self, text: str, kind: str, px: int) -> int:
        return max(0, self.mask(text, kind, px)[0].shape[1] - 8)

    def wrap(self, text: str, kind: str, px: int, max_w: int, max_lines: int = 4) -> List[str]:
        lines, cur = [], ""
        for word in text.split():
            trial = (cur + " " + word).strip()
            if cur and self.width(trial, kind, px) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines[:max_lines]

    def draw(self, img, text: str, x: int, y: int, kind: str, px: int, color: Color, anchor: str = "l",
             alpha: float = 1.0, glow: float = 0.0, shadow: bool = True) -> None:
        """Draw text with its baseline at y. anchor: l (x is the left edge), c (centre) or r (right edge)."""
        if not text or alpha <= 0:
            return
        mask, base = self.mask(text, kind, px)
        w = mask.shape[1] - 8
        left = x if anchor == "l" else x - w // 2 if anchor == "c" else x - w
        ox, oy = int(left) - 4, int(y) - base
        if glow > 0:
            halo = cv2.GaussianBlur(mask, (0, 0), max(1.5, px * 0.22))
            _paint(img, halo, ox, oy, color, min(1.0, alpha * glow))
        if shadow:
            _paint(img, mask, ox + 1, oy + 2, (0, 0, 0), alpha * 0.6)
        _paint(img, mask, ox, oy, color, alpha)


def _paint(img, mask: np.ndarray, x: int, y: int, color: Color, alpha: float) -> None:
    H, W = img.shape[:2]
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)[..., None] * (alpha / 255.0)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)


# ---- compositing ------------------------------------------------------------------------------
class Sprite:
    """A picture with a soft alpha mask (float32, 0..1)."""

    def __init__(self, bgr: np.ndarray, mask: np.ndarray):
        self.bgr, self.mask = bgr, mask

    def resized(self, w: int, h: int) -> "Sprite":
        w, h = max(1, int(w)), max(1, int(h))
        if (w, h) == (self.bgr.shape[1], self.bgr.shape[0]):
            return self
        interp = cv2.INTER_AREA if w < self.bgr.shape[1] else cv2.INTER_LINEAR
        return Sprite(cv2.resize(self.bgr, (w, h), interpolation=interp),
                      cv2.resize(self.mask, (w, h), interpolation=cv2.INTER_LINEAR))


def blit(dst, sprite: Sprite, cx: float, cy: float, alpha: float = 1.0) -> None:
    """Paste a sprite centred on (cx, cy), clipped to dst."""
    if alpha <= 0.003:
        return
    h, w = sprite.bgr.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    a = sprite.mask[y0 - y:y1 - y, x0 - x:x1 - x][..., None] * min(1.0, alpha)
    roi = dst[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + sprite.bgr[y0 - y:y1 - y, x0 - x:x1 - x] * a).astype(np.uint8)


def rounded_mask(w: int, h: int, r: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255.0


class Layers:
    """Two additive light layers: a blurred glow (cheap, drawn at a fraction of the size) and a sharp one."""

    def __init__(self, w: int, h: int, scale: int = 4):
        self.w, self.h, self.s = w, h, scale
        self.glow = np.zeros((h // scale, w // scale, 3), np.uint8)
        self.sharp = np.zeros((h, w, 3), np.uint8)

    def clear(self) -> None:
        self.glow[:] = 0
        self.sharp[:] = 0

    def glow_line(self, pts: Sequence[Tuple[float, float]], color: Color, thickness: int) -> None:
        if len(pts) >= 2:
            a = (np.array(pts, np.float32) / self.s).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.glow, [a], False, color, max(1, int(round(thickness / self.s))), cv2.LINE_AA)

    def glow_circle(self, c: Tuple[float, float], r: float, color: Color) -> None:
        cv2.circle(self.glow, (int(c[0] / self.s), int(c[1] / self.s)), max(1, int(r / self.s)), color, -1, cv2.LINE_AA)

    def sharp_line(self, pts: Sequence[Tuple[float, float]], color: Color, thickness: int) -> None:
        if len(pts) >= 2:
            a = np.array(pts, np.float32).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.sharp, [a], False, color, thickness, cv2.LINE_AA)

    def sharp_circle(self, c: Tuple[float, float], r: int, color: Color) -> None:
        cv2.circle(self.sharp, (int(c[0]), int(c[1])), r, color, -1, cv2.LINE_AA)

    def apply(self, canvas, strength: float = 1.0) -> None:
        blur = cv2.GaussianBlur(self.glow, (0, 0), 1.6)
        up = cv2.resize(blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if strength != 1.0:
            up = cv2.convertScaleAbs(up, alpha=strength)
        cv2.add(canvas, up, dst=canvas)
        cv2.add(canvas, self.sharp, dst=canvas)


# ---- camera grading ---------------------------------------------------------------------------
_TINT = (0.80, 0.93, 1.05)      # B, G, R multipliers: warm


def vignette(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    v = np.clip(1.0 - 0.62 * r ** 2.2, 0.0, 1.0)
    return np.repeat((v * 255).astype(np.uint8)[..., None], 3, axis=2)


def grade(cam: np.ndarray, vig: np.ndarray, dim: float) -> np.ndarray:
    """Warm tint, vignette and optional dimming (0 = untouched brightness, 1 = black)."""
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.empty((1, 256, 3), np.uint8)
    for ch in range(3):
        lut[0, :, ch] = np.clip((x ** 1.08) * _TINT[ch] * (1.0 - dim) * 255.0, 0, 255).astype(np.uint8)
    out = cv2.LUT(cam, lut)
    return cv2.multiply(out, vig, scale=1.0 / 255.0)


# ---- textures ---------------------------------------------------------------------------------
def _noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    small = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def parchment(w: int, h: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = 0.5 * _noise(h, w, 24, rng) + 0.3 * _noise(h, w, 8, rng) + 0.2 * _noise(h, w, 2, rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(xx, w - 1 - xx) / (w * 0.5), np.minimum(yy, h - 1 - yy) / (h * 0.5))
    burn = np.clip((1.0 - np.clip(edge * 7.0, 0, 1)) * 0.75 + (n - 0.55) * 0.5, 0.0, 1.0)[..., None]
    return (np.array(PARCH, np.float32) * (1 - burn) + np.array(PARCH_DARK, np.float32) * burn).astype(np.uint8)


def leather(w: int, h: int, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = (0.6 * _noise(h, w, 30, rng) + 0.25 * _noise(h, w, 5, rng) + 0.15 * _noise(h, w, 2, rng))[..., None]
    return (np.array(LEATHER, np.float32) * (1 - v) + np.array(LEATHER_LIGHT, np.float32) * v).astype(np.uint8)


def column_background(w: int, h: int, seed: int = 3) -> np.ndarray:
    """Dark wood with an edge shadow where it meets the camera."""
    rng = np.random.default_rng(seed)
    grain = cv2.resize(rng.random((h, 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.8)
    v = (0.45 * grain + 0.35 * _noise(h, w, 50, rng) + 0.2 * _noise(h, w, 3, rng))[..., None]
    img = np.array(LEATHER, np.float32) * (1 - v) + np.array(LEATHER_LIGHT, np.float32) * v
    shadow = np.clip(1.0 - np.arange(w, dtype=np.float32) / 26.0, 0, 1)[None, :, None] * 0.7
    return (img * (1 - shadow)).astype(np.uint8)


# ---- the book ---------------------------------------------------------------------------------
def open_book(w: int = 700, h: int = 440, seed: int = 7) -> Sprite:
    rng = np.random.default_rng(seed)
    img = leather(w, h, seed)
    m = max(6, int(h * 0.045))
    pw, ph = (w - 2 * m) // 2, h - 2 * m
    g = np.linspace(0, 1, pw, dtype=np.float32)
    shade = (0.52 + 0.48 * (1 - g ** 4))[None, :, None]
    left = (parchment(pw, ph, seed + 1) * shade).astype(np.uint8)
    right = (parchment(pw, ph, seed + 2) * shade[:, ::-1]).astype(np.uint8)
    img[m:m + ph, m:m + pw] = left
    img[m:m + ph, m + pw:m + 2 * pw] = right
    # page edges: thin light lines along the bottom of each page
    for k in range(4):
        y = m + ph - 2 - k * 2
        cv2.line(img, (m + 4, y), (m + 2 * pw - 4, y), mix(PARCH, PARCH_DARK, 0.4 + 0.15 * k), 1, cv2.LINE_AA)
    # handwriting: rows of short wobbly ink strokes
    for px0 in (m, m + pw):
        x_start, x_end = px0 + int(pw * 0.12), px0 + int(pw * 0.88)
        for row in range(10):
            y = m + int(ph * (0.30 + row * 0.058))
            x = x_start
            while x < x_end - 10:
                seg = int(rng.integers(14, 46))
                x2 = min(x + seg, x_end)
                pts = [(xx, y + int(rng.integers(-1, 2))) for xx in range(x, x2, 5)]
                if len(pts) >= 2:
                    cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, INK_SOFT, 1, cv2.LINE_AA)
                x = x2 + int(rng.integers(6, 12))
    # a circle-and-star doodle on the left page, a leafy sprig on the right
    cx, cy, r = m + pw // 2, m + int(ph * 0.15), int(ph * 0.09)
    cv2.circle(img, (cx, cy), r, INK, 1, cv2.LINE_AA)
    star = [(cx + (r * 0.95 if i % 2 == 0 else r * 0.4) * math.sin(math.pi * i / 4),
             cy - (r * 0.95 if i % 2 == 0 else r * 0.4) * math.cos(math.pi * i / 4)) for i in range(8)]
    cv2.polylines(img, [np.array(star, np.int32).reshape(-1, 1, 2)], True, AMBER_DEEP, 1, cv2.LINE_AA)
    sx, sy = m + pw + pw // 2, m + int(ph * 0.22)
    cv2.line(img, (sx, sy), (sx, sy - int(ph * 0.14)), OLIVE_DARK, 1, cv2.LINE_AA)
    for k in range(4):
        yy = sy - int(ph * 0.035) * (k + 1)
        for sgn in (-1, 1):
            cv2.ellipse(img, (sx + sgn * 9, yy), (9, 4), -sgn * 30, 0, 360, OLIVE_DARK, -1, cv2.LINE_AA)
    # gutter and outline
    cv2.line(img, (w // 2, m), (w // 2, h - m), (30, 40, 56), 3, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), LEATHER_LIGHT, 2, cv2.LINE_AA)
    return Sprite(img, rounded_mask(w, h, max(6, int(h * 0.035))))


def _star_points(c: Tuple[float, float], r_out: float, r_in: float, n: int = 8, rot: float = 0.0):
    pts = []
    for k in range(2 * n):
        r = r_out if k % 2 == 0 else r_in
        a = rot + math.pi * k / n
        pts.append((c[0] + r * math.sin(a), c[1] - r * math.cos(a)))
    return np.array(pts, np.int32).reshape(-1, 1, 2)


def _crescent(gm: np.ndarray, c: Tuple[int, int], r: int, opens: int) -> None:
    """A crescent moon: opens = +1 opens to the right, -1 to the left."""
    cv2.circle(gm, c, r, 255, -1, cv2.LINE_AA)
    cv2.circle(gm, (c[0] + opens * int(r * 0.45), c[1]), int(r * 0.86), 0, -1, cv2.LINE_AA)


def _vine(gm: np.ndarray, p0, p1, amp: float, leaves: int, thick: int, leaf: float, flip: int = 1) -> None:
    """A curling vine from p0 to p1 with leaves on alternating sides."""
    n = 60
    d = np.array(p1, np.float32) - np.array(p0, np.float32)
    length = float(np.hypot(*d)) or 1.0
    d /= length
    perp = np.array([-d[1], d[0]], np.float32) * flip
    pts, tangents = [], []
    for k in range(n + 1):
        t = k / n
        off = amp * math.sin(t * 2 * math.pi * 1.5) * (1 - 0.35 * t)
        pts.append(np.array(p0, np.float32) + d * length * t + perp * off)
    cv2.polylines(gm, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA)
    for j in range(leaves):
        k = int((j + 0.5) / leaves * n)
        a = pts[k]
        side = 1 if j % 2 == 0 else -1
        tang = pts[min(k + 1, n)] - pts[max(k - 1, 0)]
        ang = math.degrees(math.atan2(tang[1], tang[0])) + side * 50
        cv2.ellipse(gm, (int(a[0]), int(a[1])), (int(leaf), max(2, int(leaf * 0.42))), ang, 0, 360, 255, -1, cv2.LINE_AA)


def _paste_mask(gm: np.ndarray, mask: np.ndarray, x: int, y: int) -> None:
    H, W = gm.shape
    h, w = mask.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 < x1 and y0 < y1:
        gm[y0:y1, x0:x1] = np.maximum(gm[y0:y1, x0:x1], mask[y0 - y:y1 - y, x0 - x:x1 - x])


def closed_book(w: int = 528, h: int = 660, seed: int = 11, ts: "Optional[Typeset]" = None,
                title: Sequence[str] = ("The Book", "of", "Forgotten", "Spells")) -> Sprite:
    """The closed grimoire: dark mottled leather, an embossed gold border with ornate corners, moon phases,
    a title, vines and a compass star, and straps on the spine. Drawn once in code."""
    ts = ts or Typeset("fonts")
    rng = np.random.default_rng(seed)
    u = w / 100.0
    t1, t2 = max(1, int(round(0.5 * u))), max(2, int(round(0.9 * u)))

    # leather: blotchy dark brown, rubbed lighter along the edges, ridged spine
    v = np.clip((0.5 * _noise(h, w, 40, rng) + 0.3 * _noise(h, w, 9, rng) + 0.2 * _noise(h, w, 2, rng) - 0.35) * 1.8, 0, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rub = np.clip(1.0 - np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / (3.2 * u), 0, 1) * 0.35
    v = np.clip(v + rub, 0, 1)[..., None]
    img = np.array((16, 26, 34), np.float32) * (1 - v) + np.array((38, 68, 94), np.float32) * v
    img[:, : int(11 * u)] *= 0.72
    for rx in (3.6, 7.4):
        cv2.line(img, (int(rx * u), 0), (int(rx * u), h), (12, 18, 24), t1, cv2.LINE_AA)
    img = img.astype(np.uint8)

    gm = np.zeros((h, w), np.uint8)                              # where there is gold
    px0, px1 = int(15 * u), int(93 * u)
    py0, py1 = int(0.045 * h), int(0.955 * h)
    cx = (px0 + px1) // 2
    pw = px1 - px0

    # double border
    cv2.rectangle(gm, (px0, py0), (px1, py1), 255, t2, cv2.LINE_AA)
    cv2.rectangle(gm, (px0 + int(2.2 * u), py0 + int(2.2 * u)), (px1 - int(2.2 * u), py1 - int(2.2 * u)), 255, t1, cv2.LINE_AA)

    # ornate corner plates (drawn once, flipped into the four corners)
    s = int(17 * u)
    plate = np.zeros((s, s), np.uint8)
    cv2.fillPoly(plate, [np.array([(0, 0), (s, 0), (int(s * .62), int(s * .16)), (int(s * .30), int(s * .30)),
                                   (int(s * .16), int(s * .62)), (0, s)], np.int32)], 255, cv2.LINE_AA)
    cv2.circle(plate, (int(s * .26), int(s * .26)), int(1.5 * u), 1, -1, cv2.LINE_AA)          # rivet (carved)
    cv2.ellipse(plate, (int(s * .50), int(s * .10)), (int(s * .20), int(s * .05)), 0, 0, 360, 1, t1, cv2.LINE_AA)
    cv2.ellipse(plate, (int(s * .10), int(s * .50)), (int(s * .05), int(s * .20)), 0, 0, 360, 1, t1, cv2.LINE_AA)
    cv2.line(plate, (int(s * .08), int(s * .08)), (int(s * .50), int(s * .50)), 1, t1, cv2.LINE_AA)
    for (fx, fy, ox, oy) in ((False, False, px0, py0), (True, False, px1 - s, py0),
                             (False, True, px0, py1 - s), (True, True, px1 - s, py1 - s)):
        p = plate[:, ::-1] if fx else plate
        p = p[::-1, :] if fy else p
        region = gm[oy:oy + s, ox:ox + s]
        region[p == 255] = 255
        region[p == 1] = 0

    # straps on the spine and a clasp with a star on the right edge
    for sy in (0.24, 0.70):
        y0, y1 = int(sy * h), int(sy * h) + int(7 * u)
        cv2.rectangle(gm, (0, y0), (int(26 * u), y1), 255, -1, cv2.LINE_AA)
        cv2.rectangle(gm, (int(1.6 * u), y0 + int(1.8 * u)), (int(24.4 * u), y1 - int(1.8 * u)), 0, t1, cv2.LINE_AA)
        for rx in (4, 13, 22):
            cv2.circle(gm, (int(rx * u), (y0 + y1) // 2), int(1.1 * u), 0, -1, cv2.LINE_AA)
        cv2.rectangle(gm, (int(22 * u), y0 - int(1.2 * u)), (int(27.5 * u), y1 + int(1.2 * u)), 255, t2, cv2.LINE_AA)
    cy_c = int(0.40 * h)
    cv2.fillPoly(gm, [np.array([(int(86 * u), cy_c - int(6 * u)), (w - 1, cy_c - int(7 * u)), (w - 1, cy_c + int(7 * u)),
                                (int(86 * u), cy_c + int(6 * u)), (int(83 * u), cy_c)], np.int32)], 255, cv2.LINE_AA)
    cv2.fillPoly(gm, [_star_points((int(92 * u), cy_c), 4.6 * u, 1.7 * u)], 0, cv2.LINE_AA)

    # moon phases: crescent, full moon with rays, crescent
    my = int(0.115 * h)
    mr = int(5.6 * u)
    cv2.circle(gm, (cx, my), mr, 255, -1, cv2.LINE_AA)
    for a_deg in range(-80, 81, 16):
        a = math.radians(a_deg)
        cv2.line(gm, (cx + int((mr + 1.2 * u) * math.sin(a)), my - int((mr + 1.2 * u) * math.cos(a))),
                 (cx + int((mr + (4.2 if a_deg % 32 == 0 else 2.8) * u) * math.sin(a)),
                  my - int((mr + (4.2 if a_deg % 32 == 0 else 2.8) * u) * math.cos(a))), 255, t1, cv2.LINE_AA)
    for dx, dy, dr in ((-1.8, -1.2, 1.0), (1.6, 0.8, 1.3), (-0.6, 2.0, 0.8), (2.2, -2.0, 0.7)):
        cv2.circle(gm, (cx + int(dx * u), my + int(dy * u)), max(1, int(dr * u)), 0, -1, cv2.LINE_AA)    # craters
    _crescent(gm, (cx - int(17 * u), my + int(1.2 * u)), int(5.2 * u), +1)
    _crescent(gm, (cx + int(17 * u), my + int(1.2 * u)), int(5.2 * u), -1)

    # title
    lines = list(title)
    sizes = [int(0.106 * w), int(0.054 * w), int(0.124 * w), int(0.124 * w)][: len(lines)] if len(lines) == 4 else [int(0.11 * w)] * len(lines)
    bases = [0.275, 0.335, 0.425, 0.515][: len(lines)] if len(lines) == 4 else [0.30 + 0.09 * i for i in range(len(lines))]
    for text, px, by in zip(lines, sizes, bases):
        while ts.width(text, "title", px) > 0.74 * pw and px > 12:
            px -= 2
        mask, base = ts.mask(text, "title", px)
        _paste_mask(gm, mask, int(cx - (mask.shape[1] - 8) / 2) - 4, int(by * h) - base)

    # vines up both sides and curls under the title
    ly0, ly1 = int(0.86 * h), int(0.55 * h)
    _vine(gm, (px0 + int(7 * u), ly0), (px0 + int(7 * u), ly1), 3.4 * u, 7, t1, 2.6 * u, +1)
    _vine(gm, (px1 - int(7 * u), ly0), (px1 - int(7 * u), ly1), 3.4 * u, 7, t1, 2.6 * u, -1)
    _vine(gm, (px0 + int(10 * u), int(0.20 * h)), (px0 + int(10 * u), int(0.36 * h)), 2.4 * u, 4, t1, 2.0 * u, +1)
    _vine(gm, (px1 - int(10 * u), int(0.20 * h)), (px1 - int(10 * u), int(0.36 * h)), 2.4 * u, 4, t1, 2.0 * u, -1)

    # compass star with rings, a line through it and little moons and sparkles
    cy = int(0.775 * h)
    cv2.circle(gm, (cx, cy), int(11 * u), 255, t1, cv2.LINE_AA)
    cv2.circle(gm, (cx, cy), int(8.4 * u), 255, t1, cv2.LINE_AA)
    cv2.polylines(gm, [_star_points((cx, cy), 9.6 * u, 2.6 * u)], True, 255, t2, cv2.LINE_AA)
    cv2.polylines(gm, [_star_points((cx, cy), 6.4 * u, 2.2 * u, rot=math.pi / 8)], True, 255, t1, cv2.LINE_AA)
    cv2.line(gm, (cx, cy - int(17 * u)), (cx, cy + int(17 * u)), 255, t1, cv2.LINE_AA)
    for dy in (-17, -13, 13, 17):
        cv2.circle(gm, (cx, cy + int(dy * u)), int(0.9 * u), 255, -1, cv2.LINE_AA)
    _crescent(gm, (cx - int(15 * u), cy), int(3.4 * u), +1)
    _crescent(gm, (cx + int(15 * u), cy), int(3.4 * u), -1)
    for dx, dy in ((-24, -9), (24, -9), (-22, 12), (22, 12)):
        cv2.fillPoly(gm, [_star_points((cx + int(dx * u), cy + int(dy * u)), 1.9 * u, 0.5 * u, 4)], 255, cv2.LINE_AA)

    # emboss: shadow under the gold, gold with a soft sheen and darker edges
    m = cv2.GaussianBlur(gm, (0, 0), 0.8).astype(np.float32) / 255.0
    shadow = cv2.GaussianBlur(np.roll(np.roll(gm, 2, axis=0), 2, axis=1), (0, 0), 2.0).astype(np.float32) / 255.0
    img = (img * (1 - 0.65 * shadow * (1 - m))[..., None]).astype(np.float32)
    sheen = np.clip(0.28 + 0.55 * (0.55 * _noise(h, w, 5, rng) + 0.45 * _noise(h, w, 2, rng)) + 0.18 * (1 - yy / h), 0, 1)[..., None]
    gold = np.array(AMBER_DEEP, np.float32) * (1 - sheen) + np.array(AMBER_LIGHT, np.float32) * sheen
    edge = np.clip((m - cv2.GaussianBlur(m, (0, 0), 1.3)) * 3.0, 0, 1)[..., None]
    gold = gold * (1 - 0.4 * edge)
    img = np.clip(img * (1 - m[..., None]) + gold * m[..., None], 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), LEATHER_LIGHT, 2, cv2.LINE_AA)
    return Sprite(img, rounded_mask(w, h, 14))
