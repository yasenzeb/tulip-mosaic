"""heart.py - third scene: a plump 3D heart whose surface is made of the words
"I love you" in many languages, drawn in pink cells.

Pure numpy + Pillow, built from scratch.
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import bouquet as B

PINK_HI = (247, 136, 190)
PINK_LO = (150, 22, 88)

LINES = ["I love you", "أحبك", "Je t'aime", "Te amo", "Ich liebe dich",
         "Ti amo", "Eu te amo", "愛してる", "사랑해", "Σ' αγαπώ",
         "Ik hou van je", "Kocham cię", "Miluji tě", "Volim te",
         "Seni seviyorum", "Rakastan sinua", "Jag älskar dig", "我爱你",
         "أحبك يا ياسين", "T'estimo"]

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _font(px):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                pass
    return ImageFont.load_default()


def text_texture(size=600, px=21):
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    f = _font(px)
    y = -2
    i = 0
    while y < size:
        a = LINES[i % len(LINES)]
        b = LINES[(i + 7) % len(LINES)]
        d.text((3, y), a + "   " + b, fill=255, font=f)
        y += px + 7
        i += 1
    t = np.asarray(img, dtype=np.float32) / 255.0
    # slight horizontal skew so the text does not look like ruled lines
    return np.clip(t, 0.0, 1.0)


def build(rng):
    n = 200
    xs = np.linspace(-1.35, 1.35, n)
    ys = np.linspace(-1.30, 1.30, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    F = (X * X + Y * Y - 1.0) ** 3 - X * X * Y ** 3
    inside = F <= 0.0
    depth = np.sqrt(np.clip(-F, 0.0, None))
    depth = depth / max(depth.max(), 1e-6)

    dx = xs[1] - xs[0]
    gy, gx = np.gradient(F, dx)
    tex = text_texture()

    S = 0.62
    H = 0.40
    Y0 = 1.10
    tw = tex.shape[1]
    ui = np.clip(((X + 1.35) / 2.70 * (tw - 1)).astype(np.int32), 0, tw - 1)
    vi = np.clip(((Y + 1.30) / 2.60 * (tw - 1)).astype(np.int32), 0, tw - 1)
    tmask = tex[vi, ui]

    pts, cols = [], []
    for sign, shade, zbias in ((1.0, 1.0, 0.0), (-1.0, 0.52, -0.02)):
        z = sign * (H * np.power(depth, 0.55) + 0.015)
        Px = (X * S)[inside]
        Py = (Y * S + Y0)[inside]
        Pz = (z * S)[inside]
        nx = (-gx * 0.55 * sign)[inside]
        ny = (-gy * 0.55 * sign)[inside]
        nz = np.full(nx.shape, sign)
        nn = B.norm(np.stack([nx, ny, nz], -1))
        bright = (0.28 + 0.72 * tmask[inside])[..., None]
        base = (np.array(PINK_LO)[None, :] * (1 - bright)
                + np.array(PINK_HI)[None, :] * bright)
        # rim cells a touch brighter so the silhouette reads
        rim = (1.0 - depth[inside]) ** 3
        base = base * (1.0 + 0.55 * rim[:, None] * (1.0 if sign > 0 else 0.4))
        c = B.lit(base * shade, nn, 1.06)
        pts.append(np.stack([Px, Py, Pz], -1))
        cols.append(c)
    P = np.concatenate(pts).astype(np.float32)
    C = np.concatenate(cols).astype(np.float32)
    T = np.full(len(P), 0.6, dtype=np.float32)
    return P, C, T
