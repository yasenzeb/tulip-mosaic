"""bouquet.py - offline renderer for a looping char-cell tulip bouquet.

Pure numpy + Pillow, written from scratch. Builds a small 3D model of a
bouquet (kraft paper cone, stems, leaves, 11 tulips, ribbon bow), orbits a
camera slowly and rasterises the scene into a grid of coloured cells that
mimic the reference look (dark outline per cell, warm key light, #050505).

    python3 bouquet.py --out frames --w 720 --h 1280 --fps 30 --secs 12

Every motion in the scene is periodic over the loop length, and the last
rendered frame is frame N-1 of N so frame 0 follows it seamlessly.
"""

import argparse
import math
import os

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- palette
PINK_L = (246, 112, 146)
PINK_D = (206, 30, 86)
PAPER = (244, 226, 170)
RIBBON = (252, 176, 190)
GREEN = (112, 150, 70)
LEAF_C = (124, 160, 76)
WARM = (255, 176, 104)
BG = np.array([5.0, 5.0, 5.0])

KEY = np.array([-0.52, 0.72, 0.46])
KEY /= np.linalg.norm(KEY)
FILL = np.array([0.62, 0.10, 0.62])
FILL /= np.linalg.norm(FILL)


def norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def lit(base, n, boost=1.0):
    d = np.clip(n @ KEY, 0.0, None)
    d2 = np.clip(n @ FILL, 0.0, None)
    k = (0.42 + 0.68 * d + 0.18 * d2) * boost
    out = base * k[..., None] + np.array(WARM) * (0.09 * d)[..., None]
    return np.clip(out, 0, 255)


class Cloud:
    """Accumulates points, per-point colour and per-point build time."""

    def __init__(self):
        self.p = []
        self.c = []
        self.t = []

    def add(self, xyz, rgb, t):
        self.p.append(np.asarray(xyz, dtype=np.float32).reshape(-1, 3))
        self.c.append(np.asarray(rgb, dtype=np.float32).reshape(-1, 3))
        tt = np.asarray(t, dtype=np.float32).ravel()
        if tt.size == 1:
            tt = np.full(len(self.p[-1]), float(tt[0]), dtype=np.float32)
        self.t.append(tt)

    def arrays(self):
        return (np.concatenate(self.p), np.concatenate(self.c),
                np.concatenate(self.t))


# ------------------------------------------------------------------ model
def add_cone(cl, rng):
    H = 1.10
    th = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    ty = np.linspace(0.012, 1.0, 240)
    T, TH = np.meshgrid(ty, th, indexing="ij")
    y = T * H
    r = 0.50 * np.power(T, 0.62)
    keep = y <= (H - 0.09 * np.sin(TH))
    X = (r * np.cos(TH))[keep]
    Z = (r * np.sin(TH) * 0.64)[keep]
    Y = y[keep]
    n = norm(np.stack([(np.cos(TH) * 0.92)[keep],
                       np.full(X.shape, -0.12),
                       (np.sin(TH) * 0.64 + 0.42)[keep]], -1))
    crease = (0.90 + 0.10 * np.cos(5 * TH + 0.6))[keep]
    base = np.stack([PAPER[0] * crease, PAPER[1] * crease,
                     PAPER[2] * crease * 0.97], -1)
    cl.add(np.stack([X, Y, Z], -1), lit(base, n, 0.92), 0.06 + 0.30 * (Y / H))


def head_points(cx, cy, cz, scale, openness, rng):
    pts, cols = [], []
    for k in range(6):
        a = k * math.pi / 3.0 + 0.13
        u = np.linspace(0.02, 1.0, 44)
        v = np.linspace(-1.0, 1.0, 25)
        U, V = np.meshgrid(u, v, indexing="ij")
        w = 0.105 * np.power(np.sin(np.pi * np.clip(U, 0, 1) ** 0.80), 0.55)
        rad = 0.050 + 0.135 * np.power(U, 1.30) * openness
        yv = -0.10 + 0.42 * U - 0.05 * U * U
        dx, dz = math.cos(a), math.sin(a)
        sx, sz = -math.sin(a), math.cos(a)
        X = cx + scale * (dx * rad + sx * V * w)
        Y = cy + scale * yv
        Z = cz + scale * (dz * rad + sz * V * w)
        n = norm(np.stack([dx * 0.62 + sx * V * 0.45,
                           np.full(U.shape, 0.58),
                           dz * 0.62 + sz * V * 0.45], -1))
        mix = np.power(U, 0.55)[..., None]
        base = (np.array(PINK_D) * (1 - mix) + np.array(PINK_L) * mix)
        edge = (0.80 + 0.20 * np.power(1 - np.abs(V), 0.55))[..., None]
        rgb = lit(base * edge, n, 1.10)
        pts.append(np.stack([X, Y, Z], -1))
        cols.append(rgb)
    return np.concatenate([p.reshape(-1, 3) for p in pts]), \
        np.concatenate([c.reshape(-1, 3) for c in cols])


def add_flowers(cl, rng):
    rows = [(4, 2.02, 0.32, -0.22, 0.64), (4, 1.74, 0.42, 0.00, 0.68),
            (3, 1.46, 0.24, 0.22, 0.72)]
    heads = []
    for n, y, spread, z, sc in rows:
        for k in range(n):
            f = 0.0 if n == 1 else (k / (n - 1)) * 2 - 1
            heads.append((f * spread + rng.uniform(-0.03, 0.03),
                          y + rng.uniform(-0.04, 0.04), z, sc))
    # stems first (they sit behind the blooms)
    for i, (hx, hy, hz, sc) in enumerate(heads):
        u = np.linspace(0, 1, 130)
        x0, y0, z0 = 0.0, 0.60, 0.06
        x1, y1, z1 = hx * 0.82, hy - 0.20, hz * 0.55
        px = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * (x0 * 0.45 + x1 * 0.55) + u ** 2 * x1
        py = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * ((y0 + y1) * 0.5) + u ** 2 * y1
        pz = (1 - u) ** 2 * z0 + 2 * (1 - u) * u * ((z0 + z1) * 0.5) + u ** 2 * z1
        ph = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        X = px[:, None] + 0.024 * np.cos(ph)[None, :]
        Z = pz[:, None] + 0.020 * np.sin(ph)[None, :]
        Y = np.repeat(py[:, None], 20, axis=1)
        n = norm(np.stack([np.cos(ph)[None, :] * np.ones_like(X),
                           np.full_like(X, 0.12),
                           np.sin(ph)[None, :] * np.ones_like(X)], -1))
        base = np.array(GREEN) * (0.80 + 0.30 * u)[:, None, None]
        cl.add(np.stack([X, Y, Z], -1), lit(base, n, 0.95),
               0.34 + 0.30 * u[0] + 0.02 * i)
    # leaves
    for i, (bx, by, ang, ln) in enumerate([(-0.26, 1.28, -0.36, 0.44),
                                           (0.28, 1.24, 0.38, 0.46),
                                           (-0.42, 1.14, 0.26, 0.40),
                                           (0.40, 1.10, -0.30, 0.38)]):
        u = np.linspace(0, 1, 64)
        v = np.linspace(-1, 1, 26)
        U, V = np.meshgrid(u, v, indexing="ij")
        wid = 0.085 * np.power(np.sin(np.pi * np.clip(U * 0.94 + 0.03, 0, 1)), 0.55)
        X = bx + math.sin(ang) * ln * U + math.cos(ang) * V * wid
        Y = by + math.cos(ang) * 0.92 * ln * U - math.sin(ang) * V * wid - 0.10 * U * U
        Z = (0.28 if i % 2 else -0.28) + 0.05 * V
        n = norm(np.stack([V * 0.55, np.full_like(U, 0.55),
                           np.full_like(U, 0.75 if i % 2 else -0.75)], -1))
        rib = 1 - 0.22 * np.abs(V)
        base = np.array(LEAF_C)[None, None, :] * rib[..., None]
        cl.add(np.stack([X, Y, Z], -1), lit(base, n), 0.55 + 0.30 * U)
    # blooms
    for i, (hx, hy, hz, sc) in enumerate(heads):
        p, c = head_points(hx, hy, hz, sc, 1.0, rng)
        cl.add(p, c, 0.55 + 0.03 * i)


def add_ribbon(cl):
    BY, BH = 0.845, 0.075
    th = np.linspace(0, 2 * np.pi, 340, endpoint=False)
    for i in range(10):
        y = BY + BH * i / 9
        r = 0.50 * math.pow(max(y, 1e-3) / 1.10, 0.62) * 1.06 + 0.014
        X = r * np.cos(th)
        Z = r * np.sin(th) * 0.64
        Y = np.full_like(X, y)
        n = norm(np.stack([np.cos(th) * 0.9, np.full_like(th, -0.1),
                           np.sin(th) * 0.64 + 0.42], -1))
        shade = 0.86 + 0.18 * np.cos(th - 0.9)
        base = np.array(RIBBON)[None, :] * shade[:, None]
        cl.add(np.stack([X, Y, Z], -1), lit(base, n), 0.12 + 0.04 * i)

    # bow: two loops, a knot and two tails, all in a plane in front of the cone
    bz, by = 0.335, 0.885
    u = np.linspace(-1, 1, 90)
    U, V = np.meshgrid(u, u, indexing="ij")
    inside = U * U + V * V <= 1.0
    for s in (-1, 1):
        tilt = s * 0.30
        ex = U * 0.144
        ey = V * 0.100
        X = s * 0.128 + ex * math.cos(tilt) - ey * math.sin(tilt)
        Y = by + ex * math.sin(tilt) + ey * math.cos(tilt)
        rr = np.sqrt(U * U + V * V)
        sh = (0.92 + 0.20 * np.clip((U * s + 1) * 0.5, 0, 1)) * (0.70 + 0.34 * np.power(np.clip(1 - rr, 0, None), 0.7))
        n = np.stack([np.full(U.shape, 0.16), np.full(U.shape, 0.18),
                      np.full(U.shape, 0.97)], -1)
        base = np.array(RIBBON)[None, None, :] * sh[..., None] * 1.06
        cl.add(np.stack([X[inside], Y[inside], np.full(inside.sum(), bz)], -1),
               lit(base[inside], n[inside]), 0.10)
    knot = U * U + V * V <= 1.0
    cl.add(np.stack([U[knot] * 0.050, by + 0.01 + V[knot] * 0.044,
                     np.full(knot.sum(), bz + 0.05)], -1),
           lit(np.array(RIBBON)[None, :] * 1.14,
               norm(np.stack([U[knot] * 0.2, V[knot] * 0.2,
                              np.full(knot.sum(), 0.95)], -1))), 0.10)
    for s in (-1, 1):
        uu = np.linspace(0, 1, 70)
        vv = np.linspace(-1, 1, 26)
        UU, VV = np.meshgrid(uu, vv, indexing="ij")
        wid = 0.042 * (1 - 0.45 * UU)
        X = s * (0.03 + 0.10 * UU) + VV * wid
        Y = by - 0.05 - 0.26 * UU
        sh = 0.95 + 0.22 * (1 - np.abs(VV))
        n = norm(np.stack([np.full(UU.shape, 0.2), np.full(UU.shape, -0.2),
                           np.full(UU.shape, 0.95)], -1))
        cl.add(np.stack([X, Y, np.full(X.shape, bz - 0.01)], -1),
               lit(np.array(RIBBON)[None, None, :] * sh[..., None], n), 0.14)


def build(rng):
    cl = Cloud()
    add_cone(cl, rng)
    add_flowers(cl, rng)
    add_ribbon(cl)
    return cl.arrays()


# --------------------------------------------------------------- renderer
def render(w, h, cell, frames, fps, secs, outdir):
    rng = np.random.default_rng(7)
    P, C, _T = build(rng)

    gw, gh = w // cell, h // cell
    focal = 0.68 * h
    dist = 6.0
    ty = 1.12
    cx0, cy0 = gw * 0.5, gh * 0.485

    # warm background glow, computed once
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    gl = np.exp(-(((gx - w * 0.30) / (w * 0.85)) ** 2 +
                  ((gy - h * 0.26) / (h * 0.70)) ** 2))
    bg = np.clip(BG[None, None, :] + np.array(WARM)[None, None, :] * (gl[..., None] * 0.085), 0, 255)

    n_pet = 26
    pet_rng = np.random.default_rng(11)
    pet_x = pet_rng.uniform(-1.5, 1.5, n_pet)
    pet_z = pet_rng.uniform(-1.0, 1.0, n_pet)
    pet_ph = pet_rng.uniform(0, 2 * np.pi, n_pet)
    pet_sp = pet_rng.uniform(0.6, 1.0, n_pet)
    pet_k = pet_rng.integers(1, 3, n_pet).astype(np.float32)
    pet_deep = pet_rng.random(n_pet) < 0.35
    pet_col = np.where(pet_deep[:, None], np.array(PINK_D)[None, :],
                       np.array(PINK_L)[None, :]).astype(np.float32)

    os.makedirs(outdir, exist_ok=True)
    T = float(secs)

    for fi in range(frames):
        t = fi / frames * T
        ph = 2 * np.pi * t / T
        yaw = 0.26 * math.sin(ph)
        pitch = 0.05 * math.sin(ph * 2 + 0.6)
        zoom = 1.0 + 0.03 * math.sin(ph * 2 + 2.0)

        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # world -> camera
        x = P[:, 0]
        y = P[:, 1] - ty
        z = P[:, 2]
        xr = x * cy_ + z * sy_
        zr = -x * sy_ + z * cy_
        yr = y * cp - zr * sp
        zc = dist - (y * sp + zr * cp)
        ok = zc > 0.45

        # falling petals + dust
        fall_span = 3.4
        py = ((pet_x * 0 + 2.6) - (t / T) * pet_k * fall_span) % fall_span - 0.2
        px = pet_x + 0.30 * np.sin(ph * pet_sp * 2 + pet_ph)
        pz = pet_z + 0.16 * np.cos(ph * pet_sp * 2 + pet_ph)
        qu, qv = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 3), indexing="ij")
        qu = qu.ravel() * 0.045
        qv = qv.ravel() * 0.030
        PX = (px[:, None] + qu[None, :]).ravel()
        PY = (py[:, None] + qv[None, :]).ravel()
        PZ = np.repeat(pz, qu.size)
        PC = np.repeat(pet_col, qu.size, axis=0)
        pcx = PX * cy_ + PZ * sy_
        pcz = -PX * sy_ + PZ * cy_
        pcy = (PY - ty) * cp - pcz * sp
        pzc = dist - ((PY - ty) * sp + pcz * cp)

        X = np.concatenate([xr[ok], pcx])
        Y = np.concatenate([yr[ok], pcy])
        Z = np.concatenate([zc[ok], pzc])
        COL = np.concatenate([C[ok], PC])

        iz = focal * zoom / Z
        sx = cx0 + X * iz
        sy = cy0 - Y * iz
        col_i = sx.astype(np.int32)
        row_i = sy.astype(np.int32)
        inside = (col_i >= 0) & (col_i < gw) & (row_i >= 0) & (row_i < gh)
        idx = (row_i[inside] * gw + col_i[inside])
        zz = Z[inside]
        cc = COL[inside]

        grid = np.zeros((gw * gh, 3), dtype=np.float32)
        filled = np.zeros(gw * gh, dtype=bool)
        order = np.argsort(-zz)
        grid[idx[order]] = cc[order]
        filled[idx] = True

        # plug isolated single-cell holes so surfaces stay solid
        g3 = grid.reshape(gh, gw, 3)
        f2 = filled.reshape(gh, gw)
        padc = np.pad(g3, ((1, 1), (1, 1), (0, 0)))
        padf = np.pad(f2, 1, constant_values=False)
        acc = np.zeros_like(g3)
        cnt = np.zeros((gh, gw), dtype=np.float32)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                acc += padc[dy:dy + gh, dx:dx + gw]
                cnt += padf[dy:dy + gh, dx:dx + gw]
        hole = (~f2) & (cnt >= 4)
        g3[hole] = acc[hole] / cnt[hole][:, None]
        f2[hole] = True

        # background where nothing was drawn
        small_bg = bg[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell, 3).mean(axis=(1, 3))
        grid[~filled] = small_bg.reshape(-1, 3)[~filled]
        img = grid.reshape(gh, gw, 3)

        big = np.repeat(np.repeat(img, cell, axis=0), cell, axis=1)
        big[::cell, :, :] *= 0.58
        big[:, ::cell, :] *= 0.58
        if big.shape[0] < h:
            big = np.concatenate([big, np.repeat(big[-1:, :, :], h - big.shape[0], axis=0)], axis=0)
        else:
            big = big[:h]
        if big.shape[1] < w:
            big = np.concatenate([big, np.repeat(big[:, -1:, :], w - big.shape[1], axis=1)], axis=1)
        else:
            big = big[:, :w]
        big = np.clip(big, 0, 255).astype(np.uint8)
        Image.fromarray(big, "RGB").save(os.path.join(outdir, "f%04d.png" % fi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frames")
    ap.add_argument("--w", type=int, default=720)
    ap.add_argument("--h", type=int, default=1280)
    ap.add_argument("--cell", type=int, default=3)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--secs", type=float, default=12.0)
    a = ap.parse_args()
    frames = int(a.fps * a.secs)
    render(a.w, a.h, a.cell, frames, a.fps, a.secs, a.out)


if __name__ == "__main__":
    main()
