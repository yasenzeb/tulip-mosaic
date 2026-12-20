"""show.py - renders one seamless loop that carries three scenes:
a tulip bouquet, a lily/rose bouquet, and a heart made of "I love you" text.

    python3 show.py --out frames --w 720 --h 1280 --fps 30 --secs 36

Each scene turns at its own 12 s period and the timeline closes on itself
(9 s tulip, dissolve, 9 s lilies, dissolve, 11 s heart, dissolve back), so the
last frame flows into the first with no cut.
"""

import argparse
import math
import os

import numpy as np
from PIL import Image

import bouquet as B
import heart as H
import lily as L

WARM = np.array([255.0, 176.0, 104.0])
LAV = np.array([168.0, 140.0, 240.0])
MAG = np.array([255.0, 120.0, 190.0])

SCENES = [
    ("tulip", B.build, WARM, 0.085),
    ("lily", L.build, LAV, 0.070),
    ("heart", H.build, MAG, 0.090),
]

PERIOD = 12.0


def weights(t, total):
    """Blend weights for the three scenes at time t (period `total`)."""
    t = t % total
    w = [0.0, 0.0, 0.0]
    if t < 9.0:
        w[0] = 1.0
    elif t < 11.0:
        k = (t - 9.0) / 2.0
        w[0], w[1] = 1.0 - k, k
    elif t < 20.0:
        w[1] = 1.0
    elif t < 22.0:
        k = (t - 20.0) / 2.0
        w[1], w[2] = 1.0 - k, k
    elif t < 33.0:
        w[2] = 1.0
    elif t < 35.0:
        k = (t - 33.0) / 2.0
        w[2], w[0] = 1.0 - k, k
    else:
        w[0] = 1.0
    return w


def petals(rng, n, cols, t, span=3.4, spread=1.5):
    xs = rng.uniform(-spread, spread, n)
    zs = rng.uniform(-1.0, 1.0, n)
    phs = rng.uniform(0, 2 * np.pi, n)
    sps = rng.uniform(0.6, 1.0, n)
    ks = rng.integers(1, 3, n).astype(np.float32)
    idx = rng.integers(0, len(cols), n)
    col = np.array(cols, dtype=np.float32)[idx]
    ph = 2 * np.pi * (t % PERIOD) / PERIOD
    py = (2.6 - (t / PERIOD) * ks * span) % span - 0.2
    px = xs + 0.30 * np.sin(ph * sps * 2 + phs)
    pz = zs + 0.16 * np.cos(ph * sps * 2 + phs)
    qu, qv = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 3), indexing="ij")
    qu = qu.ravel() * 0.045
    qv = qv.ravel() * 0.030
    P = np.stack([(px[:, None] + qu[None, :]).ravel(),
                  (py[:, None] + qv[None, :]).ravel(),
                  np.repeat(pz, qu.size)], -1).astype(np.float32)
    C = np.repeat(col, qu.size, axis=0)
    return P, C


def sparkles(rng, n, t):
    xs = rng.uniform(-0.95, 0.95, n)
    ys = rng.uniform(0.35, 2.15, n)
    zs = rng.uniform(-0.55, 0.55, n)
    phs = rng.uniform(0, 1, n)
    sps = rng.integers(2, 5, n).astype(np.float32)
    ph = (t % PERIOD) / PERIOD
    b = np.clip(np.sin(2 * np.pi * (ph * sps + phs)), 0, None) ** 9
    keep = b > 0.06
    if not keep.any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32) * 0.026
    P = (np.stack([xs[keep], ys[keep], zs[keep]], -1)[:, None, :] + q[None, :, :]).reshape(-1, 3)
    bright = b[keep][:, None]
    col = (np.array([[255, 236, 246]], np.float32) * 0.75
           + np.array([[255, 150, 200]], np.float32) * 0.25)
    C = np.repeat(col * (0.55 + 0.45 * bright), q.shape[0], axis=0)
    return P.astype(np.float32), C.astype(np.float32)


def project(P, C, yaw, pitch, zoom, gw, gh, focal, dist, ty, cx0, cy0):
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = P[:, 0]
    y = P[:, 1] - ty
    z = P[:, 2]
    xr = x * cy_ + z * sy_
    zr = -x * sy_ + z * cy_
    yr = y * cp - zr * sp
    zc = dist - (y * sp + zr * cp)
    ok = zc > 0.45
    X, Y, Z, COL = xr[ok], yr[ok], zc[ok], C[ok]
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
    return grid, filled


def render(w, h, cell, frames, fps, secs, outdir, only=None):
    rng = np.random.default_rng(7)
    built = []
    for name, fn, glow, gamp in SCENES:
        if only and name != only:
            built.append(None)
            continue
        built.append((fn(np.random.default_rng(abs(hash(name)) % 9999)), glow, gamp))

    gw, gh = w // cell, h // cell
    focal = 0.68 * h
    dist = 6.0
    ty = 1.12
    cx0, cy0 = gw * 0.5, gh * 0.485

    gx = np.arange(gw, dtype=np.float32)
    gy = np.arange(gh, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy)
    gl = np.exp(-(((GX - gw * 0.30) / (gw * 0.85)) ** 2 +
                  ((GY - gh * 0.26) / (gh * 0.70)) ** 2))

    prng = np.random.default_rng(11)
    pet_tulip = (prng, 26, [(246, 112, 146), (206, 30, 86)])
    prng2 = np.random.default_rng(23)
    pet_lily = (prng2, 18, [(247, 232, 208), (242, 156, 184)])
    prng3 = np.random.default_rng(31)
    spark = prng3

    dissolve = np.random.default_rng(5).random((gh, gw)).astype(np.float32)

    os.makedirs(outdir, exist_ok=True)
    total = float(secs)
    for fi in range(frames):
        t = fi / frames * total
        ph = 2 * np.pi * (t % PERIOD) / PERIOD
        yaw = 0.26 * math.sin(ph)
        pitch = 0.05 * math.sin(ph * 2 + 0.6)
        zoom = 1.0 + 0.03 * math.sin(ph * 2 + 2.0)

        wt = weights(t, total)
        if only:
            wt = [1.0 if (built[i] and SCENES[i][0] == only) else 0.0 for i in range(3)]

        acc_g = acc_f = None
        acc_w = 0.0
        bg = np.zeros((gh, gw, 3), dtype=np.float32)
        for i, item in enumerate(built):
            if item is None or wt[i] <= 0.0:
                continue
            (P, C, _T), glow, gamp = item
            if i == 0:
                Pp, Cp = petals(pet_tulip[0], pet_tulip[1], pet_tulip[2], t)
            elif i == 1:
                Pp, Cp = petals(pet_lily[0], pet_lily[1], pet_lily[2], t, span=3.9, spread=1.35)
            else:
                Pp, Cp = sparkles(spark, 60, t)
            if len(Pp):
                P2 = np.concatenate([P, Pp])
                C2 = np.concatenate([C, Cp])
            else:
                P2, C2 = P, C
            g, f = project(P2, C2, yaw, pitch, zoom, gw, gh, focal, dist, ty, cx0, cy0)
            bg += wt[i] * (np.array([5.0, 5.0, 5.0])[None, None, :]
                           + glow[None, None, :] * (gl[..., None] * gamp))
            if acc_g is None:
                acc_g, acc_f, acc_w = g, f, wt[i]
            else:
                thr = wt[i] / (acc_w + wt[i])
                take = (f & acc_f & (dissolve.reshape(-1) < thr)) | (f & ~acc_f)
                acc_g = np.where(take[:, None], g, acc_g)
                acc_f = acc_f | f
                acc_w += wt[i]
        if acc_g is None:
            continue
        bg = bg / max(acc_w, 1e-6)

        grid = np.where(acc_f[:, None], acc_g, bg.reshape(-1, 3))

        g3 = grid.reshape(gh, gw, 3)
        f2 = acc_f.reshape(gh, gw)
        padc = np.pad(g3, ((1, 1), (1, 1), (0, 0)))
        padf = np.pad(f2, 1, constant_values=False)
        accum = np.zeros_like(g3)
        cnt = np.zeros((gh, gw), dtype=np.float32)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                accum += padc[dy:dy + gh, dx:dx + gw]
                cnt += padf[dy:dy + gh, dx:dx + gw]
        hole = (~f2) & (cnt >= 5)
        g3[hole] = accum[hole] / cnt[hole][:, None]

        big = np.repeat(np.repeat(g3, cell, axis=0), cell, axis=1)
        big[::cell, :, :] *= 0.60
        big[:, ::cell, :] *= 0.60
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
    ap.add_argument("--secs", type=float, default=36.0)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    frames = int(a.fps * a.secs)
    render(a.w, a.h, a.cell, frames, a.fps, a.secs, a.out, a.only)


if __name__ == "__main__":
    main()
