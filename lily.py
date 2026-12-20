"""lily.py - second scene: cream roses + white lilies in a mauve wrap.

Same char-cell mosaic look as bouquet.py, built from scratch with numpy.
"""

import math

import numpy as np

import bouquet as B

MAUVE = (178, 148, 172)
RIBBON_W = (250, 246, 240)
CREAM = (248, 232, 205)
CREAM_D = (238, 208, 180)
ROSE_IN = (232, 172, 150)
WHITE = (250, 249, 246)
LILY_P = (238, 140, 172)
STAMEN = (236, 196, 96)
GREEN_D = (96, 132, 62)


def petal(cx, cy, cz, ang, rad0, rad1, width, rise, droop, col0, col1, cup=0.0):
    """A curved petal sheet pointing along `ang`."""
    u = np.linspace(0.0, 1.0, 30)
    v = np.linspace(-1.0, 1.0, 17)
    U, V = np.meshgrid(u, v, indexing="ij")
    wid = width * np.power(np.sin(np.pi * np.clip(U * 0.94 + 0.03, 0, 1)), 0.55)
    rad = rad0 + (rad1 - rad0) * U
    yv = rise * U - droop * U * U
    dx, dz = math.cos(ang), math.sin(ang)
    sx, sz = -math.sin(ang), math.cos(ang)
    X = cx + dx * rad + sx * V * wid
    Y = cy + yv + cup * V * V * wid
    Z = cz + dz * rad + sz * V * wid
    n = B.norm(np.stack([dx * 0.50 + sx * V * 0.42,
                         np.full(U.shape, 0.78),
                         dz * 0.50 + sz * V * 0.42], -1))
    mix = np.power(U, 0.75)[..., None]
    base = np.array(col0)[None, None, :] * (1 - mix) + np.array(col1)[None, None, :] * mix
    edge = (0.84 + 0.16 * np.power(1 - np.abs(V), 0.6))[..., None]
    return np.stack([X, Y, Z], -1), B.lit(base * edge, n, 1.05)


def rose(cl, cx, cy, cz, R, rot, c_lo=CREAM_D, c_hi=CREAM):
    """A rose as a tight cup of cream petals over a darker core."""
    keep = (B.PINK_D, B.PINK_L)
    B.PINK_D, B.PINK_L = c_lo, c_hi
    try:
        for sc, op, dz in ((R * 2.60, 0.92, 0.0), (R * 1.70, 0.52, 0.07)):
            p, c = B.head_points(cx, cy + 0.02, cz + dz, sc, op, np.random.default_rng(int(rot * 97) + 3))
            cl.add(p, c, 0.56)
        # darker core so the middle reads as depth
        p, c = B.head_points(cx, cy - 0.02, cz - 0.02, R * 1.0, 0.30,
                             np.random.default_rng(int(rot * 31) + 7))
        cl.add(p, c * 0.82, 0.57)
    finally:
        B.PINK_D, B.PINK_L = keep


def lily(cl, cx, cy, cz, sc, rot):
    """Six petals opening into a funnel, stamens inside."""
    for k in range(6):
        a = rot + k * math.pi / 3.0
        u = np.linspace(0.0, 1.0, 34)
        v = np.linspace(-1.0, 1.0, 19)
        U, V = np.meshgrid(u, v, indexing="ij")
        wid = 0.090 * sc * np.power(np.sin(np.pi * np.clip(U * 0.94 + 0.03, 0, 1)), 0.42)
        rad = (0.05 + 0.34 * np.power(U, 1.75)) * sc
        yv = 0.42 * np.power(U, 0.85) * sc
        dx, dz = math.cos(a), math.sin(a)
        sx, sz = -math.sin(a), math.cos(a)
        X = cx + dx * rad + sx * V * wid
        Y = cy + yv + 0.05 * sc * V * V * U
        Z = cz + dz * rad + sz * V * wid
        n = B.norm(np.stack([dx * 0.30 + sx * V * 0.55,
                             np.full(U.shape, 0.86),
                             dz * 0.30 + sz * V * 0.55], -1))
        mix = np.power(U, 1.9)[..., None]
        base = np.array(WHITE)[None, None, :] * (1 - mix) + np.array(LILY_P)[None, None, :] * mix
        rib = (1.0 - 0.08 * np.exp(-((V / 0.20) ** 2)))[..., None]
        cl.add(np.stack([X, Y, Z], -1), B.lit(base * rib, n, 1.06), 0.58)
    for k in range(4):
        a = rot + k * math.pi / 2.0 + 0.6
        u = np.linspace(0, 1, 34)
        X = cx + 0.024 * sc * u * math.cos(a)
        Y = cy + 0.06 * sc + 0.22 * sc * u
        Z = cz + 0.020 * sc * u * math.sin(a)
        ph = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        XX = X[:, None] + 0.007 * sc * np.cos(ph)[None, :]
        ZZ = Z[:, None] + 0.007 * sc * np.sin(ph)[None, :]
        YY = np.repeat(Y[:, None], 8, axis=1)
        col = np.tile(np.array(STAMEN, dtype=np.float32), (XX.size, 1))
        nn = np.tile(np.array([[0.2, 0.85, 0.3]], np.float32), (XX.size, 1))
        cl.add(np.stack([XX, YY, ZZ], -1), B.lit(col, nn), 0.62)


def build(rng):
    keep = (B.PAPER, B.RIBBON)
    B.PAPER = MAUVE
    cl = B.Cloud()
    try:
        B.add_cone(cl, rng)
    finally:
        B.PAPER, B.RIBBON = keep

    roses = [(-0.26, 1.64, 0.24, 0.95, 0.0), (0.18, 1.76, 0.18, 0.92, 0.9),
             (-0.02, 1.42, 0.32, 0.90, 1.7), (0.38, 1.50, 0.12, 0.80, 2.4),
             (-0.36, 1.36, 0.20, 0.76, 3.1), (-0.12, 1.86, 0.16, 0.80, 3.7),
             (0.10, 1.58, 0.30, 0.74, 4.2), (0.32, 1.72, 0.24, 0.70, 4.9)]
    lilies = [(-0.08, 1.98, 0.02, 0.62, 0.3), (0.28, 1.92, 0.06, 0.56, 1.2)]

    # stems
    heads = [(a, b, c, d) for a, b, c, d, e in roses] + \
            [(a, b, c, d) for a, b, c, d, e in lilies]
    for i, (hx, hy, hz, sc) in enumerate(heads):
        u = np.linspace(0, 1, 120)
        x0, y0, z0 = 0.0, 0.58, 0.05
        x1, y1, z1 = hx * 0.80, hy - 0.20, hz * 0.55
        px = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * (x0 * 0.45 + x1 * 0.55) + u ** 2 * x1
        py = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * ((y0 + y1) * 0.5) + u ** 2 * y1
        pz = (1 - u) ** 2 * z0 + 2 * (1 - u) * u * ((z0 + z1) * 0.5) + u ** 2 * z1
        ph = np.linspace(0, 2 * np.pi, 18, endpoint=False)
        X = px[:, None] + 0.022 * np.cos(ph)[None, :]
        Z = pz[:, None] + 0.018 * np.sin(ph)[None, :]
        Y = np.repeat(py[:, None], 18, axis=1)
        n = B.norm(np.stack([np.cos(ph)[None, :] * np.ones_like(X),
                             np.full_like(X, 0.12),
                             np.sin(ph)[None, :] * np.ones_like(X)], -1))
        base = np.array(GREEN_D) * (0.82 + 0.28 * u)[:, None, None]
        cl.add(np.stack([X, Y, Z], -1), B.lit(base, n, 0.95), 0.34 + 0.02 * i)

    # leaves
    for i, (bx, by, ang, ln) in enumerate([(-0.24, 1.30, -0.34, 0.42),
                                           (0.26, 1.26, 0.36, 0.44),
                                           (-0.40, 1.16, 0.24, 0.38),
                                           (0.38, 1.12, -0.28, 0.36)]):
        u = np.linspace(0, 1, 56)
        v = np.linspace(-1, 1, 24)
        U, V = np.meshgrid(u, v, indexing="ij")
        wid = 0.080 * np.power(np.sin(np.pi * np.clip(U * 0.94 + 0.03, 0, 1)), 0.55)
        X = bx + math.sin(ang) * ln * U + math.cos(ang) * V * wid
        Y = by + math.cos(ang) * 0.92 * ln * U - math.sin(ang) * V * wid - 0.10 * U * U
        Z = (0.26 if i % 2 else -0.26) + 0.05 * V
        n = B.norm(np.stack([V * 0.55, np.full_like(U, 0.55),
                             np.full_like(U, 0.75 if i % 2 else -0.75)], -1))
        rib = 1 - 0.22 * np.abs(V)
        base = np.array(B.LEAF_C)[None, None, :] * rib[..., None]
        cl.add(np.stack([X, Y, Z], -1), B.lit(base, n), 0.55 + 0.30 * U)

    for i, (hx, hy, hz, sc, rot) in enumerate(roses):
        if i < 2:
            rose(cl, hx, hy, hz, 0.34 * sc, rot)
        else:
            rose(cl, hx, hy, hz, 0.30 * sc, rot,
                 c_lo=(226, 150, 168), c_hi=(246, 196, 210))
    for (hx, hy, hz, sc, rot) in lilies:
        lily(cl, hx, hy, hz, sc, rot)

    B.RIBBON = RIBBON_W
    try:
        B.add_ribbon(cl)
    finally:
        B.PAPER, B.RIBBON = keep
    return cl.arrays()
