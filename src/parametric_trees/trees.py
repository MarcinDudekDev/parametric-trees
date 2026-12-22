"""Parametric trees: grow(species, seed, lod) returns a wood mesh and a foliage mesh.

The stems follow the idea of Weber & Penn (1995): a species is a short list of numbers. On top of that every tree gets a
life story from its seed: a neighbour that took its light on one side, a lean, a lost leader, broken limbs, an age. That
is what makes two trees of one species look different.

Metres, y up. A mesh is (positions, normals, uvs, extra, triangles). `extra` is, for wood: x = height share along the
tree; for foliage: x = light reaching the leaf (0 dark inside the crown .. 1), y = height in the crown, z = tint.
"""

import zlib

import numpy as np

GOLD = 2.399963
UP = np.array([0, 1.0, 0])
# h      height, m                         r      trunk radius / height
# base   bare part of the trunk, share      n1     number of limbs
# l1     limb length / height               a0,a1  limb angle from the trunk at the foot / top of the crown, degrees
# trop   how much a limb bends up           kink   how crooked it is
# shape  outline of the crown               l2,n2  side branches: length share, how many per limb
# card   size of a leaf card, m             fork   chance that the leader was lost and two or three stems went on
# wob    how crooked the trunk is           hang   how much the twigs hang down
# whorl,dh  spruce only: branches per ring and the distance between rings, m
SPECIES = {
    "oak": {
        "h": 17,
        "r": 0.026,
        "base": 0.24,
        "n1": 26,
        "l1": 0.40,
        "a0": 78,
        "a1": 30,
        "trop": 0.30,
        "kink": 0.38,
        "shape": "dome",
        "l2": 0.46,
        "n2": 10,
        "card": 1.75,
        "fork": 0.55,
        "wob": 0.05,
    },
    "lime": {
        "h": 20,
        "r": 0.019,
        "base": 0.18,
        "n1": 34,
        "l1": 0.29,
        "a0": 70,
        "a1": 26,
        "trop": 0.22,
        "kink": 0.16,
        "shape": "egg",
        "l2": 0.44,
        "n2": 9,
        "card": 1.75,
        "fork": 0.25,
        "wob": 0.03,
    },
    "hornbeam": {
        "h": 14,
        "r": 0.018,
        "base": 0.16,
        "n1": 30,
        "l1": 0.34,
        "a0": 58,
        "a1": 22,
        "trop": 0.20,
        "kink": 0.22,
        "shape": "egg",
        "l2": 0.46,
        "n2": 9,
        "card": 1.5,
        "fork": 0.45,
        "wob": 0.07,
    },
    "birch": {
        "h": 17,
        "r": 0.010,
        "base": 0.32,
        "n1": 28,
        "l1": 0.22,
        "a0": 52,
        "a1": 24,
        "trop": -0.10,
        "kink": 0.12,
        "shape": "egg",
        "l2": 0.52,
        "n2": 8,
        "card": 1.4,
        "fork": 0.18,
        "wob": 0.05,
        "hang": 0.75,
    },
    "alder": {
        "h": 15,
        "r": 0.014,
        "base": 0.22,
        "n1": 32,
        "l1": 0.20,
        "a0": 72,
        "a1": 34,
        "trop": 0.10,
        "kink": 0.14,
        "shape": "cone",
        "l2": 0.44,
        "n2": 8,
        "card": 1.45,
        "fork": 0.12,
        "wob": 0.03,
    },
    "pine": {
        "h": 21,
        "r": 0.014,
        "base": 0.58,
        "n1": 26,
        "l1": 0.22,
        "a0": 84,
        "a1": 40,
        "trop": 0.34,
        "kink": 0.30,
        "shape": "flat",
        "l2": 0.48,
        "n2": 9,
        "card": 1.35,
        "fork": 0.15,
        "wob": 0.05,
    },
    "spruce": {
        "h": 22,
        "r": 0.012,
        "base": 0.05,
        "whorl": 5,
        "dh": 0.60,
        "l1": 0.20,
        "a0": 108,
        "a1": 48,
        "shape": "cone",
        "card": 1.0,
        "fork": 0,
        "wob": 0.012,
    },
}


def nrm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def perp(d, az):
    x = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0, 0])
    x = nrm(x)
    return x * np.cos(az) + np.cross(d, x) * np.sin(az)


def shape(k, u):  # limb length over the crown, u 0 foot .. 1 top
    if k == "dome":
        return 0.30 + 0.70 * np.sqrt(max(0, 1 - (max(0, u - 0.12) / 0.9) ** 2.2))
    if k == "egg":
        return 0.22 + 0.78 * np.sin(np.pi * min(1, (0.30 + 0.70 * u))) ** 0.8
    if k == "cone":
        return 0.10 + 0.90 * (1 - u)
    if k == "flat":
        return 0.45 + 0.55 * np.sin(np.pi * (0.25 + 0.6 * u))


def path(p, d, ln, n, trop, kink, rng):
    P = [p]
    w = np.zeros(3)
    for i in range(n):
        w = 0.45 * w + rng.normal(0, 1, 3) * kink
        d = nrm(d + w * 0.5 + UP * trop / n * 1.6)
        P.append(P[-1] + d * ln / n)
    return np.array(P)


class Buf:
    def __init__(s):
        s.v = []
        s.n = []
        s.uv = []
        s.c = []
        s.i = []
        s.k = 0

    def add(s, v, n, uv, c, i):
        s.v.append(v)
        s.n.append(n)
        s.uv.append(uv)
        s.c.append(c)
        s.i.append(np.asarray(i) + s.k)
        s.k += len(v)

    def out(s):
        return [np.concatenate(a).astype("f4") if a else np.zeros((0, 3), "f4") for a in (s.v, s.n, s.uv, s.c)] + [
            np.concatenate(s.i).astype("i4") if s.i else np.zeros((0, 3), "i4")
        ]


def tube(b, P, R, sides, flare=0, col=(1, 1, 1), y0=0.0, rng=None):
    n = len(P)
    T = nrm(np.gradient(P, axis=0))
    x = perp(T[0], 0)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    V = []
    N = []
    U = []
    ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    lob = (rng.uniform(0, 6.28), rng.integers(3, 6)) if flare else (0, 0)
    for i in range(n):
        x = nrm(x - T[i] * np.dot(x, T[i]))
        y = np.cross(T[i], x)
        dirs = np.outer(np.cos(a), x) + np.outer(np.sin(a), y)
        r = np.full(sides + 1, R[i])
        if flare:
            f = np.exp(-ln[i] / (R[0] * 2.2))
            r = r * (1 + flare * f * (1 + 0.55 * np.cos(a * lob[1] + lob[0])))
        V.append(P[i] + dirs * r[:, None])
        N.append(dirs)
        U.append(np.c_[a / 6.2832 * max(1, round(6.2832 * R[0] / 0.8)), np.full(sides + 1, (ln[i] + y0) / 1.6)])
    I = []
    for i in range(n - 1):
        for j in range(sides):
            q = i * (sides + 1) + j
            I += [[q, q + 1, q + sides + 1], [q + 1, q + sides + 2, q + sides + 1]]
    V = np.concatenate(V)
    b.add(V, np.concatenate(N), np.concatenate(U), np.tile(col, (len(V), 1)), I)


def card(b, p, d, side, L, W, sag=0, fold=0.25, cut=1.0):  # a folded card: 2 wings x 2 rows
    nn = nrm(np.cross(side, d))
    V = []
    U = []
    for t in (0, 0.5, 1):
        c = p + d * L * t - UP * sag * L * t * t
        z = nn * W * fold * 0.5 * (1 - 0.3 * t)
        V += [c - side * W / 2 - z, c, c + side * W / 2 - z]
        U += [[0, t], [0.5, t], [1, t]]
    I = []
    for r in (0, 3):
        for j in (0, 1):
            q = r + j
            I += [[q, q + 3, q + 1], [q + 1, q + 3, q + 4]]
    b.add(np.array(V), np.tile(nn, (9, 1)), np.array(U, float), np.ones((9, 3)), I)


def grow(kind, seed, lod=0, age=None, shade=None):
    """One tree. lod 0 near .. 2 far; age (about 0.5..1.2) and shade (0..0.75) override the dice.
    Returns (wood, foliage, info)."""
    s = SPECIES[kind]
    rng = np.random.default_rng([zlib.crc32(kind.encode()), seed])
    W = Buf()
    F = Buf()
    age = rng.choice([0.55, 0.8, 1, 1, 1.12]) * rng.uniform(0.92, 1.08) if age is None else age
    H = s["h"] * age
    R = H * s["r"] * age**0.5 * rng.uniform(0.88, 1.18)
    sh_az = rng.uniform(0, 6.283)
    sh = rng.uniform(0, 0.75) if shade is None else shade
    away = -np.array([np.cos(sh_az), 0, np.sin(sh_az)])
    lean = away * sh * rng.uniform(0, 0.13) + np.r_[rng.normal(0, 0.02), 0, rng.normal(0, 0.02)]
    base = s["base"] * rng.uniform(0.8, 1.25) * (1 + 0.35 * sh)
    sides = [9, 6, 4][lod]
    nt = [12, 7, 4][lod]
    info = {"H": H, "shade": sh, "fork": False, "lost": 0}
    P = path(np.zeros(3) - UP * 0.3, nrm(UP + lean), H * 1.02, nt * 2, 0.10, s["wob"], rng)
    stems = []
    tr = lambda t: R * ((1 - t) ** 0.85 * 0.93 + 0.02)
    if rng.random() < s["fork"]:  # the leader was lost young: two or three stems go on
        info["fork"] = True
        k = int(nt * 2 * rng.uniform(0.26, 0.55))
        tf = k / (nt * 2)
        stems.append((P[: k + 1], tr(np.linspace(0, tf, k + 1)), 0, tf))
        m = 2 if rng.random() < 0.75 else 3
        a = rng.uniform(0, 6.28)
        for j in range(m):
            d = nrm(P[k] - P[k - 1])
            an = np.radians(rng.uniform(14, 30))
            dd = d * np.cos(an) + perp(d, a + j * 6.283 / m) * np.sin(an)
            q = rng.uniform(0.80, 1.0)
            Q = path(P[k], dd, H * (1 - tf) * q, max(4, (nt * 2 - k)), 0.30, s["wob"] * 1.5, rng)
            stems.append((Q, tr(np.linspace(tf, 1, len(Q))) * (0.80 if m == 2 else 0.68), tf, 1))
    else:
        stems.append((P, tr(np.linspace(0, 1, len(P))), 0, 1))
    for i, (Q, rr, t0, t1) in enumerate(stems):
        st = 2 if i == 0 and len(Q) > 6 else 1
        ix = np.unique(np.r_[np.arange(0, len(Q), st), 0, 1, len(Q) - 1]) if i == 0 else np.arange(len(Q))
        tube(
            W,
            Q[ix],
            rr[ix],
            sides if i == 0 else max(4, sides - 2),
            flare=0.42 if i == 0 else 0,
            rng=rng,
            y0=t0 * H,
            col=(1, 1, 1),
        )
        # colour channel r = height share along the tree (bark changes with it)
        W.c[-1] = np.c_[np.clip((W.v[-1][:, 1]) / H, 0, 1), np.zeros(len(W.v[-1])), np.zeros(len(W.v[-1]))]

    def at(t):  # a point on a random living stem at height share t
        c = [x for x in stems if x[2] - 1e-6 <= t <= x[3] + 1e-6] or [stems[-1]]
        Q, rr, t0, t1 = c[rng.integers(len(c))]
        f = (t - t0) / (t1 - t0 + 1e-9) * (len(Q) - 1)
        i = min(int(f), len(Q) - 2)
        w = f - i
        return Q[i] * (1 - w) + Q[i + 1] * w, nrm(Q[i + 1] - Q[i]), rr[i] * (1 - w) + rr[i + 1] * w

    def light(az):
        return 1 - sh * 0.78 * max(0, np.cos(az - sh_az)) ** 0.8 if np.cos(az - sh_az) > 0 else 1 + 0.12 * sh

    def wood(P, r0, sd, hc):
        if lod == 2:
            return
        tube(W, P, np.linspace(r0, max(0.006, r0 * 0.25), len(P)), sd)
        W.c[-1] = np.c_[np.full(len(W.v[-1]), hc), np.zeros((len(W.v[-1]), 2))]

    if kind == "spruce":
        y = max(0.05 * H, base * H)
        az = rng.uniform(0, 6.28)
        step = s["dh"] * [1, 1.25, 2.2][lod]
        gap = [rng.uniform(0.15, 0.9) for _ in range(rng.integers(0, 3))]
        while y < H * 0.985:
            u = (y / H - base) / (1 - base)
            u = np.clip(u, 0, 1)
            m = s["whorl"] if y < H * 0.93 else 4
            for j in range(m):
                a = az + j * 6.283 / m + rng.normal(0, 0.22)
                p, d, r = at(y / H + rng.normal(0, 0.006))
                L = H * s["l1"] * (0.07 + 0.93 * (1 - u) ** 0.85) * light(a) * rng.uniform(0.72, 1.12)
                if u < 0.13:
                    L *= 0.65 + 0.35 * u / 0.13
                if any(abs(y / H - g) < 0.02 for g in gap) and rng.random() < 0.6:
                    info["lost"] += 1
                    continue
                an = np.radians(s["a0"] + (s["a1"] - s["a0"]) * u**0.8 + rng.normal(0, 5))
                o = perp(d, a)
                dd = nrm(d * np.cos(an) + o * np.sin(an))
                side = nrm(np.cross(dd, UP))
                if lod == 0 and L > 1.2:
                    wood(np.array([p, p + dd * L * 0.45, p + dd * L * 0.8 - UP * 0.03 * L]), r * 0.20 + 0.008, 3, y / H)
                Wd = min(L * 0.62, 1.9) * [1, 1.15, 1.7][lod]
                card(F, p + dd * 0.03, dd, side, L, Wd, sag=0.10 * (1 - u) - 0.05, fold=0.55)
                if lod < 2 and L > 0.9:
                    card(
                        F,
                        p + dd * L * 0.12 - UP * 0.02,
                        nrm(dd - UP * 0.30),
                        side,
                        L * 0.80,
                        Wd * 0.9,
                        sag=0.22,
                        fold=1.1,
                    )
            az += rng.uniform(0.5, 0.9)
            y += step * rng.uniform(0.8, 1.2) * (1 - 0.45 * u)
        p = stems[0][0][-1]
        [card(F, p - UP * 0.9, UP, perp(UP, a), 1.35, 0.75, fold=0.3) for a in (0, 2.1, 4.2)]
    else:
        n1 = int(s["n1"] * [1, 0.75, 0.5][lod] * (0.75 + 0.25 * age))
        az = rng.uniform(0, 6.28)
        csz = s["card"] * [1, 1.4, 2.2][lod] * (0.8 + 0.2 * age)
        lost = rng.random(n1) < (0.05 + 0.12 * sh)
        for i in range(n1):
            u = (i + rng.uniform(-0.3, 0.3)) / n1
            u = np.clip(u, 0, 1)
            t = base + (1 - base) * u * 0.97
            az += GOLD + rng.normal(0, 0.3)
            p, d, r = at(t)
            L = H * s["l1"] * shape(s["shape"], u) * light(az) * rng.uniform(0.68, 1.18)
            an = np.radians(s["a0"] + (s["a1"] - s["a0"]) * u + rng.normal(0, 8))
            dd = nrm(d * np.cos(an) + perp(d, az) * np.sin(an))
            r1 = min(r * 0.62, L * 0.021 + 0.012)
            if lost[i]:
                info["lost"] += 1
                wood(path(p, dd, L * rng.uniform(0.08, 0.3), 2, 0, 0.1, rng), r1 * 0.7, 4, t)
                continue
            LP = path(p, dd, L, [6, 4, 3][lod], s["trop"] * rng.uniform(0.6, 1.4), s["kink"] * 0.6, rng)
            wood(LP, r1, [6, 4, 3][lod], t)
            n2 = max(2, round(s["n2"] * [1, 0.7, 0.45][lod] * (0.5 + 0.6 * L / (H * s["l1"]))))
            for j in range(n2):
                f = 0.28 + 0.72 * (j + rng.uniform(0.1, 0.9)) / n2
                q = f * (len(LP) - 1)
                k = min(int(q), len(LP) - 2)
                pp = LP[k] + (LP[k + 1] - LP[k]) * (q - k)
                ld = nrm(LP[k + 1] - LP[k])
                hz = nrm(np.cross(ld, UP))
                sg = 1 if j % 2 else -1
                a2 = np.radians(rng.uniform(32, 62))
                d2 = nrm(ld * np.cos(a2) + (hz * sg + UP * rng.normal(0.10, 0.38)) * np.sin(a2))
                l2 = L * s["l2"] * (1.15 - 0.75 * f) * rng.uniform(0.7, 1.2)
                E = path(pp, d2, l2, 2, s["trop"] * 0.5, s["kink"] * 0.5, rng)
                if lod == 0:
                    wood(E, r1 * (1 - 0.7 * f) * 0.5 + 0.004, 3, t)
                for e, (cp, cd) in enumerate(
                    [(E[1], nrm(E[2] - E[0])), (E[2] - nrm(E[2] - E[1]) * csz * 0.18, nrm(E[2] - E[1]))][
                        (1 if l2 < csz * 0.55 else 0) :
                    ]
                ):
                    h = s.get("hang", 0)
                    cd = nrm(cd * (1 - h * 0.6) - UP * h * rng.uniform(0.45, 1.1) + rng.normal(0, 0.16, 3))
                    sd = nrm(np.cross(cd, UP + rng.normal(0, 0.45, 3)))
                    z = csz * rng.uniform(0.75, 1.2)
                    card(F, cp, cd, sd, z, z * 0.95, sag=0.10, fold=rng.uniform(0.2, 0.6))
            e = nrm(LP[-1] - LP[-2])
            card(
                F,
                LP[-1] - e * csz * 0.3,
                e,
                nrm(np.cross(e, UP + rng.normal(0, 0.3, 3))),
                csz,
                csz * 0.95,
                sag=0.1,
                fold=0.4,
            )
        for Q, _, _, t1 in stems:
            if t1 == 1:
                for a in (0, 2.1, 4.2):
                    card(
                        F,
                        Q[-1] - UP * csz * 0.45,
                        nrm(UP + perp(UP, a) * 0.35),
                        perp(UP, a + 1.57),
                        csz,
                        csz * 0.9,
                        fold=0.4,
                    )
    w = W.out()
    f = F.out()
    # crown normals (a dome, so the crown is lit as one body) and the dark inside of the crown
    c = f[0]
    m = c.mean(0)
    lo, hi = c[:, 1].min(), c[:, 1].max()
    ax = np.c_[
        np.interp(c[:, 1], stems[0][0][:, 1], stems[0][0][:, 0]),
        c[:, 1],
        np.interp(c[:, 1], stems[0][0][:, 1], stems[0][0][:, 2]),
    ]
    rad = np.linalg.norm(c[:, [0, 2]] - m[[0, 2]], axis=1)
    q = np.clip((c[:, 1] - lo) / (hi - lo), 0, 1)
    if kind == "spruce":
        out = nrm(c - ax + UP * 0.55)
        e = np.clip(np.linalg.norm((c - ax)[:, [0, 2]], axis=1) / (H * s["l1"] * (0.12 + 0.88 * (1 - q))), 0, 1)
    else:
        v = (c - m) / np.array([rad.max(), (hi - lo) / 2, rad.max()])
        out = nrm(v + UP * 0.25)
        e = np.clip(np.linalg.norm(v, axis=1), 0, 1)
    g = np.sign((f[1] * out).sum(1, keepdims=True))
    f[1] = nrm(out * 0.55 + f[1] * g * 0.60).astype("f4")
    tint = np.repeat(rng.normal(0, 1, (len(c) // 9, 1)), 9, 0) * 0.10 + 1
    f[3] = (np.c_[0.34 + 0.66 * e**1.3, q, tint[:, 0]]).astype("f4")
    info["tris"] = len(w[4]) + len(f[4])
    info["cards"] = len(c) // 9
    return w, f, info
