"""Own leaf-spray cards and bark, drawn from parameters (no photographs)."""

import numpy as np
from PIL import Image, ImageDraw

S = 1024


def leaf(kind, n=26):
    t = np.linspace(0, 1, n)
    if kind == "oak":
        w = 0.33 * np.sin(np.pi * t**1.25) ** 0.7 * (1 + 0.36 * np.cos(t * 2 * np.pi * 4.2)) + 0.02 * (t < 0.97)
    elif kind == "lime":
        w = 0.47 * np.sqrt(np.clip(1 - ((t - 0.36) / 0.64) ** 2, 0, 1)) * (1 - 0.25 * t**3)
    elif kind == "birch":
        w = 0.36 * np.where(t < 0.3, (t / 0.3) ** 0.6, ((1 - t) / 0.7) ** 0.95) * (1 + 0.06 * np.cos(t * 70))
    elif kind == "alder":
        w = 0.42 * np.sin(np.pi * np.clip(t, 0, 1) ** 0.85) ** 0.55
    else:
        w = 0.27 * np.sin(np.pi * t**0.9) ** 0.75 * (1 + 0.04 * np.cos(t * 80))
    w[-1] = 0
    w[0] = 0
    return np.r_[np.c_[w, t], np.c_[-w[::-1], t[::-1]]]


PAL = {
    "oak": (66, 84, 40),
    "lime": (74, 98, 46),
    "hornbeam": (70, 92, 42),
    "birch": (86, 106, 50),
    "alder": (54, 76, 40),
    "pine": (58, 78, 50),
    "spruce": (38, 56, 34),
}
AUT = {
    "oak": (150, 98, 40),
    "lime": (196, 160, 48),
    "hornbeam": (190, 140, 46),
    "birch": (208, 170, 50),
    "alder": (84, 92, 42),
}
TW = {"birch": (86, 60, 50), "pine": (120, 84, 54), "spruce": (98, 72, 48)}


def spray(kind, season="summer", seed=3):
    """A twig with leaves or needles as RGBA floats, 512 x 512. season: summer, autumn, winter."""
    rng = np.random.default_rng(seed)
    im = Image.new("RGBA", (S, S))
    d = ImageDraw.Draw(im)
    tw = TW.get(kind, (92, 76, 58))
    pal = PAL[kind] if season != "autumn" else AUT.get(kind, PAL[kind])

    def pt(p):
        return (p[0] * S, (1 - p[1]) * S)

    def line(a, b, w, c):
        d.line([pt(a), pt(b)], fill=c + (255,), width=max(1, int(w * S)))

    def shoot(p, a, ln, w, n=8, bend=0.0):
        P = [np.array(p, float)]
        for i in range(n):
            a += rng.normal(0, 0.05) + bend / n
            P.append(P[-1] + np.array([np.sin(a), np.cos(a)]) * ln / n)
        for i in range(n):
            line(P[i], P[i + 1], w * (1 - 0.7 * i / n), tw)
        return np.array(P), a

    def needles(P, l, gap, ang, c):
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        m = int(seg / gap)
        for i in range(m):
            q = (i + 0.5) / m * (len(P) - 1)
            k = min(int(q), len(P) - 2)
            p = P[k] + (P[k + 1] - P[k]) * (q - k)
            t = P[k + 1] - P[k]
            a0 = np.arctan2(t[0], t[1])
            for sg in (-1, 1):
                a = a0 + sg * (ang + rng.normal(0, 0.22))
                e = p + np.array([np.sin(a), np.cos(a)]) * l * rng.uniform(0.7, 1.1)
                f = rng.uniform(0.65, 1.4)
                d.line([pt(p), pt(e)], fill=tuple(int(min(255, x * f)) for x in c) + (255,), width=5)

    if kind == "spruce":
        M, _ = shoot((0.5, 0), 0, 0.97, 0.016, 12)
        for i in range(17):
            f = 0.03 + 0.93 * i / 17
            p = M[int(f * 12)] + (M[min(12, int(f * 12) + 1)] - M[int(f * 12)]) * (f * 12 % 1)
            for sg in (-1, 1):
                l = 0.46 * (1 - f) ** 0.6 * (0.45 + 0.55 * min(1, f / 0.16)) * rng.uniform(0.75, 1.1)
                Q, a = shoot(p, sg * rng.uniform(0.85, 1.1), l, 0.008, 6, -sg * 0.35)
                needles(Q, 0.030, 0.0052, 0.75, pal)
                if l > 0.22:
                    for g in (2, 4):
                        for s2 in (-1, 1):
                            X, _ = shoot(Q[g], sg * 0.9 + s2 * 0.65, l * 0.34, 0.005, 3)
                            needles(X, 0.027, 0.0056, 0.75, pal)
        needles(M, 0.032, 0.005, 0.7, pal)
    elif kind == "pine":
        M, _ = shoot((0.5, 0), 0, 0.62, 0.022, 8)
        tips = [(M[-1], 0, 0.30)]
        for f, sg in ((3, -1), (3, 1), (5, -1), (5, 1), (7, -1), (7, 1)):
            Q, a = shoot(M[f], sg * rng.uniform(0.55, 0.95), rng.uniform(0.18, 0.27), 0.012, 5, -sg * 0.3)
            tips.append((Q[-1], a, 0.24))
        for p, a, l in tips:
            Q, _ = shoot(p, a, l * 0.55, 0.010, 4)
            needles(Q, 0.135, 0.0024, 0.62, pal)
            needles(Q[-2:], 0.14, 0.0014, 0.25, tuple(int(x * 1.15) for x in pal))
    else:
        O = leaf(kind)
        size = {"oak": 0.150, "lime": 0.125, "hornbeam": 0.120, "birch": 0.082, "alder": 0.115}[kind]
        L = []
        M, _ = shoot((0.5, 0), 0, 0.86, 0.014, 10)
        br = [(M, 1)]
        for i in range(9):
            sg = 1 if i % 2 else -1
            k = 1 + i
            Q, a = shoot(
                M[k], sg * rng.uniform(0.65, 1.0), (0.42 - 0.028 * i) * rng.uniform(0.8, 1.1), 0.007, 6, -sg * 0.25
            )
            br.append((Q, 0.9))
            if i < 6:
                X, _ = shoot(Q[3], a - sg * 0.95, 0.17, 0.005, 4)
                br.append((X, 0.8))
                X, _ = shoot(Q[3], a + sg * 0.75, 0.15, 0.005, 4)
                br.append((X, 0.8))
        for Q, z in br:
            ln = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
            m = max(3, int(ln / (size * 0.36)))
            for j in range(m + 1):
                q = min((j + 0.6) / (m + 0.6), 1) * (len(Q) - 1)
                k = min(int(q), len(Q) - 2)
                t = Q[k + 1] - Q[k]
                L.append(
                    (
                        Q[k] + t * (q - k),
                        np.arctan2(t[0], t[1]) + (0 if j == m else (1 if j % 2 else -1) * rng.uniform(0.6, 1.2)),
                        size * z * rng.uniform(0.7, 1.12),
                    )
                )
        for p, a, z in L if season != "winter" else []:
            if season == "autumn" and rng.random() < 0.25:
                continue
            fs = rng.uniform(0.45, 1)
            c, s_ = np.cos(a), np.sin(a)
            X = O * [z * fs, z]
            X = np.c_[X[:, 0] * c + X[:, 1] * s_, -X[:, 0] * s_ + X[:, 1] * c] + p
            f = rng.uniform(0.72, 1.28)
            yl = rng.uniform(-0.06, 0.12)
            col = tuple(int(np.clip(v * f * (1 + yl * g), 0, 255)) for v, g in zip(pal, (1.3, 0.6, -0.5)))
            d.polygon([pt(x) for x in X], fill=col + (255,))
            tip = p + np.array([s_, c]) * z * 0.93
            d.line([pt(p), pt(tip)], fill=tuple(int(min(255, v * 1.28)) for v in col) + (255,), width=3)
    a = np.asarray(im.resize((512, 512), Image.LANCZOS)).astype("f4") / 255
    return a


def mips(a):
    """Mip levels that keep the share of opaque texels, so far crowns do not thin out."""
    out = []
    cov = (a[..., 3] > 0.5).mean()
    m = a.copy()
    al = a[..., 3:4]
    mean = (a[..., :3] * al).sum((0, 1)) / max(al.sum(), 1)
    while True:
        b = m.copy()
        lo, hi = 0.2, 6
        for _ in range(12):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if (b[..., 3] * k > 0.5).mean() < cov else (lo, k)
        b[..., 3] = np.clip(b[..., 3] * k, 0, 1) if len(out) else b[..., 3]
        e = b[..., 3:4]
        b[..., :3] = np.where(e > 0.02, b[..., :3], mean)
        out.append((np.clip(b, 0, 1) * 255).astype("u1"))
        if m.shape[0] <= 4:
            return out
        q = m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2, 4)
        w = q[..., 3:4]
        c = (q[..., :3] * w).sum((1, 3)) / np.maximum(w.sum((1, 3)), 1e-4)
        m = np.concatenate([np.where(w.sum((1, 3)) > 1e-3, c, mean), q[..., 3:4].mean((1, 3))], -1)


def noise(rng, n, fx, fy, p=1.6):
    x = np.fft.fftfreq(n) * n
    k = np.sqrt((x[None, :] / fx) ** 2 + (x[:, None] / fy) ** 2)
    f = np.where(k > 0, 1 / np.maximum(k, 0.7) ** p, 0) * (k > 0.6)
    z = np.fft.ifft2(f * np.exp(2j * np.pi * rng.random((n, n)))).real
    return (z - z.mean()) / z.std()


def bark(kind):
    """A tileable bark picture as RGB floats, 512 x 512."""
    rng = np.random.default_rng(5)
    n = 512
    a = noise(rng, n, 9, 2.2, 1.5)
    b = noise(rng, n, 30, 14, 1.2)
    f = np.clip(1 - np.abs(a) * 2.2, 0, 1) ** 1.4
    if kind == "birch":
        l = noise(rng, n, 3, 40, 1.6)
        v = 0.80 + 0.05 * b
        c = np.stack([v, v * 0.975, v * 0.92], -1)
        k = np.clip((l - 1.15) * 2.2, 0, 1)[..., None]
        patch = np.clip((noise(rng, n, 2.5, 2.5, 2.2) - 1.6) * 3, 0, 1)[..., None]
        return np.clip(c * (1 - 0.62 * k) * (1 - 0.75 * patch), 0, 1)
    base = {
        "oak": (0.37, 0.33, 0.28),
        "lime": (0.36, 0.34, 0.30),
        "hornbeam": (0.46, 0.46, 0.43),
        "alder": (0.30, 0.27, 0.24),
        "pine": (0.42, 0.30, 0.22),
        "spruce": (0.37, 0.29, 0.24),
    }[kind]
    dep = {"hornbeam": 0.18, "lime": 0.45, "spruce": 0.4}.get(kind, 0.68)
    if kind in ("spruce", "pine"):
        a = noise(rng, n, 8, 5, 1.5)
        f = np.clip(1 - np.abs(a) * 2.4, 0, 1) ** 1.5
    return np.clip(np.array(base) * (1 + 0.16 * b[..., None]) * (1 - dep * f[..., None]) * 1.12, 0, 1)
