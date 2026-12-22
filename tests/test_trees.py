import json
import struct

import numpy as np
import pytest

from parametric_trees import SPECIES, glb, grow


@pytest.mark.parametrize("kind", SPECIES)
def test_same_seed_same_tree_other_seed_other_tree(kind):
    a, b, c = grow(kind, 3), grow(kind, 3), grow(kind, 4)
    assert all(np.array_equal(x, y) for m in (0, 1) for x, y in zip(a[m], b[m], strict=True))
    assert a[2] != c[2]


@pytest.mark.parametrize("kind", SPECIES)
def test_meshes_are_sound(kind):
    for seed in range(3):
        near = None
        for lod in (0, 1, 2):
            wood, foliage, info = grow(kind, seed, lod)
            for v, n, uv, extra, tri in (wood, foliage):
                assert len(v) == len(n) == len(uv) == len(extra)
                assert np.isfinite(v).all() and np.isfinite(n).all() and np.isfinite(uv).all()
                assert tri.min() >= 0 and tri.max() < len(v)
            assert near is None or info["tris"] < near
            near = info["tris"]


@pytest.mark.parametrize("kind", SPECIES)
def test_bark_faces_outward(kind):
    v, n, _, _, tri = grow(kind, 1)[0]
    p = v[tri]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert ((face * n[tri].mean(1)).sum(1) > 0).mean() > 0.97


def test_glb_layout(tmp_path):
    path = tmp_path / "oak.glb"
    wood, foliage, info = grow("oak", 1)
    glb.save(path, "oak", wood, foliage)
    raw = path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", raw)
    assert (magic, version, size) == (b"glTF", 2, len(raw))
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    prims = doc["meshes"][0]["primitives"]
    assert sum(doc["accessors"][p["indices"]]["count"] for p in prims) == 3 * info["tris"]
