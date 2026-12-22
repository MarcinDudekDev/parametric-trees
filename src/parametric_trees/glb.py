"""Write a grown tree as a .glb file with its textures inside (glTF 2.0)."""

import io
import json
import struct

import numpy as np
from PIL import Image

from . import textures


def _png(a):
    out = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255).astype("u1")).save(out, "PNG")
    return out.getvalue()


def _colours(kind, wood, foliage):
    """Linear vertex colours: the light inside the crown, and bark that changes with height."""
    h = wood[3][:, :1]
    c = np.ones((len(h), 3))
    if kind == "pine":
        c = 1 + np.clip((h - 0.3) / 0.3, 0, 1) * (np.array([1.0, 0.6, 0.35]) - 1)
    elif kind == "birch":
        c = 0.28 + 0.72 * np.clip(h / 0.10, 0, 1) * np.ones(3)
    leaf = np.clip(foliage[3][:, :1] * foliage[3][:, 2:3], 0, 1) * np.ones(3)
    return c.astype("<f4"), leaf.astype("<f4")


def save(path, kind, wood, foliage, season="summer"):
    blob = bytearray()
    views, accessors, meshes = [], [], []

    def view(data, target=None):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(
            {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)} | ({"target": target} if target else {})
        )
        blob.extend(data)
        return len(views) - 1

    def accessor(a, kind_, target):
        acc = {"bufferView": view(a.tobytes(), target), "componentType": 5125 if a.dtype.kind == "u" else 5126}
        acc |= {"count": a.size if kind_ == "SCALAR" else len(a), "type": kind_}
        if target == 34962 and kind_ == "VEC3":
            acc |= {"min": a.min(0).tolist(), "max": a.max(0).tolist()}
        accessors.append(acc)
        return len(accessors) - 1

    bare = season == "winter" and kind not in ("pine", "spruce")
    for i, (m, colour) in enumerate(zip((wood, foliage), _colours(kind, wood, foliage), strict=True)):
        uv = m[2].copy()
        if i == 1:
            uv[:, 1] = 1 - uv[:, 1]
        n = m[1] / np.maximum(np.linalg.norm(m[1], axis=1, keepdims=True), 1e-9)
        attributes = {
            "POSITION": accessor(m[0].astype("<f4"), "VEC3", 34962),
            "NORMAL": accessor(n.astype("<f4"), "VEC3", 34962),
            "TEXCOORD_0": accessor(uv.astype("<f4"), "VEC2", 34962),
            "COLOR_0": accessor(colour, "VEC3", 34962),
        }
        meshes.append(
            {"attributes": attributes, "indices": accessor(m[4].astype("<u4").ravel(), "SCALAR", 34963), "material": i}
        )
    images = [view(_png(textures.bark(kind))), view(_png(textures.spray(kind, season)))]
    matte = {"metallicFactor": 0, "roughnessFactor": 0.95}
    dull = {"KHR_materials_specular": {"specularFactor": 0}}  # no grey sheen on leaves seen edge-on
    doc = {
        "asset": {"version": "2.0", "generator": "parametric-trees"},
        "extensionsUsed": ["KHR_materials_specular"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": kind}],
        "meshes": [{"name": kind, "primitives": meshes}],
        "materials": [
            {"name": "bark", "pbrMetallicRoughness": matte | {"baseColorTexture": {"index": 0}}, "extensions": dull},
            {
                "name": "twigs" if bare else "leaves",
                "pbrMetallicRoughness": matte | {"baseColorTexture": {"index": 1}},
                "extensions": dull,
                "alphaMode": "MASK",
                "alphaCutoff": 0.5,
                "doubleSided": True,
            },
        ],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 1}],
        "samplers": [{"wrapS": 10497, "wrapT": 10497}, {"wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": v, "mimeType": "image/png"} for v in images],
        "accessors": accessors,
        "bufferViews": views,
    }
    blob.extend(b"\0" * (-len(blob) % 4))
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
