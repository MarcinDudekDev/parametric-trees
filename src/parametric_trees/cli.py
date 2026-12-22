"""parametric-trees grow | sheet | forest"""

import argparse

from . import glb
from .trees import SPECIES, grow


def main():
    p = argparse.ArgumentParser(prog="parametric-trees", description="Grow trees from a species and a seed.")
    sub = p.add_subparsers(dest="what", required=True)
    g = sub.add_parser("grow", help="write one tree as a .glb file")
    g.add_argument("species", choices=SPECIES)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--lod", type=int, choices=(0, 1, 2), default=0, help="0 near, 2 far")
    g.add_argument("--age", type=float, help="about 0.5 (young) to 1.2 (old); default: from the seed")
    s = sub.add_parser("sheet", help="draw five trees of every species (.jpg)")
    f = sub.add_parser("forest", help="draw a path through a mixed wood (.jpg)")
    f.add_argument("--seed", type=int, default=12)
    for q in (g, s, f):
        q.add_argument("--season", choices=("summer", "autumn", "winter"), default="summer")
        q.add_argument("-o", "--out")
    a = p.parse_args()
    if a.what == "grow":
        out = a.out or f"{a.species}-{a.seed}.glb"
        wood, foliage, info = grow(a.species, a.seed, a.lod, a.age)
        glb.save(out, a.species, wood, foliage, a.season)
        print(f"{out}: {info['H']:.1f} m, {info['tris']} triangles")
        return
    from . import render  # needs OpenGL, the rest does not

    out = a.out or f"{a.what}-{a.season}.jpg"
    if a.what == "sheet":
        render.sheet(out, a.season)
    else:
        render.forest(out, a.season, a.seed)
    print(out)
