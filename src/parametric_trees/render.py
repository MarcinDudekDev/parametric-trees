"""A small off-screen renderer (moderngl) to look at the trees: one sun, shadows, fog."""

import moderngl
import numpy as np
from PIL import Image

from . import textures as tex
from .trees import SPECIES, grow, nrm

VS = """#version 330
in vec3 p;in vec3 n;in vec2 uv;in vec3 c;in mat4 M;in float t;uniform mat4 VP;out vec3 P;out vec3 N;out vec2 U;out vec3 C;out float T;
void main(){vec4 w=M*vec4(p,1);P=w.xyz;N=mat3(M)*n;U=uv;C=c;T=t;gl_Position=VP*w;}"""
FS = """#version 330
in vec3 P;in vec3 N;in vec2 U;in vec3 C;in float T;uniform sampler2D tx;uniform sampler2DShadow sm;uniform mat4 LP;uniform vec3 eye;uniform vec3 sun;uniform int mode;uniform float fog;uniform int kind;out vec4 o;
float sh(vec3 q,vec3 n){vec4 l=LP*vec4(q+n*.06,1);vec3 s=l.xyz*.5+.5;if(any(lessThan(s,vec3(0)))||any(greaterThan(s,vec3(1))))return 1.;float a=0.;for(int i=-1;i<2;i++)for(int j=-1;j<2;j++)a+=texture(sm,vec3(s.xy+vec2(i,j)/3072.,s.z-.0008));return a/9.;}
void main(){vec3 n=normalize(N);vec3 a;float ao=1.,tr=0.;
if(mode==1){vec4 x=texture(tx,vec2(U.x,1.-U.y));if(x.a<.5)discard;a=pow(x.rgb,vec3(2.2))*C.z*T*1.1;ao=C.x;tr=.38;}
else if(mode==0){a=pow(texture(tx,U).rgb,vec3(2.2))*T;ao=.8;if(kind==5){float k=smoothstep(.3,.6,C.x);a=mix(a,a*vec3(1.75,1.05,.62),k);}if(kind==3)a*=mix(vec3(.28),vec3(1),smoothstep(.0,.10,C.x));if(!gl_FrontFacing)n=-n;}
else {float r=fract(sin(dot(floor(P.xz*9.),vec2(12.9,78.2)))*43758.5);float w=sin(P.x*.31+2.*sin(P.z*.23))*sin(P.z*.27+P.x*.11);a=mix(vec3(.075,.085,.03),vec3(.13,.095,.055),smoothstep(-.3,.5,w))*(.85+.3*r);float path=smoothstep(1.7,.7,abs(P.x-1.3*sin(P.z*.12)));if(mode==3)a=mix(a,vec3(.20,.145,.085)*(.9+.2*r),path);}
float s=sh(P,n);float d=max((dot(n,sun)+.35*tr*2.)/(1.+.35*tr*2.),0.);vec3 v=normalize(eye-P);float b=tr*pow(max(dot(-v,sun),0.),3.)*1.2+tr*.35*max(dot(-n,sun),0.);
vec3 col=a*(ao*mix(vec3(.20,.20,.15),vec3(.52,.62,.78),n.y*.5+.5)*.95+s*(d*.9*mix(.6,1.,ao)+b*vec3(1.1,1.2,.5))*vec3(3.1,2.75,2.2));
float f=1.-exp(-pow(length(eye-P)*fog,1.5));col=mix(col,vec3(.52,.60,.68),f);col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);o=vec4(pow(col,vec3(1/2.2)),1);}"""
SFS = """#version 330
in vec2 U;uniform sampler2D tx;uniform int mode;void main(){if(mode==1&&texture(tx,vec2(U.x,1.-U.y)).a<.5)discard;}"""


def persp(f, a, n, r):
    t = 1 / np.tan(np.radians(f) / 2)
    return np.array([[t / a, 0, 0, 0], [0, t, 0, 0], [0, 0, -(r + n) / (r - n), -2 * r * n / (r - n)], [0, 0, -1, 0]])


def look(e, c, u=(0, 1, 0)):
    e = np.array(e, float)
    z = nrm(e - np.array(c, float))
    x = nrm(np.cross(u, z))
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = [x, y, z]
    m[:3, 3] = -m[:3, :3] @ e
    return m


class Renderer:
    def __init__(s, season="summer"):
        g = s.g = moderngl.create_standalone_context()
        s.pr = g.program(VS, FS)
        s.ps = g.program(
            VS.replace("out vec3 P;out vec3 N;", "vec3 P;vec3 N;").replace(
                "out vec3 C;out float T;", "vec3 C;float T;"
            ),
            SFS,
        )
        s.leaf = {}
        s.bark = {}
        for k in SPECIES:
            m = tex.mips(tex.spray(k, season))
            t = g.texture((512, 512), 4, m[0].tobytes())
            t.build_mipmaps(max_level=len(m) - 1)
            [t.write(x.tobytes(), level=i) for i, x in enumerate(m)]
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            s.leaf[k] = t
            b = (tex.bark(k) * 255).astype("u1")
            t = g.texture((512, 512), 3, b.tobytes())
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.anisotropy = 8
            s.bark[k] = t
        s.sm = g.depth_texture((3072, 3072))
        s.sm.compare_func = "<="
        s.sf = g.framebuffer(depth_attachment=s.sm)
        s.items = []

    def put(s, k, mesh, xfs, tints=None):
        g = s.g
        I = np.concatenate([np.array(x, "f4").T.reshape(1, 16) for x in xfs])
        t = np.ones(len(xfs), "f4") if tints is None else np.array(tints, "f4")
        inst = g.buffer(np.c_[I, t].astype("f4").tobytes())
        for mode, m in ((0, mesh[0]), (1, mesh[1])):
            if not len(m[4]):
                continue
            vb = g.buffer(np.c_[m[0], m[1], m[2], m[3]].astype("f4").tobytes())
            ib = g.buffer(m[4].astype("i4").tobytes())
            va = [
                g.vertex_array(
                    p,
                    [
                        (
                            vb,
                            "3f 3f 2f 3f" if p is s.pr else "3f 12x 2f 12x",
                            *(("p", "n", "uv", "c") if p is s.pr else ("p", "uv")),
                        ),
                        (inst, "16f 1f/i" if p is s.pr else "16f 4x/i", *(("M", "t") if p is s.pr else ("M",))),
                    ],
                    ib,
                )
                for p in (s.pr, s.ps)
            ]
            s.items.append((k, mode, va, len(xfs)))

    def ground(s, mode, r=140):
        v = np.array([[-r, 0, -r], [r, 0, -r], [r, 0, r], [-r, 0, r]], "f4")
        m = [
            v,
            np.tile([0, 1, 0], (4, 1)).astype("f4"),
            v[:, [0, 2]],
            np.ones((4, 3), "f4"),
            np.array([[0, 2, 1], [0, 3, 2]]),
        ]
        n = len(s.items)
        s.put("oak", (m, m), [np.eye(4)])
        s.items = s.items[:n] + [("oak", mode, s.items[n][2], 1)]

    def draw(s, eye, at, size, fov=50, sun=(0.5, 0.75, 0.45), fog=0.004, rad=45, ctr=None, ss=2):
        g = s.g
        sun = nrm(np.array(sun, float))
        ctr = np.array(ctr if ctr is not None else at, float)
        L = np.diag([1 / rad, 1 / rad, -1 / 120, 1.0])
        LP = L @ look(ctr + sun * 60, ctr)
        LP[2, 3] -= 0.5
        w, h = size[0] * ss, size[1] * ss
        g.enable(moderngl.DEPTH_TEST)
        s.sf.use()
        s.sf.clear(depth=1)
        s.ps["VP"].write(LP.T.astype("f4").tobytes())
        for k, m, va, n in s.items:
            if m > 1:
                continue
            s.leaf[k].use(0)
            s.ps["mode"] = m
            va[1].render(instances=n)
        fb = g.simple_framebuffer((w, h))
        fb.use()
        fb.clear(0.735, 0.785, 0.83, 1)
        P = s.pr
        P["VP"].write((persp(fov, w / h, 0.1, 400) @ look(eye, at)).T.astype("f4").tobytes())
        P["LP"].write(LP.T.astype("f4").tobytes())
        P["eye"] = tuple(map(float, eye))
        P["sun"] = tuple(sun)
        P["fog"] = fog
        P["tx"] = 0
        P["sm"] = 1
        s.sm.use(1)
        for k, m, va, n in s.items:
            (s.leaf if m == 1 else s.bark)[k].use(0)
            P["mode"] = m
            P["kind"] = list(SPECIES).index(k)
            va[0].render(instances=n)
        im = Image.frombytes("RGB", (w, h), fb.read()).transpose(Image.FLIP_TOP_BOTTOM).resize(size, Image.LANCZOS)
        fb.release()
        return im


def xf(x, z, yaw=0, sc=1, y=0):
    c, s = np.cos(yaw) * sc, np.sin(yaw) * sc
    return np.array([[c, 0, s, x], [0, sc, 0, y], [-s, 0, c, z], [0, 0, 0, 1]])


def sheet(path, season="summer", seeds=5):
    """Every species in a row of its own, one tree per seed."""
    r = Renderer(season)
    rows = []
    for k in SPECIES:
        r.items = []
        r.ground(2)
        for i in range(seeds):
            r.put(k, grow(k, i + 1), [xf((i - (seeds - 1) / 2) * 13, 0)])
        rows.append(r.draw((0, 8, 58), (0, 10.5, 0), (1500, 520), fov=32, rad=48, ctr=(0, 8, 0), fog=0.002))
    o = Image.new("RGB", (3000, 520 * ((len(rows) + 1) // 2)), "white")
    for i, x in enumerate(rows):
        o.paste(x, ((i % 2) * 1500, (i // 2) * 520))
    o.save(path, quality=88)


MIX = {"hornbeam": 0.27, "oak": 0.2, "lime": 0.12, "birch": 0.12, "pine": 0.14, "spruce": 0.11, "alder": 0.04}


def forest(path, season="summer", seed=12, variants=5, trees=560):
    """A path through a mixed wood: a small pool of grown trees, drawn many times turned and scaled."""
    r = Renderer(season)
    rng = np.random.default_rng(seed)
    r.ground(3)
    pool = {k: [[grow(k, s + 20, l) for l in (0, 1, 2)] for s in range(variants)] for k in SPECIES}
    put = {}
    taken = []
    for _ in range(9000):
        x, z = rng.uniform(-60, 60), rng.uniform(-110, 14)
        if abs(x - 1.3 * np.sin(z * 0.12)) < 2.3 or any((x - a) ** 2 + (z - b) ** 2 < c for a, b, c in taken):
            continue
        k = rng.choice(list(MIX), p=list(MIX.values()))
        taken.append((x, z, 11 if k != "oak" else 20))
        d = np.hypot(x - 0.6, z - 12)
        l = 0 if d < 28 else 1 if d < 60 else 2
        put.setdefault((k, rng.integers(variants), l), []).append(
            (xf(x, z, rng.uniform(0, 6.28), rng.uniform(0.85, 1.12)), rng.uniform(0.82, 1.12))
        )
        if len(taken) > trees:
            break
    for (k, v, l), xs in put.items():
        r.put(k, pool[k][v][l], [a for a, _ in xs], [b for _, b in xs])
    r.draw(
        (0.7, 1.65, 12),
        (-0.2, 3.0, -10),
        (1600, 900),
        fov=68,
        sun=(0.45, 0.62, -0.42),
        fog=0.013,
        rad=48,
        ctr=(0, 6, -22),
    ).save(path, quality=88)
