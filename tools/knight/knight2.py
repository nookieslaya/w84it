"""One knight, 5 NEW AI animation styles -- episode 2 (w84itclips reel, 18 s, 9:16).

Same knight, walk, page layout, collage and CTA as knight.py (imported from it); five new
styles with a reactive world: paper cut-out, halftone comic, neon synthwave, stained glass,
ukiyo-e (+ bonus ukiyo-e snow night tile).

Render:  python3 music2.py && python3 knight2.py
         ffmpeg -i video2.mp4 -i music2.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest out.mp4
Test frames:  python3 knight2.py 1.0 3.6 7.1      (writes test2_*.jpg)
"""
import math, sys, os, subprocess
import numpy as np, cv2
import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import knight as K
from knight import (surf, to_np, np_surf, rrect, chaikin, ell, walk_pose, path, bbox, mul, noise_tex,
                    ease, rounded_mask, stars_bg, cta, knight_parts,
                    W, H, FPS, NF, PW, PH, PX, PY, GY, HIPX, HIPY, KS, SW, GOLDT)

TAU = 2 * math.pi
SEGS = [(0.0, 2.5, "paper", "Paper Cutout"), (2.5, 5.5, "comic", "Comic Book"), (5.5, 8.5, "synth", "Synthwave"),
        (8.5, 12.0, "glass", "Stained Glass"), (12.0, 15.5, "ukiyo", "Ukiyo-e")]
STEP = {"paper": 12, "comic": 15, "synth": 30, "glass": 24, "ukiyo": 15, "ukiyo2": 15}
# collage tiles: (style, x, y, event time at collage start) -- each tile replays its key moment
TILE_W, TILE_H = K.TILE_W, K.TILE_H
TILES = [("paper", 135, 250, 0.95), ("comic", 415, 250, 0.65), ("synth", 695, 250, 1.05),
         ("glass", 135, 1075, 2.05), ("ukiyo", 415, 1075, None), ("ukiyo2", 695, 1075, 0.6)]


def clamp01(x): return max(0.0, min(1.0, x))


def win(ev, a, b, fi=0.06, fo=0.12):
    """0..1 envelope that is 1 inside [a, b] with fades"""
    if ev < a or ev > b: return 0.0
    return min(1.0, (ev - a) / fi if fi else 1.0, (b - ev) / fo if fo else 1.0)


def bp(P, pt):
    """knight body coords -> panel coords"""
    return np.array([HIPX + pt[0] * KS, HIPY + P["bob"] + pt[1] * KS])


def circ(c, x, y, r):
    c.new_sub_path(); c.arc(x, y, r, 0, TAU)


def poly(c, pts, close=True):
    pts = np.asarray(pts, float)
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    if close: c.close_path()


def stroke_line(c, pts, col, lw, a=1.0):
    poly(c, pts, False); c.set_source_rgba(*col, a); c.set_line_width(lw); c.stroke()


# =============================== knight poses ================================
UP = (1.25, 2.55, 0.12)          # shield raised in front of the face
HIGH = (1.9, 2.9, 0.25)          # shield raised high
S_LOW = (0.25, 0.7, 1.15)        # sword low, forward
S_MID = (1.5, 2.0, -0.5)
S_UP = (2.6, 2.95, -1.3)         # sword up after an upward slash
S_POINT = (1.9, 2.25, -0.75)     # sword pointing up-forward
POSE_KEYS = {
    "paper": {"shield": [(1.55, None), (1.75, UP), (2.3, UP), (2.65, None)]},
    "comic": {"shield": [(0.72, None), (0.92, UP), (1.5, UP), (1.8, None)]},
    "synth": {"shield": [(0.4, None), (0.6, UP), (1.0, UP), (1.2, None)],
              "sword": [(1.1, None), (1.32, S_LOW), (1.5, S_MID), (1.6, S_UP), (2.1, S_UP), (2.5, None)]},
    "glass": {"shield": [(2.25, None), (2.45, HIGH), (3.0, HIGH), (3.35, None)]},
    "ukiyo": {"shield": [(0.8, None), (0.98, UP), (1.45, UP), (1.75, None)],
              "sword": [(2.15, None), (2.5, S_POINT), (99, S_POINT)]},
}


def interp(keys, ev, dflt):
    if ev <= keys[0][0]: v = keys[0][1]; return v
    if ev >= keys[-1][0]: v = keys[-1][1]; return v
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t0 <= ev < t1:
            a = v0 if v0 is not None else dflt; b = v1 if v1 is not None else dflt
            u = (ev - t0) / (t1 - t0)
            u = u if t1 - t0 < 0.15 else ease(u)          # fast strikes are linear, holds are eased
            return tuple(x + (y - x) * u for x, y in zip(a, b))


def pose(style, t, ev):
    P = walk_pose(TAU * t / 1.05)
    dflt = {"shield": (P["arm"], P["arm"] + 0.9, P["arm"] * .5),
            "sword": (0.7, 1.55, -0.42 + 0.04 * math.sin(P["ph"] * 2))}
    for k, keys in POSE_KEYS.get(style, {}).items():
        v = interp(keys, ev, dflt[k])
        if v is not None: P[k] = v
    return P


def sword_geo(P):
    ua, fa, ang = P.get("sword", (0.7, 1.55, -0.42 + 0.04 * math.sin(P["ph"] * 2)))
    el = np.array([-10.0, -150]) + 58 * np.array([math.sin(ua), math.cos(ua)])
    hd = el + 54 * np.array([math.sin(fa), math.cos(fa)])
    return hd, np.array([math.cos(ang), math.sin(ang)])


def crest(P):
    a, fa2, _ = P.get("shield", (P["arm"], P["arm"] + 0.9, 0))
    el = np.array([4.0, -146]) + 60 * np.array([math.sin(a), math.cos(a)])
    hd = el + 56 * np.array([math.sin(fa2), math.cos(fa2)])
    return (el + hd) / 2 + [16, 6]


# =============================== knight painters =============================
BASES = {"steel": K.STEEL, "dsteel": K.DSTEEL, "gold": K.GOLD, "navy": K.NAVY, "dnavy": K.DNAVY,
         "leather": K.LEATHER, "silver": K.SILVER, "plume": K.PLUME, "visor": K.VISOR}
_CLS = {}


def classify(col):
    if col in _CLS: return _CLS[col]
    cn = np.array(col); best = (1e9, None, 1)
    for nm, b in BASES.items():
        b = np.array(b); k = float(cn @ b / (b @ b)); e = float(np.sum((cn - k * b) ** 2)) + 0.02 * abs(1 - k)
        if e < best[0]: best = (e, nm, k)
    _CLS[col] = (best[1], best[2]); return _CLS[col]


PAL = {
    "paper": {"steel": (.80, .82, .86), "dsteel": (.52, .55, .62), "gold": (.97, .77, .32), "navy": (.22, .33, .62),
              "dnavy": (.13, .19, .38), "leather": (.56, .37, .22), "silver": (.98, .97, .94), "plume": (.32, .52, .90), "visor": (.10, .10, .13)},
    "comic": {"steel": (.74, .80, .90), "dsteel": (.45, .50, .62), "gold": (1.0, .80, .20), "navy": (.15, .30, .72),
              "dnavy": (.10, .17, .45), "leather": (.62, .34, .16), "silver": (1, 1, 1), "plume": (.20, .48, 1.0), "visor": (.04, .04, .06)},
    "synth": {"steel": (.25, .90, 1.0), "dsteel": (.20, .65, 1.0), "gold": (1.0, .80, .28), "navy": (1.0, .22, .78),
              "dnavy": (.75, .15, .70), "leather": (1.0, .45, .15), "silver": (.92, .96, 1.0), "plume": (.50, .45, 1.0), "visor": (.45, 1.0, 1.0)},
    "glass": {"steel": (.58, .70, .90), "dsteel": (.40, .48, .70), "gold": (1.0, .70, .18), "navy": (.14, .26, .80),
              "dnavy": (.10, .16, .55), "leather": (.66, .30, .14), "silver": (.98, .96, .86), "plume": (.22, .50, 1.0), "visor": (.07, .06, .10)},
    "ukiyo": {"steel": (.74, .76, .74), "dsteel": (.50, .53, .56), "gold": (.84, .62, .26), "navy": (.18, .24, .42),
              "dnavy": (.11, .14, .27), "leather": (.50, .31, .19), "silver": (.95, .93, .86), "plume": (.16, .36, .62), "visor": (.10, .10, .15)},
}
PAL["ukiyo2"] = PAL["ukiyo"]
INK = (.05, .04, .07)
LEAD = (.06, .06, .08)
UINK = (.12, .11, .20)


def _dots():
    s = surf(6, 6); c = cairo.Context(s); c.set_source_rgba(0, 0, 0, .62); circ(c, 3, 3, 1.75); c.fill()
    p = cairo.SurfacePattern(s); p.set_extend(cairo.EXTEND_REPEAT)
    p.set_matrix(cairo.Matrix.init_rotate(0.785)); return p, s


DOTS, _DOTS_S = _dots()


def paint(c, kind, pts, col, idx, style):
    nm, k = classify(col)
    x0, y0, x1, y1 = bbox(pts)
    if style == "paper":
        pc = mul(PAL["paper"][nm], k)
        path(c, pts + [2.0, 2.6]); c.set_source_rgba(.10, .07, .05, .30); c.fill()
        path(c, pts); c.set_source_rgb(*pc); c.fill()
    elif style == "comic":
        pc = mul(PAL["comic"][nm], k ** .5)
        path(c, pts); c.set_source_rgb(*pc); c.fill_preserve()
        c.save(); c.clip()
        g = cairo.LinearGradient(x0, y0, x1, y1)
        g.add_color_stop_rgba(0, 0, 0, 0, 0); g.add_color_stop_rgba(.5, 0, 0, 0, 0)
        g.add_color_stop_rgba(.52, 0, 0, 0, 1); g.add_color_stop_rgba(1, 0, 0, 0, 1)
        c.set_source(DOTS); c.mask(g)
        if kind in ("metal", "silver", "gold"):
            c.set_source_rgba(1, 1, 1, .9)
            c.move_to(x0 + (x1 - x0) * .16, y0); c.line_to(x0 + (x1 - x0) * .30, y0); c.line_to(x0, y0 + (y1 - y0) * .42); c.line_to(x0, y0 + (y1 - y0) * .28); c.close_path(); c.fill()
        c.restore()
        path(c, pts); c.set_source_rgb(*INK); c.set_line_width(3.0); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    elif style == "synth":
        neon = PAL["synth"][nm]
        if kind == "dark" and nm == "visor":
            path(c, pts); c.set_source_rgb(*neon); c.fill(); return
        g = cairo.LinearGradient(0, y0, 0, y1)
        g.add_color_stop_rgb(0, *[.05 + v * .42 * k for v in neon]); g.add_color_stop_rgb(1, *[.02 + v * .05 for v in neon])
        path(c, pts); c.set_source(g); c.fill()
        if kind != "dark":
            path(c, pts); c.set_source_rgb(*mul(neon, max(.75, min(1.2, k)))); c.set_line_width(1.9); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    elif style == "glass":
        gc = mul(PAL["glass"][nm], k ** .7)
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        g = cairo.RadialGradient(cx - w * .18, cy - h * .2, 1, cx, cy, max(w, h) * .75)
        g.add_color_stop_rgb(0, *mul(gc, 1.5)); g.add_color_stop_rgb(.55, *gc); g.add_color_stop_rgb(1, *mul(gc, .55))
        path(c, pts); c.set_source(g); c.fill()
        if w * h > 2200 and kind != "dark":
            r = np.random.default_rng(idx + 7)
            c.save(); path(c, pts); c.clip(); c.set_source_rgb(*LEAD); c.set_line_width(1.8)
            for j in range(2 if w * h < 9000 else 3):
                c.move_to(x0 + w * r.uniform(-.1, .5), y0 + h * r.uniform(0, 1)); c.line_to(x0 + w * r.uniform(.5, 1.1), y0 + h * r.uniform(0, 1)); c.stroke()
            c.restore()
        path(c, pts); c.set_source_rgb(*LEAD); c.set_line_width(3.0); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    else:  # ukiyo, ukiyo2
        uc = mul(PAL["ukiyo"][nm], k ** .6)
        g = cairo.LinearGradient(0, y0, 0, y1); g.add_color_stop_rgb(0, *mul(uc, 1.12)); g.add_color_stop_rgb(1, *mul(uc, .86))
        path(c, pts); c.set_source(g); c.fill()
        jp = pts + np.random.default_rng(idx).normal(0, .55, pts.shape)
        path(c, jp); c.set_source_rgb(*UINK); c.set_line_width(2.2); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()


def pins(c, P):
    """brass split pins at the joints: the paper puppet look"""
    a = P["a1"]; knee = np.array([8.0, 2.0]) + 92 * np.array([math.sin(a), math.cos(a)]) + [6, 0]
    sa = P.get("shield", (P["arm"],))[0]
    elb = np.array([4.0, -146]) + 60 * np.array([math.sin(sa), math.cos(sa)])
    for p in (knee, elb, np.array([-6.0, -156])):
        c.set_source_rgba(0, 0, 0, .3); circ(c, p[0] + 1.5, p[1] + 2, 5.2); c.fill()
        c.set_source_rgb(.80, .60, .22); circ(c, p[0], p[1], 5.2); c.fill()
        c.set_source_rgb(.98, .86, .50); circ(c, p[0] - 1.4, p[1] - 1.4, 2.0); c.fill()


def draw_knight(c, P, style):
    c.save(); c.translate(HIPX, HIPY + P["bob"]); c.scale(KS, KS)
    for idx, (kind, pts, col) in enumerate(knight_parts(P)):
        paint(c, kind, pts, col, idx, style)
    if style == "paper": pins(c, P)
    c.restore()


# =============================== shared helpers ==============================
def layer(h=PH, w=SW):
    s = surf(w, h); return s, cairo.Context(s)


def finish(s):
    return to_np(s)


def bloom(img, thresh, strength, sigma=5.0):
    small = cv2.resize(img, (PW // 4, PH // 4), interpolation=cv2.INTER_AREA)
    b = cv2.subtract(small, np.full_like(small, thresh))
    b = cv2.GaussianBlur(b, (0, 0), sigma)
    b = cv2.resize(b, (PW, PH), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(img, 1.0, b, strength, 0)


_yy, _xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
VIG = (1 - 0.42 * (((_xx - PW / 2) / (PW * .62)) ** 2 + ((_yy - PH * .48) / (PH * .62)) ** 2)).clip(.45, 1)[..., None]
GRAIN = [np.random.default_rng(100 + i).normal(0, 1, (PH, PW, 1)).astype(np.float32) for i in range(6)]


def finish_panel(img, q, vig=1.0, grain=5.0):
    f = img.astype(np.float32)
    if vig: f *= (1 - (1 - VIG) * vig)
    if grain: f += GRAIN[int(q * 30) % 6] * grain
    return f.clip(0, 255).astype(np.uint8)


def shake(img, amt, ev, seed=0):
    if amt < .3: return img
    r = np.random.default_rng(int(ev * 60) + seed)
    M = np.float32([[1, 0, r.uniform(-amt, amt)], [0, 1, r.uniform(-amt, amt)]])
    return cv2.warpAffine(img, M, (PW, PH), borderMode=cv2.BORDER_REFLECT)


def text_outline(c, txt, x, y, size, fill, stroke, lw, rot=0.0, scale=1.0, shadow=None):
    if scale < .02: return
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(scale, scale)
    c.select_font_face("Poppins", 1, 1); c.set_font_size(size)
    e = c.text_extents(txt); tx, ty = -e[2] / 2 - e[0], e[3] / 2
    if shadow:
        c.move_to(tx + 6, ty + 6); c.text_path(txt); c.set_source_rgb(*shadow); c.fill()
    c.move_to(tx, ty); c.text_path(txt)
    c.set_source_rgb(*stroke); c.set_line_width(lw); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke_preserve()
    c.set_source_rgb(*fill); c.fill()
    c.restore()


def burst(c, x, y, R, n, fill, rng, rot=0.0, scale=1.0, lw=5):
    if scale < .02: return
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(scale, scale)
    pts = []
    for i in range(2 * n):
        a = i / (2 * n) * TAU; r = R * (1 if i % 2 == 0 else .68) * rng.uniform(.9, 1.1)
        pts.append((r * math.cos(a) * 1.25, r * math.sin(a)))
    poly(c, pts); c.set_source_rgb(*fill); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(lw); c.stroke()
    c.restore()


# =============================== 1. PAPER CUT-OUT ============================
PFIB = (noise_tex(PH, SW, 0.7, 31, 0.035) * noise_tex(PH, SW, 6, 32, 0.035)).astype(np.float32)
KFIB = noise_tex(PH, PW, 0.7, 35, 0.028).astype(np.float32)


def paper_finish(s):
    a = to_np(s); al = a[..., 3].astype(np.float32) / 255
    sh = cv2.GaussianBlur(al, (0, 0), 4.5); sh = np.roll(np.roll(sh, 8, 0), 6, 1) * .42
    ra = al + sh * (1 - al)
    rgb = a[..., :3].astype(np.float32) * PFIB[:, :a.shape[1], None]
    return np.dstack([rgb, ra * 255]).clip(0, 255).astype(np.uint8)


def pf(c, pts, col, sh=(3, 4), sa=.28):
    pts = np.asarray(pts, float)
    poly(c, pts + sh); c.set_source_rgba(.08, .06, .05, sa); c.fill()
    poly(c, pts); c.set_source_rgb(*col); c.fill()


def pcirc(c, x, y, r, col, sh=(3, 4), sa=.28):
    circ(c, x + sh[0], y + sh[1], r); c.set_source_rgba(.08, .06, .05, sa); c.fill()
    circ(c, x, y, r); c.set_source_rgb(*col); c.fill()


def pine(c, x, base, h, col):
    pf(c, [(x - 7, base), (x - 7, base - h * .25), (x + 7, base - h * .25), (x + 7, base)], (.44, .30, .19))
    for i in range(3):
        w = h * (.40 - i * .085); yb = base - h * .16 - i * h * .23; yt = yb - h * .40
        n = 7; bot = [(x - w + 2 * w * j / n, yb + (6 if j % 2 else 0)) for j in range(n + 1)]
        pf(c, [(x, yt)] + bot[::-1] + [(x - w, yb)], mul(col, 1 + .07 * i))


def round_tree(c, x, base, h, col, rng):
    pf(c, [(x - 9, base), (x - 6, base - h * .55), (x + 6, base - h * .55), (x + 9, base)], (.42, .28, .18))
    for dx, dy, r in ((-h * .16, -h * .62, h * .2), (h * .15, -h * .66, h * .19), (0, -h * .82, h * .22)):
        pcirc(c, x + dx, base + dy, r, col)
    circ(c, x - h * .06, base - h * .88, h * .09); c.set_source_rgba(*mul(col, 1.25), .8); c.fill()


def mushroom(c, x, base, s):
    pf(c, [(x - 4 * s, base), (x - 3 * s, base - 14 * s), (x + 3 * s, base - 14 * s), (x + 4 * s, base)], (.96, .92, .82), sh=(2, 2))
    pts = [(x + 13 * s * math.cos(a), base - 13 * s - 11 * s * math.sin(a)) for a in np.linspace(0, math.pi, 14)]
    pf(c, pts, (.86, .26, .22), sh=(2, 3))
    for dx, dy in ((-5, -19), (4, -21), (0, -15)):
        circ(c, x + dx * s, base + dy * s, 1.8 * s); c.set_source_rgb(.98, .95, .88); c.fill()


def paper_cloud(c, x, y, s):
    cs = [(-40, 0, 26), (-12, -14, 32), (22, -8, 28), (46, 4, 20), (0, 8, 26)]
    for dx, dy, r in cs: circ(c, x + dx * s + 4, y + dy * s + 5, r * s); c.set_source_rgba(.1, .08, .06, .18); c.fill()
    for dx, dy, r in cs: circ(c, x + dx * s, y + dy * s, r * s); c.set_source_rgb(.98, .95, .87); c.fill()


def bg_paper():
    rng = np.random.default_rng(41)
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, PH)
    for o, col in ((0, (.15, .34, .42)), (.42, (.48, .70, .66)), (.66, (.93, .86, .66)), (1, (.98, .78, .55))): g.add_color_stop_rgb(o, *col)
    c.set_source(g); c.paint()
    for i in range(26):
        x, y, r = rng.uniform(10, PW - 10), rng.uniform(20, 330), rng.uniform(3, 6)
        poly(c, [(x, y - r), (x + r * .3, y - r * .3), (x + r, y), (x + r * .3, y + r * .3), (x, y + r), (x - r * .3, y + r * .3), (x - r, y), (x - r * .3, y - r * .3)])
        c.set_source_rgba(.99, .95, .80, .9); c.fill()
    pcirc(c, 405, 205, 56, (.99, .95, .82), sh=(6, 7), sa=.22)
    for dx, dy, r in ((-18, -10, 9), (14, 12, 12), (10, -22, 6)):
        circ(c, 405 + dx, 205 + dy, r); c.set_source_rgb(.95, .89, .74); c.fill()
    paper_cloud(c, 120, 260, 1.1); paper_cloud(c, 420, 330, .8)
    skyA = to_np(sky).astype(np.float32); skyA[..., :3] *= PFIB[:, :PW, None]
    far, c = layer()
    pts = [(x, 640 + 40 * math.sin(x / 170) + 24 * math.sin(x / 63)) for x in range(0, SW + 20, 20)] + [(SW, PH), (0, PH)]
    for x in np.arange(30, SW, 110): round_tree(c, x + rng.uniform(-20, 20), 655 + 30 * math.sin(x / 170), rng.uniform(70, 110), (.50, .69, .56), rng)
    pf(c, pts, (.62, .78, .64))
    mid1, c = layer()
    for x in np.arange(0, SW, 75): pine(c, x + rng.uniform(-15, 15), 770, rng.uniform(210, 330), (.30, .52, .45))
    pf(c, [(x, 748 + 10 * math.sin(x / 90)) for x in range(0, SW + 20, 20)] + [(SW, PH), (0, PH)], (.40, .60, .48))
    mid2, c = layer()
    for i, x in enumerate(np.arange(20, SW, 190)):
        xx = x + rng.uniform(-30, 30)
        if i % 2: round_tree(c, xx, 822, rng.uniform(330, 400), (.24, .48, .34), rng)
        else: pine(c, xx, 822, rng.uniform(400, 500), (.17, .40, .35))
    pf(c, [(x, 808 + 8 * math.sin(x / 60)) for x in range(0, SW + 20, 20)] + [(SW, PH), (0, PH)], (.30, .50, .33))
    for x in np.arange(50, SW, 230): mushroom(c, x + rng.uniform(-30, 30), 818, rng.uniform(1.0, 1.5))
    grd, c = layer()
    top = []
    for j, x in enumerate(range(0, SW + 14, 14)): top.append((x, GY - 10 - (12 if j % 2 else 0) - 3 * math.sin(x / 50)))
    pf(c, top + [(SW, PH), (0, PH)], (.50, .69, .35), sh=(0, -3), sa=.2)
    pf(c, [(x, GY + 42 + 8 * math.sin(x / 80)) for x in range(0, SW + 20, 20)] + [(SW, PH), (0, PH)], (.40, .57, .28))
    for x in np.arange(20, SW, 60):
        fx, fy = x + rng.uniform(0, 40), rng.uniform(GY + 8, GY + 36)
        col = [(.98, .62, .70), (.99, .88, .40), (.96, .96, .92)][int(rng.integers(0, 3))]
        for k in range(5):
            a = k / 5 * TAU; pcirc(c, fx + 4.5 * math.cos(a), fy + 4.5 * math.sin(a), 3.6, col, sh=(1, 1.5), sa=.2)
        circ(c, fx, fy, 2.4); c.set_source_rgb(.95, .65, .2); c.fill()
    for x in np.arange(80, SW, 170):
        sx, sy = x + rng.uniform(-30, 30), rng.uniform(GY + 60, 930)
        pf(c, ell(sx, sy, rng.uniform(16, 26), rng.uniform(9, 13), 0, 12), (.62, .62, .60))
    front, c = layer()
    for x in np.arange(0, SW, 70):
        bx = x + rng.uniform(0, 40); col = (.20, .38, .24) if rng.uniform() < .6 else (.26, .46, .26)
        for k in range(5):
            hx = bx + k * 7; hh = rng.uniform(30, 64)
            pf(c, [(hx - 6, PH + 2), (hx + rng.uniform(-14, 14), PH - hh), (hx + 6, PH + 2)], col, sh=(2, 3), sa=.3)
    layers = [dict(img=paper_finish(far), sp=12), dict(img=paper_finish(mid1), sp=34, sway=.010, base=770),
              dict(img=paper_finish(mid2), sp=68, sway=.016, base=822), dict(img=paper_finish(grd), sp=140)]
    return dict(sky=skyA.clip(0, 255).astype(np.uint8), layers=layers, front=[dict(img=paper_finish(front), sp=210)])


def bush(c, x, y, r, col, dx=0.0):
    for ox, oy, rr in ((-.55, -.25, .62), (.5, -.3, .66), (0, -.62, .7), (-.2, .05, .7), (.45, .08, .6)):
        pcirc(c, x + ox * r + dx * (1 - oy), y + oy * r, rr * r, mul(col, 1 + .08 * oy), sh=(4, 5), sa=.3)
    circ(c, x - .25 * r + dx, y - .75 * r, .22 * r); c.set_source_rgba(*mul(col, 1.3), .7); c.fill()


def paper_bird(c, x, y, s, flap, col, face=1):
    c.save(); c.translate(x, y); c.scale(s * face, s)
    wing_far = [(-4, -1), (6, -1), (-1, -22 * flap)]
    wing = [(-6, -1), (8, -1), (2, -26 * flap)]
    pf(c, wing_far, mul(col, .8), sh=(2, 3), sa=.25)
    pf(c, [(-16, 2), (14, -3), (22, -7), (19, 1), (8, 7), (-6, 6), (-26, -5), (-21, 4)], col, sh=(2, 3), sa=.25)
    pf(c, wing, mul(col, 1.05), sh=(2, 3), sa=.25)
    circ(c, 15, -3, 1.4); c.set_source_rgb(.1, .1, .1); c.fill()
    c.restore()


def paper_wolf(c, x, y, sx, run):
    """paper wolf facing left in local coords (feet at y=0)"""
    c.save(); c.translate(x, y); c.scale(sx * 1.3, 1.3)
    grey, dg, cream = (.56, .58, .64), (.40, .42, .50), (.90, .88, .82)
    for lx, ph in ((-28, 0), (-12, math.pi), (32, math.pi * .5), (46, math.pi * 1.5)):
        a = .55 * math.sin(run + ph)
        foot = (lx + 40 * math.sin(a), -2 + 4 * (1 - math.cos(a)))
        pf(c, [(lx - 6, -34), (lx + 6, -34), (foot[0] + 5, foot[1]), (foot[0] - 7, foot[1])], dg, sh=(2, 3))
    pf(c, [(55, -52), (88, -74), (106, -66), (84, -46), (58, -36)], grey)
    pf(c, chaikin([(-44, -62), (0, -70), (46, -64), (62, -44), (54, -26), (-34, -26), (-50, -42)], 1), grey)
    pf(c, [(-48, -50), (-30, -30), (-8, -26), (-42, -28)], cream, sh=(2, 2))
    pf(c, [(-36, -64), (-50, -86), (-58, -110), (-64, -88), (-90, -82), (-108, -70), (-100, -60), (-72, -52), (-46, -44)], grey)
    pf(c, [(-54, -92), (-57, -104), (-61, -90)], (.85, .62, .62), sh=(1, 1))
    circ(c, -74, -76, 4); c.set_source_rgb(1, 1, 1); c.fill(); circ(c, -75, -76, 2); c.set_source_rgb(.1, .1, .1); c.fill()
    circ(c, -106, -68, 3); c.set_source_rgb(.12, .12, .14); c.fill()
    c.restore()


def back_paper(c, st):
    ev = st["qe"]
    # bush 1 (birds) and bush 2 (wolf) move with the ground
    b1x = 445 - 140 * ev; b2x = 652 - 140 * ev
    shake1 = 5 * math.sin(ev * 70) * math.exp(-max(0, ev - .45) * 7) if ev > .45 else 0
    bush(c, b1x, GY - 8, 54, (.20, .44, .30), shake1)
    # wolf: peeks 1.35-1.55, flips like a card 1.8-2.0, then runs off to the right
    wy = GY - 4
    if ev < 1.85:
        rise = ease((ev - 1.3) / .25)
        if rise > 0:
            paper_wolf(c, b2x + 10, wy + 120 - 112 * rise + 3 * math.sin(ev * 8), 1, 0)
    shake2 = 4 * math.sin(ev * 60) * math.exp(-max(0, ev - 1.8) * 6) if ev > 1.8 else 0
    bush(c, b2x, GY - 6, 58, (.18, .40, .28), shake2)
    st["b1x"] = b1x; st["b2x"] = b2x


def front_paper(c, st):
    ev = st["qe"]; b2x = st["b2x"]
    if ev >= 1.85:
        u = ev - 1.85
        sx = math.cos(math.pi * min(1, u / .2))
        sx = math.copysign(max(abs(sx), .08), sx)
        hop = 40 * abs(math.sin(u * 9)) if u > .2 else 50 * (u / .2)
        paper_wolf(c, b2x + 10 + 560 * max(0, u - .15) ** 1.15, GY - 4 - hop + 40 * max(0, .2 - u), sx, u * 18)
    # birds burst from bush 1 at 0.5 s
    r = np.random.default_rng(5)
    for i in range(9):
        vx, vy, s0 = r.uniform(90, 330), r.uniform(-560, -380), r.uniform(.9, 1.25)
        col = [(.98, .97, .93), (.70, .86, .96), (.99, .92, .64)][i % 3]
        ti = ev - .5 - i * .035
        if ti <= 0: continue
        x = st["b1x"] + r.uniform(-20, 40) + vx * ti + 14 * math.sin(ti * 6 + i)
        y = GY - 50 + vy * ti + 90 * ti * ti
        paper_bird(c, x, y, 1.75 * s0 * (1 + .25 * ti), math.sin(ti * 30 + i * 1.7), col, 1 if vx > 60 else -1)
    # drifting paper leaves
    for i in range(9):
        r2 = np.random.default_rng(60 + i)
        x = (r2.uniform(0, PW) - ev * r2.uniform(40, 90) + 30 * math.sin(ev * 2 + i)) % (PW + 40) - 20
        y = (r2.uniform(0, PH) + ev * r2.uniform(60, 110)) % PH
        a = ev * r2.uniform(1, 3) + i
        c.save(); c.translate(x, y); c.rotate(a)
        pf(c, [(-9, 0), (0, -4), (9, 0), (0, 4)], [(.95, .62, .25), (.60, .78, .36), (.92, .45, .30)][i % 3], sh=(2, 3), sa=.22)
        c.restore()


def knight_paper(c, st):
    P = st["P"]; rng = st["rng"]
    ks = surf(PW, PH); kc = cairo.Context(ks)
    kc.translate(rng.uniform(-1, 1), rng.uniform(-1, 1))
    draw_knight(kc, P, "paper")
    k = to_np(ks).astype(np.float32); k[..., :3] *= KFIB[..., None]
    al = k[..., 3] / 255
    sh = cv2.GaussianBlur(al, (0, 0), 5); sh = np.roll(np.roll(sh, 9, 0), 7, 1) * .38
    out = np.dstack([k[..., :3], (al + sh * (1 - al)) * 255]).clip(0, 255).astype(np.uint8)
    c.save(); c.translate(HIPX + 10, GY + 4); c.scale(1, .16); circ(c, 0, 0, 90); c.restore(); c.set_source_rgba(.1, .08, .05, .25); c.fill()
    s2, _keep = np_surf(out); c.set_source_surface(s2); c.paint()


def post_paper(img, st):
    g = np.array([.97, 1.0, 1.03], np.float32)   # warm grade (BGR)
    img = (img.astype(np.float32) * g).clip(0, 255).astype(np.uint8)
    return finish_panel(img, st["q"], vig=.8, grain=3)


# =============================== 2. COMIC BOOK ===============================
def halftone_fill(c, x0, y0, x1, y1, col, rfun, step=9):
    c.set_source_rgb(*col)
    for j, y in enumerate(np.arange(y0, y1, step)):
        for x in np.arange(x0 + (step / 2 if j % 2 else 0), x1, step):
            r = rfun(x, y)
            if r > .3: circ(c, x, y, r); c.fill()


def bg_comic():
    rng = np.random.default_rng(51)
    sky, c = layer(PH, PW)
    c.set_source_rgb(1.0, .88, .58); c.paint()
    halftone_fill(c, 0, 0, PW, 720, (.88, .24, .18), lambda x, y: 5.0 * clamp01(1 - y / 640) ** .8)
    for sx, sw in ((70, .9), (300, 1.25), (500, .8)):     # comic smoke columns
        cs = [(sx + 28 * math.sin(k * .8) * sw + k * 12 * sw, 720 - k * 68, (30 + k * 7) * sw) for k in range(11)]
        for x, y, r in cs: circ(c, x, y, r + 3.5); c.set_source_rgb(*INK); c.fill()
        for x, y, r in cs: circ(c, x, y, r); c.set_source_rgb(.36, .32, .40); c.fill()
        for x, y, r in cs: circ(c, x - r * .25, y - r * .25, r * .55); c.set_source_rgb(.48, .44, .52); c.fill()
    far, c = layer()
    fires = []
    x = 0
    while x < SW:
        tw = rng.uniform(60, 80); th = rng.uniform(260, 360)
        wall_h = rng.uniform(170, 210); ww = rng.uniform(120, 170)
        # wall with crenellations
        wpts = [(x + tw, 730), (x + tw, 730 - wall_h)]
        for k in range(int(ww // 26)):
            bx = x + tw + k * 26
            wpts += [(bx, 730 - wall_h), (bx, 730 - wall_h - 18), (bx + 14, 730 - wall_h - 18), (bx + 14, 730 - wall_h)]
        wpts += [(x + tw + ww, 730 - wall_h), (x + tw + ww, 730)]
        poly(c, wpts); c.set_source_rgb(.58, .50, .60); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(3); c.stroke()
        # tower
        tp = [(x, 730), (x, 730 - th), (x + tw, 730 - th), (x + tw, 730)]
        poly(c, tp); c.set_source_rgb(.66, .58, .66); c.fill_preserve()
        c.save(); c.clip(); halftone_fill(c, x + tw * .55, 730 - th, x + tw, 730, (.30, .24, .34), lambda a, b: 2.4, 7); c.restore()
        poly(c, tp); c.set_source_rgb(*INK); c.set_line_width(3); c.stroke()
        roof = [(x - 10, 730 - th), (x + tw / 2, 730 - th - tw * 1.1), (x + tw + 10, 730 - th)]
        poly(c, roof); c.set_source_rgb(.82, .22, .20); c.fill_preserve(); c.set_source_rgb(*INK); c.stroke()
        for k in range(2):
            wy = 730 - th + 60 + k * 90
            poly(c, [(x + tw / 2 - 6, wy), (x + tw / 2 + 6, wy), (x + tw / 2 + 6, wy + 30), (x + tw / 2 - 6, wy + 30)])
            c.set_source_rgb(1, .7, .2); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(2); c.stroke()
        if rng.uniform() < .7: fires.append((x + tw + ww * rng.uniform(.3, .7), 730 - wall_h - 16))
        x += tw + ww
    mid, c = layer()
    yb = 700; c.set_line_width(3)
    pts = [(0, GY)]
    for xx in range(0, SW, 92): pts += [(xx, yb), (xx, yb - 38), (xx + 52, yb - 38), (xx + 52, yb)]
    pts += [(SW, yb), (SW, GY)]
    poly(c, pts); c.set_source_rgb(.76, .68, .62); c.fill_preserve(); c.set_source_rgb(*INK); c.stroke()
    c.save(); poly(c, pts); c.clip()
    halftone_fill(c, 0, yb + 60, SW, GY, (.42, .34, .36), lambda a, b: 3.0 * clamp01((b - yb - 60) / 80), 8)
    c.set_source_rgb(*INK); c.set_line_width(2)
    for j, yy in enumerate(range(yb, GY, 34)):
        c.move_to(0, yy); c.line_to(SW, yy); c.stroke()
        for xx in range((j % 2) * 30, SW, 60): c.move_to(xx, yy); c.line_to(xx, yy + 34); c.stroke()
    c.restore()
    for xx in np.arange(150, SW, 400):        # red pennants (no emblems)
        c.set_source_rgb(*INK); c.set_line_width(4); c.move_to(xx, yb - 38); c.line_to(xx, yb - 190); c.stroke()
        poly(c, [(xx, yb - 188), (xx + 70, yb - 168), (xx, yb - 146)]); c.set_source_rgb(.85, .18, .18); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(3); c.stroke()
    grd, c = layer()
    poly(c, [(0, GY - 14), (SW, GY - 14), (SW, PH), (0, PH)]); c.set_source_rgb(.60, .52, .48); c.fill()
    halftone_fill(c, 0, GY + 20, SW, PH, (.38, .30, .30), lambda a, b: 3.2 * clamp01((b - GY - 20) / 100), 8)
    c.set_source_rgb(*INK); c.set_line_width(4); c.move_to(0, GY - 14); c.line_to(SW, GY - 14); c.stroke()
    c.set_line_width(2.2)
    for j, yy in enumerate((GY + 18, GY + 62)):
        c.move_to(0, yy); c.line_to(SW, yy); c.stroke()
        for xx in range((j % 2) * 55, SW, 110): c.move_to(xx, yy - (32 if j == 0 else 44)); c.line_to(xx, yy); c.stroke()
    for xx in np.arange(60, SW, 150):         # arrows stuck in the floor
        ax = xx + rng.uniform(-30, 30); ay = GY + rng.uniform(-6, 30); a = rng.uniform(-2.5, -2.0)
        u = np.array([math.cos(a), math.sin(a)])
        stroke_line(c, [(ax, ay), (ax + u[0] * 54, ay + u[1] * 54)], INK, 3.5)
        t2 = np.array([ax, ay]) + u * 54; n = np.array([-u[1], u[0]])
        poly(c, [t2, t2 - u * 14 + n * 7, t2 - u * 6, t2 - u * 14 - n * 7]); c.set_source_rgb(.9, .2, .2); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(1.5); c.stroke()
    return dict(sky=to_np(sky), layers=[dict(img=to_np(far), sp=14), dict(img=to_np(mid), sp=52), dict(img=to_np(grd), sp=140)],
                front=[], fires=fires)


def arrow(c, x, y, ang, s, speed_lines=True):
    u = np.array([math.cos(ang), math.sin(ang)]); n = np.array([-u[1], u[0]]); p = np.array([x, y])
    if speed_lines:
        for k, off in enumerate((-7, 7)):
            stroke_line(c, [p - u * (70 * s) + n * off * s, p - u * (150 * s) + n * off * s], (1, 1, 1), 2, .7)
    tail = p - u * 62 * s
    stroke_line(c, [tail, p], INK, 4 * s)
    stroke_line(c, [tail, p], (.55, .38, .22), 2 * s)
    poly(c, [p + u * 14 * s, p - u * 2 * s + n * 6 * s, p - u * 2 * s - n * 6 * s]); c.set_source_rgb(.75, .78, .82); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(2); c.stroke()
    for sgn in (1, -1):
        poly(c, [tail, tail + u * 16 * s + n * sgn * 2 * s, tail - u * 2 * s + n * sgn * 9 * s]); c.set_source_rgb(.92, .2, .2); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(1.5); c.stroke()


def flame(c, x, y, s, q, i):
    r = np.random.default_rng(int(q * 15) * 13 + i)
    for col, k in (((1, .45, .08), 1.0), ((1, .88, .25), .55)):
        pts = [(x - 18 * s * k, y)]
        for j in range(5):
            fx = x - 18 * s * k + j * 9 * s * k; pts += [(fx + 4 * s * k, y - (26 + r.uniform(0, 30)) * s * k), (fx + 9 * s * k, y - 10 * s * k)]
        pts += [(x + 18 * s * k, y)]
        poly(c, pts); c.set_source_rgb(*col); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(2); c.stroke()


COMIC_HIT = None   # set in main: panel point where the CLANG arrow hits the shield
COMIC_LAND = np.array([118.0, GY - 26])


def back_comic(c, st):
    ev, q = st["qe"], st["q"]
    for i, (fx, fy) in enumerate(BGS["comic"]["fires"]):
        x = fx - (14 * ev + 40)
        if -40 < x < PW + 40: flame(c, x, fy, 1.0, q, i)
    # arrow rain at mid depth
    for i in range(12):
        r = np.random.default_rng(200 + i)
        ph = (ev * r.uniform(.8, 1.1) + r.uniform(0, 1)) % 1.0
        x0, y0 = PW + 60 + r.uniform(0, 260), r.uniform(-160, 300)
        x, y = x0 - 820 * ph, y0 + 520 * ph
        if 0 < x < PW + 100 and y < GY - 30: arrow(c, x, y, math.atan2(520, -820), r.uniform(.55, .8))
    # catapult boulder behind the knight: falls 1.62-2.0, lands, stays half-buried
    L = COMIC_LAND
    if 1.62 <= ev < 2.0:
        u = (ev - 1.62) / .38
        bx, by = 330 + (L[0] - 330) * u, -120 + (L[1] + 120) * u * u
        for k in range(4):
            stroke_line(c, [(bx + 30 + k * 10, by - 70 - k * 18), (bx + 70 + k * 14, by - 170 - k * 20)], INK, 3)
        boulder(c, bx, by, 58, ev * 6)
    elif ev >= 2.0:
        boulder(c, L[0] - 140 * (ev - 2.0), L[1] + 22, 58, 2.0 * 6, buried=True)
        dust_puffs(c, ev - 2.0, L[0] - 140 * (ev - 2.0))


def boulder(c, x, y, r, rot, buried=False):
    c.save(); c.translate(x, y); c.rotate(rot)
    pts = [(r * (1 + .12 * math.sin(a * 5 + 1)) * math.cos(a), r * (1 + .12 * math.sin(a * 5 + 1)) * math.sin(a)) for a in np.linspace(0, TAU, 18, endpoint=False)]
    poly(c, pts); c.set_source_rgb(.62, .58, .56); c.fill_preserve()
    c.save(); c.clip(); halftone_fill(c, -r, -r, r, r, (.25, .22, .24), lambda a, b: 2.6 * clamp01((a + b) / r), 7); c.restore()
    poly(c, pts); c.set_source_rgb(*INK); c.set_line_width(4); c.stroke()
    stroke_line(c, [(-r * .3, -r * .5), (-r * .05, -r * .1), (-r * .25, r * .3)], INK, 3)
    c.restore()


def dust_puffs(c, u, x):
    if u > .9: return
    r = np.random.default_rng(77)
    for i in range(10):
        a = r.uniform(math.pi * 1.05, math.pi * 1.95); sp = r.uniform(80, 220)
        px = x + math.cos(a) * sp * u * 1.4; py = GY - 20 + math.sin(a) * sp * u * .9
        rad = (18 + 30 * r.uniform(.5, 1)) * min(1, u * 5) * (1 - max(0, u - .55) / .35)
        if rad <= 1: continue
        circ(c, px, py, rad); c.set_source_rgb(.90, .84, .70); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(3); c.stroke()


def front_comic(c, st):
    ev = st["qe"]; H0 = COMIC_HIT
    rng = np.random.default_rng(9)
    # the CLANG arrow
    if .78 <= ev < 1.0:
        u = (ev - .78) / .22
        start = np.array([650.0, 260]); p = start + (H0 - start) * u
        arrow(c, p[0], p[1], math.atan2(H0[1] - start[1], H0[0] - start[0]), 1.15)
    elif 1.0 <= ev < 1.7:
        u = ev - 1.0
        arrow(c, H0[0] + 260 * u, H0[1] - 520 * u + 700 * u * u, 2.6 + 16 * u, 1.1, False)
    if 1.0 <= ev < 1.14:
        for k in range(12):
            a = k / 12 * TAU; r1, r2 = 26, 26 + 50 * rng.uniform(.6, 1.2)
            p1 = H0 + r1 * np.array([math.cos(a), math.sin(a)]); p2 = H0 + r2 * np.array([math.cos(a), math.sin(a)])
            stroke_line(c, [p1, p2], INK, 6); stroke_line(c, [p1, p2], (1, 1, .85), 3)
    if 1.0 <= ev < 1.68:
        u = ev - 1.0
        sc = .3 + .95 * ease(u / .08) if u < .08 else 1.25 - .25 * ease((u - .08) / .08)
        if u > .58: sc *= 1 - ease((u - .58) / .1)
        sc *= 1 + .02 * math.sin(u * 40)
        burst(c, 392, 292, 104, 13, (1, .96, .45), np.random.default_rng(3), -.1, sc, 5)
        text_outline(c, "CLANG!", 392, 292, 64, (.96, .16, .12), INK, 8, -.1, sc)
    if 2.0 <= ev < 2.75:
        u = ev - 2.0
        r = np.random.default_rng(31)
        for i in range(10):         # debris
            vx, vy = r.uniform(-260, 220), r.uniform(-520, -260)
            px = COMIC_LAND[0] + vx * u; py = COMIC_LAND[1] + vy * u + 1100 * u * u
            if py < PH:
                c.save(); c.translate(px, py); c.rotate(u * r.uniform(-12, 12))
                poly(c, [(-8, -6), (7, -9), (10, 5), (-5, 9)]); c.set_source_rgb(.58, .54, .52); c.fill_preserve(); c.set_source_rgb(*INK); c.set_line_width(2.5); c.stroke(); c.restore()
        sc = .3 + .9 * ease(u / .07) if u < .07 else 1.2 - .2 * ease((u - .07) / .08)
        if u > .5: sc *= 1 - ease((u - .5) / .14)
        burst(c, 178, 640, 108, 15, (1, .58, .14), np.random.default_rng(4), .1, sc, 5)
        text_outline(c, "BOOM!", 178, 640, 74, (1, .93, .30), INK, 9, .1, sc, shadow=(.85, .12, .1))


def post_comic(img, st):
    ev = st["qe"]
    img = shake(img, 13 * math.exp(-max(0, ev - 2.0) * 9) if ev >= 2.0 else (6 * math.exp(-(ev - 1.0) * 14) if ev >= 1.0 else 0), ev)
    s, a = np_surf(np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])); c = cairo.Context(s)
    c.set_source_rgb(.98, .96, .90); c.set_line_width(22); c.rectangle(0, 0, PW, PH); c.stroke()      # page gutter
    c.set_source_rgb(*INK); c.set_line_width(5); c.rectangle(13.5, 13.5, PW - 27, PH - 27); c.stroke()  # panel frame
    s.flush()
    out = a[..., :3].astype(np.float32) * np.array([.93, .97, 1.0], np.float32)   # newsprint warmth (BGR)
    return finish_panel(out.clip(0, 255).astype(np.uint8), st["q"], vig=.35, grain=3)


# =============================== 3. NEON SYNTHWAVE ===========================
HZ = 600


def bg_synth():
    rng = np.random.default_rng(61)
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, HZ)
    for o, col in ((0, (.03, .01, .09)), (.45, (.20, .03, .28)), (.8, (.62, .10, .42)), (1, (.98, .38, .45))): g.add_color_stop_rgb(o, *col)
    c.set_source(g); c.paint()
    for i in range(90):
        y = rng.uniform(0, 360); circ(c, rng.uniform(0, PW), y, rng.uniform(.5, 1.6)); c.set_source_rgba(1, .9, 1, rng.uniform(.3, .9) * (1 - y / 420)); c.fill()
    sx, sy, sr = 300, 470, 150
    gg = cairo.RadialGradient(sx, sy, sr * .8, sx, sy, sr * 2.2); gg.add_color_stop_rgba(0, 1, .35, .55, .45); gg.add_color_stop_rgba(1, 1, .2, .5, 0)
    c.set_source(gg); circ(c, sx, sy, sr * 2.2); c.fill()
    c.save(); circ(c, sx, sy, sr); c.clip()
    gs = cairo.LinearGradient(0, sy - sr, 0, sy + sr)
    for o, col in ((0, (1, .93, .40)), (.45, (1, .55, .35)), (1, (.95, .12, .55))): gs.add_color_stop_rgb(o, *col)
    c.set_source(gs); c.paint()
    for k in range(8):
        y0 = sy - 10 + k * 21; th = 2 + k * 1.6
        c.rectangle(sx - sr, y0, 2 * sr, th); c.set_source(g); c.fill()
    c.restore()
    far, c = layer()
    x = -50
    while x < SW:
        w = rng.uniform(160, 300); h = rng.uniform(70, 170)
        pk = (x + w * rng.uniform(.4, .6), HZ - h)
        poly(c, [(x, HZ), pk, (x + w, HZ)]); c.set_source_rgb(.09, .02, .16); c.fill()
        c.set_source_rgba(.95, .30, .90, .85); c.set_line_width(1.6)
        for k in range(1, 5): c.move_to(*pk); c.line_to(x + w * k / 5, HZ); c.stroke()
        poly(c, [(x, HZ), pk, (x + w, HZ)], False); c.set_source_rgb(.35, .95, 1.0); c.set_line_width(2.2); c.stroke()
        x += w * .7
    dunes, c = layer()
    pts = [(xx, HZ - 18 - 14 * math.sin(xx / 120) - 8 * math.sin(xx / 47)) for xx in range(0, SW + 10, 10)]
    poly(c, pts + [(SW, HZ + 4), (0, HZ + 4)]); c.set_source_rgb(.10, .02, .14); c.fill()
    poly(c, pts, False); c.set_source_rgb(1, .35, .62); c.set_line_width(2); c.stroke()
    ruins, c = layer(); neonA, ca = layer(); neonB, cb = layer()
    x = 40
    while x < SW:
        kind = rng.integers(0, 3); base = 705
        if kind == 0:      # broken column
            w, h = 44, rng.uniform(150, 260)
            pts = [(x, base), (x, base - h), (x + w * .3, base - h - 18), (x + w * .6, base - h + 6), (x + w, base - h - 10), (x + w, base)]
            poly(c, pts); c.set_source_rgb(.05, .01, .09); c.fill()
            poly(ca, pts[:3] + pts[3:], False); ca.set_source_rgb(.30, .95, 1.0); ca.set_line_width(2.5); ca.stroke()
            for k in range(3):
                cb.set_source_rgb(1, .25, .75); cb.set_line_width(2); cb.move_to(x + 6, base - 40 - k * 50); cb.line_to(x + w - 6, base - 40 - k * 50); cb.stroke()
            x += w + rng.uniform(60, 120)
        elif kind == 1:    # arch
            w, h = 150, rng.uniform(200, 250)
            c.set_source_rgb(.05, .01, .09)
            poly(c, [(x, base), (x, base - h), (x + w, base - h), (x + w, base), (x + w - 30, base), (x + w - 30, base - h + 90),
                     (x + 30, base - h + 90), (x + 30, base)]); c.fill()
            ca.set_source_rgb(1, .25, .75); ca.set_line_width(2.6)
            ca.arc(x + w / 2, base - h + 90, w / 2 - 30, math.pi, TAU); ca.stroke()
            cb.set_source_rgb(1, .85, .3); cb.set_line_width(2.4)
            poly(cb, [(x + w / 2, base - h + 18), (x + w / 2 + 22, base - h + 56), (x + w / 2 - 22, base - h + 56)]); cb.stroke()
            x += w + rng.uniform(70, 130)
        else:              # fallen blocks + neon ring
            for k in range(3):
                bw = rng.uniform(40, 70); bh = rng.uniform(26, 40)
                c.rectangle(x + k * 36, base - bh - (k % 2) * 30, bw, bh); c.set_source_rgb(.05, .01, .09); c.fill()
            cb.set_source_rgb(.30, .95, 1.0); cb.set_line_width(2.6); circ(cb, x + 60, base - 140, 34); cb.stroke()
            x += 170 + rng.uniform(40, 100)
    return dict(sky=to_np(sky), layers=[dict(img=to_np(far), sp=8), dict(img=to_np(dunes), sp=20), dict(img=to_np(ruins), sp=46),
                                        dict(img=to_np(neonA), sp=46, neon=0), dict(img=to_np(neonB), sp=46, neon=1)], front=[])


def neon_level(ev, which):
    if 1.55 <= ev < 1.75: return .06
    if 1.75 <= ev < 1.95: return 1.0 if (int(ev * 40) * 7 + which) % 3 else .1
    r = np.random.default_rng(int(ev * 30) * 3 + which)
    return .55 if (which == 1 and r.uniform() < .07) else 1.0


SYNTH_D1 = None   # drone 1 position = where the blade passes at the strike


def grid(c, ev):
    g = cairo.LinearGradient(0, HZ, 0, PH); g.add_color_stop_rgb(0, .14, .01, .18); g.add_color_stop_rgb(1, .03, 0, .06)
    c.rectangle(0, HZ, PW, PH - HZ); c.set_source(g); c.fill()
    for k in range(1, 13):
        y = HZ + (PH - HZ) * (k / 12) ** 2
        c.set_source_rgba(1, .25, .78, .35 + .55 * (k / 12)); c.set_line_width(.8 + 2.2 * (k / 12)); c.move_to(0, y); c.line_to(PW, y); c.stroke()
    vp = 270; sp = 215; step = 95; off = (sp * ev) % step
    for i in range(-12, 14):
        xb = vp + i * step - off
        c.set_source_rgba(.35, .9, 1, .75); c.set_line_width(1.6)
        c.move_to(vp + (xb - vp) * .02, HZ + 2); c.line_to(vp + (xb - vp) * 1.0, PH); c.stroke()
    c.set_source_rgb(1, .55, .85); c.set_line_width(2.5); c.move_to(0, HZ); c.line_to(PW, HZ); c.stroke()


def drone(c, x, y, ev, i, eye=1.0):
    c.save(); c.translate(x, y)
    for sx in (-34, 34):
        c.set_source_rgb(.35, .95, 1); c.set_line_width(2); c.move_to(sx * .5, -4); c.line_to(sx, -14); c.stroke()
        c.save(); c.translate(sx, -16); c.scale(1, .18); circ(c, 0, 0, 22); c.restore(); c.set_source_rgba(.5, 1, 1, .35); c.fill()
    c.save(); c.scale(1, .42); circ(c, 0, 0, 30); c.restore(); c.set_source_rgb(.07, .01, .12); c.fill_preserve()
    c.set_source_rgb(.35, .95, 1); c.set_line_width(2.2); c.stroke()
    c.arc(0, -6, 14, math.pi, TAU); c.set_source_rgb(1, .25, .75); c.set_line_width(2); c.stroke()
    circ(c, -22, 3, 6); c.set_source_rgba(1, .12, .2, eye); c.fill()
    c.restore()


def blade_quad(P, a=.15, b=1.0):
    hd, u = sword_geo(P)
    return bp(P, hd + u * 200 * a), bp(P, hd + u * 200 * b)


def back_synth(c, st):
    ev, t = st["qe"], st["q"]
    grid(c, ev)
    d1 = SYNTH_D1 + [0, 6 * math.sin(ev * 3)]
    d2 = np.array([478.0, 205]) + [0, 7 * math.sin(ev * 2.6 + 1)]
    if ev >= 1.6: d2 = d2 + [380 * (ev - 1.6) ** 1.4, -300 * (ev - 1.6)]
    st["d1"], st["d2"] = d1, d2
    # laser scan 0.45-1.1
    e = win(ev, .45, 1.1, .08, .12)
    if e > 0:
        u = (ev - .45) / .65; ys = 330 + 500 * (.5 - .5 * math.cos(TAU * u))
        st["scan"] = (ys, e)
        for E in (d1 + [-22, 3], d2 + [-22, 3]):
            poly(c, [E, (140, GY + 10), (370, GY + 10)]); c.set_source_rgba(1, .1, .2, .16 * e); c.fill()
            for xx in (150, 365): stroke_line(c, [E, (xx, ys)], (1, .2, .3), 2.4, e)
    if ev < 1.52: drone(c, *d1, ev, 0, 1.0)
    else:
        u = ev - 1.52
        for sgn, vx, vy, rot in ((1, 140, -160, 2.5), (-1, -60, 40, -1.6)):
            c.save(); c.translate(d1[0] + vx * u, d1[1] + vy * u + 900 * u * u); c.rotate(rot * u)
            c.rotate(-.6); c.rectangle(-60, 0 if sgn < 0 else -60, 120, 60); c.clip(); c.rotate(.6)
            drone(c, 0, 0, ev, 0, .4); c.restore()
    if d2[0] < PW + 60: drone(c, *d2, ev, 1, 1.0)


def knight_synth(c, st):
    P = st["P"]
    ks = surf(PW, PH); kc = cairo.Context(ks); draw_knight(kc, P, "synth")
    k = to_np(ks)
    # glossy grid reflection
    top = GY - 150; band = k[top:GY][::-1].astype(np.float32)
    fade = np.linspace(.32, 0, band.shape[0], dtype=np.float32)[:, None, None]
    refl = np.zeros_like(k); hgt = min(band.shape[0], PH - GY)
    refl[GY:GY + hgt] = (band[:hgt] * fade[:hgt]).astype(np.uint8)
    s1, _a = np_surf(refl); c.set_source_surface(s1); c.paint()
    s2, _b = np_surf(k); c.set_source_surface(s2); c.paint()


def front_synth(c, st):
    ev = st["qe"]; P = st["P"]
    if "scan" in st:
        ys, e = st["scan"]
        stroke_line(c, [(140, ys), (372, ys)], (1, .3, .35), 4, e)
    if 1.36 <= ev < 1.75:   # slash trail
        c.set_operator(cairo.OPERATOR_ADD)
        prev = None
        for j in range(8):
            tj = ev - j * .018
            if tj < 1.34: break
            Pj = pose("synth", st["q"], tj); a, b = blade_quad(Pj, .5, 1.0)
            if prev is not None:
                al = (1 - j / 8) * .30 * (1 - clamp01((ev - 1.62) / .13))
                poly(c, [a, b, prev[1], prev[0]]); c.set_source_rgba(.55, 1, 1, al); c.fill()
            prev = (a, b)
        c.set_operator(cairo.OPERATOR_OVER)
    if ev >= 1.52:          # impact flash, ring, sparks
        u = ev - 1.52; D = SYNTH_D1
        c.set_operator(cairo.OPERATOR_ADD)
        if u < .12:
            g = cairo.RadialGradient(*D, 0, *D, 190); g.add_color_stop_rgba(0, 1, 1, 1, 1 - u / .12); g.add_color_stop_rgba(1, .4, .9, 1, 0)
            c.set_source(g); circ(c, *D, 190); c.fill()
        if u < .3:
            circ(c, *D, 12 + 380 * u); c.set_source_rgba(.4, 1, 1, .8 * (1 - u / .3)); c.set_line_width(4); c.stroke()
        r = np.random.default_rng(12)
        for i in range(60):
            a = r.uniform(0, TAU); sp = r.uniform(180, 720); life = r.uniform(.35, .9)
            if u > life: continue
            v = np.array([math.cos(a), math.sin(a) - .3]) * sp
            p = D + v * u + [0, 900 * u * u]; pv = D + v * max(0, u - .035) + [0, 900 * max(0, u - .035) ** 2]
            f = 1 - u / life
            stroke_line(c, [pv, p], (1, .6 + .4 * f, .25 + .4 * f), 3.4, min(1, 1.4 * f))
        c.set_operator(cairo.OPERATOR_OVER)


def post_synth(img, st):
    ev = st["qe"]
    img = bloom(img, 120, 1.25, 4.5)
    b, g, r = cv2.split(img)
    r = np.roll(r, 2, 1); b = np.roll(b, -2, 1)
    img = cv2.merge([b, g, r])
    img[::3] = (img[::3].astype(np.uint16) * 7 // 8).astype(np.uint8)
    img = shake(img, 7 * math.exp(-(ev - 1.52) * 12) if ev >= 1.52 else 0, ev)
    return finish_panel(img, st["q"], vig=1.0, grain=4)


# =============================== 4. STAINED GLASS ============================
JEWELS = [(.10, .22, .82), (.10, .22, .82), (.78, .10, .14), (.95, .68, .14), (.14, .58, .30), (.45, .14, .66), (.18, .60, .86)]
MARK = (1.0, 0.0, 1.0)


def glassify(rgba, cell, seed, jewel=False):
    h, w = rgba.shape[:2]; rng = np.random.default_rng(seed)
    n = int(h * w / cell ** 2)
    seeds = np.full((h, w), 255, np.uint8); seeds[rng.integers(0, h, n), rng.integers(0, w, n)] = 0
    dist, lab = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    mask = rgba[..., 3] > 128
    m = lab[mask]; nl = lab.max() + 1; cnt = np.maximum(np.bincount(m, minlength=nl), 1)
    mean = np.stack([np.bincount(m, weights=rgba[..., ch][mask].astype(np.float64), minlength=nl) / cnt for ch in range(3)], 1)
    jit = rng.uniform(.82, 1.16, nl)[:, None]
    if jewel:   # cells that are mostly the window marker become jewel glass
        mk = np.array(MARK[::-1]) * 255
        win_c = np.linalg.norm(mean - mk, axis=1) < 140
        pal = np.array([c[::-1] for c in JEWELS]) * 255
        mean[win_c] = pal[rng.integers(0, len(JEWELS), int(win_c.sum()))]
        jit[win_c] = rng.uniform(.9, 1.25, (int(win_c.sum()), 1))
    shade = (1.18 - .42 * np.clip(dist / (cell * .62), 0, 1))[..., None]
    out = (mean[lab] * jit[lab] * shade).clip(0, 255)
    e = (lab != np.roll(lab, 1, 1)) | (lab != np.roll(lab, 1, 0))
    edge = mask != np.roll(mask, 1, 1)
    e = cv2.dilate((e | edge).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    mask2 = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[e] = np.array(LEAD[::-1]) * 255
    res = np.zeros((h, w, 4), np.uint8); res[..., :3] = out.astype(np.uint8); res[..., 3] = 255
    res[~mask2] = 0
    return res


def gothic_window(c, x, top, w, h):
    r = w / 2
    c.move_to(x - r, top + h); c.line_to(x - r, top + r * 1.4)
    c.curve_to(x - r, top + r * .5, x - r * .3, top, x, top - r * .4)
    c.curve_to(x + r * .3, top, x + r, top + r * .5, x + r, top + r * 1.4)
    c.line_to(x + r, top + h); c.close_path()


def bg_glass():
    rng = np.random.default_rng(71)
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, PH); g.add_color_stop_rgb(0, .07, .06, .12); g.add_color_stop_rgb(1, .14, .11, .18)
    c.set_source(g); c.paint()
    skyA = glassify(to_np(sky), 56, 1)
    far, c = layer()
    c.rectangle(0, 0, SW, 780); c.set_source_rgb(.16, .14, .22); c.fill()
    wins = []
    x = 70
    while x < SW:
        if rng.uniform() < .25:
            c.set_source_rgb(*MARK); circ(c, x + 40, 230, 105); c.fill(); wins.append(("rose", x + 40, 230, 105)); x += 270
        else:
            gothic_window(c, x, 150, 112, 430); c.set_source_rgb(*MARK); c.fill(); wins.append(("lancet", x, 150, 112)); x += 230
    farA = glassify(to_np(far), 24, 2, jewel=True)
    s, farA = np_surf(farA); c = cairo.Context(s); c.set_source_rgb(*LEAD)
    for kind, wx, wy, ww in wins:
        if kind == "rose":
            c.set_line_width(7); circ(c, wx, wy, ww); c.stroke(); circ(c, wx, wy, ww * .45); c.stroke(); circ(c, wx, wy, ww * .12); c.fill()
            for k in range(12):
                a = k / 12 * TAU; c.move_to(wx + ww * .45 * math.cos(a), wy + ww * .45 * math.sin(a)); c.line_to(wx + ww * math.cos(a), wy + ww * math.sin(a)); c.stroke()
        else:
            c.set_line_width(8); gothic_window(c, wx, wy, ww, 430); c.stroke()
            c.set_line_width(5); c.move_to(wx, wy + 40); c.line_to(wx, wy + 430); c.stroke()
            for k in range(1, 4): c.move_to(wx - ww / 2, wy + 60 + k * 92); c.line_to(wx + ww / 2, wy + 60 + k * 92); c.stroke()
    s.flush()
    mid, c = layer()
    pillar_xs = [88, 488, 900, 1310]
    c.rectangle(0, 0, SW, 120); c.set_source_rgb(.20, .19, .28); c.fill()
    for px in pillar_xs:
        gp = cairo.LinearGradient(px - 50, 0, px + 50, 0); gp.add_color_stop_rgb(0, .55, .55, .66); gp.add_color_stop_rgb(1, .22, .22, .30)
        c.rectangle(px - 46, 100, 92, 740); c.set_source(gp); c.fill()
        c.rectangle(px - 62, 100, 124, 40); c.set_source_rgb(.44, .44, .54); c.fill()
        c.rectangle(px - 60, 790, 120, 50); c.set_source_rgb(.36, .36, .46); c.fill()
        c.arc(px + 205, 120, 205 - 46, math.pi, TAU); c.set_source_rgb(.30, .29, .38); c.set_line_width(30); c.stroke()
    # corbel for the gargoyle on pillar 488
    poly(c, [(488 - 46, 330), (488 - 120, 330), (488 - 104, 352), (488 - 46, 366)]); c.set_source_rgb(.48, .48, .58); c.fill()
    midA = glassify(to_np(mid), 34, 3)
    grd, c = layer()
    for j, y in enumerate(range(GY - 14, PH, 46)):
        for i, x in enumerate(range(-((j * 23) % 92), SW, 92)):
            c.rectangle(x, y, 92, 46); c.set_source_rgb(*((.52, .48, .60) if (i + j) % 2 else (.22, .20, .30))); c.fill()
    c.rectangle(0, GY - 18, SW, 8); c.set_source_rgb(.75, .72, .82); c.fill()
    grdA = glassify(to_np(grd), 30, 4)
    return dict(sky=skyA, layers=[dict(img=farA, sp=12), dict(img=midA, sp=48), dict(img=grdA, sp=140)], front=[])


def glass_piece(c, pts, col, a=1.0, lw=2.6):
    poly(c, pts); c.set_source_rgba(*col, a); c.fill_preserve(); c.set_source_rgba(*LEAD, min(1, a + .2)); c.set_line_width(lw); c.stroke()


def gargoyle(c, x, y, look, eyes):
    """crouching glass gargoyle on a ledge; look: -1 facing away (right) .. 1 facing the knight (left/down)"""
    c.save(); c.translate(x, y); c.scale(1.45, 1.45)
    glass_piece(c, [(8, -66), (44, -112), (58, -60), (46, -8), (18, -18)], (.28, .32, .40))
    glass_piece(c, [(30, -96), (50, -104), (54, -66)], (.40, .46, .56), 1, 2)
    glass_piece(c, chaikin([(-22, 0), (-26, -36), (-10, -62), (20, -66), (36, -40), (30, 0)], 1), (.44, .50, .54))
    glass_piece(c, ell(18, -16, 22, 16, 0, 16), (.38, .44, .48))
    glass_piece(c, [(-20, -32), (-36, -4), (-26, 0), (-12, -20)], (.40, .46, .50))
    c.save(); c.translate(-6, -60)
    sx = look if abs(look) > .22 else math.copysign(.22, look if look else 1)
    c.rotate(.35 * max(0, look)); c.scale(sx, 1)
    glass_piece(c, [(4, -12), (4, -36), (-6, -14)], (.34, .38, .44), 1, 2)
    glass_piece(c, [(-10, -14), (-12, -38), (-18, -14)], (.34, .38, .44), 1, 2)
    glass_piece(c, [(4, 0), (-10, -16), (-30, -18), (-46, -9), (-42, 3), (-24, 8), (-4, 9)], (.50, .56, .58))
    glass_piece(c, [(-30, 6), (-44, 4), (-38, 12)], (.38, .40, .44), 1, 2)
    if eyes > 0:
        for rr, al in ((10, .35 * eyes), (4, eyes)):
            circ(c, -26, -6, rr); c.set_source_rgba(1, .15, .1, al); c.fill()
    else:
        circ(c, -26, -6, 3); c.set_source_rgb(.1, .1, .12); c.fill()
    c.restore(); c.restore()


def ghost(c, x, y, s, ev, a=.5, stretch=0.0, rot=0.0):
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(s * (1 - stretch * .3), s * (1 + stretch))
    pts = [(28 * math.cos(t), -28 * math.sin(t)) for t in np.linspace(0, math.pi, 12)]
    for k in range(9):
        xx = -28 + k * 7; pts.append((xx, 40 + 10 * math.sin(ev * 7 + k * 1.3) + (k % 2) * 8))
    glass_piece(c, [pts[11]] + pts[12:] + pts[:11], (.72, .92, 1.0), a, 2.4)
    for ex in (-10, 9):
        c.save(); c.translate(ex, -4); c.scale(1, 1.5); circ(c, 0, 0, 4.5); c.restore(); c.set_source_rgba(.05, .06, .12, min(1, a + .3)); c.fill()
    c.save(); c.translate(0, 12); c.scale(1, 1.4); circ(c, 0, 0, 5); c.restore(); c.set_source_rgba(.05, .06, .12, min(1, a + .2)); c.fill()
    c.restore()


GLASS_CREST = None


def back_glass(c, st):
    ev = st["qe"]
    # sweeping coloured light shafts
    c.set_operator(cairo.OPERATOR_ADD)
    for i in range(4):
        tx = 40 + i * 150 + 40 * math.sin(ev * .9 + i * 1.7); col = JEWELS[[0, 2, 3, 6][i]]
        g = cairo.LinearGradient(0, 120, 0, GY + 20); g.add_color_stop_rgba(0, *col, .16); g.add_color_stop_rgba(1, *col, .05)
        poly(c, [(tx, 120), (tx + 46, 120), (tx + 230, GY + 20), (tx + 120, GY + 20)]); c.set_source(g); c.fill()
        c.save(); c.translate(tx + 175, GY + 10); c.scale(1, .16); circ(c, 0, 0, 80); c.restore(); c.set_source_rgba(*col, .22); c.fill()
    for i in range(30):   # motes
        r = np.random.default_rng(300 + i)
        x = (r.uniform(0, PW) + ev * r.uniform(-12, 12)) % PW; y = (r.uniform(150, GY) - ev * r.uniform(5, 18)) % PH
        circ(c, x, y, r.uniform(1, 2.2)); c.set_source_rgba(1, .95, .8, .5); c.fill()
    c.set_operator(cairo.OPERATOR_OVER)
    # crack spreading in the window glass behind him (after the ghost hits the shield)
    if ev >= 2.55: crack(c, 118 - 12 * (ev - 2.55), 245, ev - 2.55)
    # background ghosts
    ghost(c, (-60 + ev * 70) % (PW + 160) - 80, 230 + 20 * math.sin(ev * 1.6), 1.25, ev, .5)
    ghost(c, PW + 60 - ((ev * 95 + 120) % (PW + 200)), 520 + 25 * math.sin(ev * 1.3 + 2), 1.45, ev, .5)
    ghost(c, 70 + 30 * math.sin(ev * .8), 640 - ((ev * 50) % 700), 1.0, ev, .42)
    # gargoyle on the corbel of pillar 488: turns its head at 1.0 s, eyes ignite
    gx = 488 - 80 - (48 * ev + 40); gy = 330
    look = -1 + 2 * ease((ev - 1.0) / .25)
    gargoyle(c, gx, gy, look, ease((ev - 1.1) / .2))


def crack(c, x, y, u):
    grow = ease(u / .22)
    if grow <= 0: return
    r = np.random.default_rng(19)
    for k in range(9):
        a = k / 9 * TAU + r.uniform(-.25, .25); L = r.uniform(140, 260) * grow
        pts = [(x, y)]; cx, cy = x, y
        for j in range(1, 7):
            aa = a + r.uniform(-.35, .35); step = L / 6
            cx += step * math.cos(aa); cy += step * math.sin(aa); pts.append((cx, cy))
            if j == 3:
                b = aa + r.choice([-1, 1]) * r.uniform(.5, .9)
                stroke_line(c, [(cx, cy), (cx + L * .3 * math.cos(b), cy + L * .3 * math.sin(b))], (.95, .98, 1), 1.6, .9)
        stroke_line(c, pts, LEAD, 4.5); stroke_line(c, pts, (.95, .98, 1), 2.2)
    circ(c, x, y, 16 * grow); c.set_source_rgba(.95, .98, 1, .9); c.set_line_width(2); c.stroke()


def front_glass(c, st):
    ev = st["qe"]; T = GLASS_CREST
    if 2.1 <= ev < 2.5:     # ghost dives at the knight
        u = ease((ev - 2.1) / .4); start = np.array([560.0, 150])
        p = start + (T + [40, -10] - start) * u
        ghost(c, *p, 1.2, ev, .62, .5 * u, math.atan2(T[1] - start[1], T[0] - start[0]) - math.pi / 2)
    if ev >= 2.5:
        u = ev - 2.5; P = st["P"]; C = bp(P, crest(P))
        if u < .7:          # ghost shatters into glass shards
            r = np.random.default_rng(23)
            for i in range(20):
                a = r.uniform(-1.4, 1.6); sp = r.uniform(180, 480)
                px = T[0] + 40 + math.cos(a) * sp * u; py = T[1] - 10 - math.sin(a) * sp * u + 500 * u * u
                c.save(); c.translate(px, py); c.rotate(u * r.uniform(-14, 14))
                s = r.uniform(7, 14)
                glass_piece(c, [(-s, -s * .6), (s, -s * .3), (s * .2, s)], (.72, .92, 1.0), .75 * (1 - u / .7), 1.8)
                c.restore()
        e = win(ev, 2.5, 2.98, .04, .3)
        if e > 0:           # silver sun flare
            c.set_operator(cairo.OPERATOR_ADD)
            g = cairo.RadialGradient(*C, 0, *C, 170 * e); g.add_color_stop_rgba(0, 1, .95, .75, .95 * e); g.add_color_stop_rgba(1, 1, .8, .4, 0)
            c.set_source(g); circ(c, *C, 170 * e); c.fill()
            for k in range(16):
                a = k / 16 * TAU + ev * .8; L = (90 + 90 * (k % 2)) * e
                poly(c, [C + 8 * np.array([math.cos(a + 1.57), math.sin(a + 1.57)]), C + L * np.array([math.cos(a), math.sin(a)]),
                         C - 8 * np.array([math.cos(a + 1.57), math.sin(a + 1.57)])]); c.set_source_rgba(1, .9, .6, .55 * e); c.fill()
            c.set_operator(cairo.OPERATOR_OVER)


def post_glass(img, st):
    ev = st["qe"]
    img = bloom(img, 150, .85, 5)
    img = shake(img, 8 * math.exp(-(ev - 2.5) * 10) if ev >= 2.5 else 0, ev)
    return finish_panel(img, st["q"], vig=1.15, grain=4)


# =============================== 5. UKIYO-E =================================
WASHI = (noise_tex(PH, PW, .8, 81, .03) * noise_tex(PH, PW, 10, 82, .03)).astype(np.float32)
_wg = cv2.GaussianBlur(np.random.default_rng(83).normal(0, 1, (PH, PW)).astype(np.float32), (0, 0), sigmaX=22, sigmaY=1.2)
WOOD = (1 + .03 * _wg / (_wg.std() + 1e-6)).astype(np.float32)


def bg_ukiyo(night=False):
    rng = np.random.default_rng(91 + night)
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, 540)
    if night:
        for o, col in ((0, (.05, .06, .14)), (.6, (.13, .15, .26)), (1, (.26, .27, .36))): g.add_color_stop_rgb(o, *col)
    else:
        for o, col in ((0, (.12, .24, .42)), (.3, (.40, .52, .62)), (.55, (.90, .86, .74)), (1, (.95, .88, .74))): g.add_color_stop_rgb(o, *col)
    c.set_source(g); c.paint()
    if night:
        circ(c, 392, 236, 92); c.set_source_rgb(.82, .20, .15); c.fill()
    else:
        circ(c, 400, 190, 46); c.set_source_rgb(.88, .30, .20); c.fill()
    # distant snowy peak
    pk = [(30, 540), (120, 395), (150, 388), (250, 540)]
    poly(c, pk); c.set_source_rgb(*((.22, .26, .38) if night else (.45, .54, .64))); c.fill_preserve(); c.set_source_rgb(*UINK); c.set_line_width(1.6); c.stroke()
    poly(c, [(96, 430), (120, 395), (150, 388), (176, 430), (160, 422), (146, 436), (130, 420), (112, 434)]); c.set_source_rgb(.96, .95, .92); c.fill()
    for cy, cx, cw in ((300, 70, 260), (350, 300, 300), (440, -40, 220)):
        rrect(c, cx, cy, cw, 30, 15); c.set_source_rgb(*((.40, .42, .52) if night else (.97, .93, .84))); c.fill_preserve(); c.set_source_rgb(*UINK); c.set_line_width(1.5); c.stroke()
    far, c = layer()
    for x in np.arange(80, SW, 420):
        poly(c, chaikin([(x, 545), (x + 40, 515), (x + 110, 508), (x + 170, 545)], 2)); c.set_source_rgb(*((.16, .19, .28) if night else (.34, .42, .52))); c.fill()
    c.rectangle(0, 540, SW, 30); c.set_source_rgb(*((.16, .20, .30) if night else (.55, .66, .72))); c.fill()
    sea, c = layer()
    g = cairo.LinearGradient(0, 548, 0, PH)
    if night: g.add_color_stop_rgb(0, .12, .16, .26); g.add_color_stop_rgb(1, .05, .08, .16)
    else: g.add_color_stop_rgb(0, .32, .48, .62); g.add_color_stop_rgb(.4, .16, .32, .52); g.add_color_stop_rgb(1, .08, .18, .36)
    c.rectangle(0, 548, SW, PH); c.set_source(g); c.fill()
    c.set_line_width(1.6)
    for j, y in enumerate(range(560, PH, 22)):
        sc = 14 + (y - 560) * .09
        for x in np.arange(-(j % 2) * sc, SW, sc * 2):
            c.arc(x + sc, y, sc, math.pi, TAU); c.set_source_rgba(.92, .93, .88, .55 if not night else .3); c.stroke()
    for x in np.arange(0, SW, 140):   # small crests with foam claws
        cx, cy = x + rng.uniform(0, 80), rng.uniform(600, 760)
        poly(c, [(cx - 30, cy), (cx, cy - 18), (cx + 20, cy - 12), (cx + 12, cy - 4), (cx + 30, cy)]); c.set_source_rgb(.10, .22, .42); c.fill_preserve(); c.set_source_rgb(*UINK); c.stroke()
        for k in range(4): circ(c, cx + k * 6 - 4, cy - 16 + k * 2, 2.6); c.set_source_rgb(.96, .96, .92); c.fill()
    grd, c = layer()
    top = [(x, GY - 10 + 5 * math.sin(x / 70) + 3 * math.sin(x / 23)) for x in range(0, SW + 20, 20)]
    g = cairo.LinearGradient(0, GY - 10, 0, PH)
    if night: g.add_color_stop_rgb(0, .40, .34, .32); g.add_color_stop_rgb(1, .22, .18, .20)
    else: g.add_color_stop_rgb(0, .68, .52, .33); g.add_color_stop_rgb(1, .42, .30, .21)
    poly(c, top + [(SW, PH), (0, PH)]); c.set_source(g); c.fill()
    c.set_source_rgba(*UINK, .6); c.set_line_width(1.6)
    for k in range(4):
        y = GY + 28 + k * 30; c.move_to(0, y)
        for x in range(0, SW + 30, 30): c.line_to(x, y + 6 * math.sin(x / 40 + k))
        c.stroke()
    band = top + [(x, y + 18) for x, y in top[::-1]]
    poly(c, band); c.set_source_rgb(*((.94, .95, .97) if night else (.40, .50, .28))); c.fill()
    for x in np.arange(0, SW, 26):
        y0 = GY - 10 + 5 * math.sin(x / 70)
        poly(c, [(x, y0 + 4), (x + 5, y0 - 12 - rng.uniform(0, 8)), (x + 10, y0 + 4)])
        c.set_source_rgb(*((.90, .92, .96) if night else (.34, .44, .24))); c.fill()
    poly(c, top, False); c.set_source_rgb(*UINK); c.set_line_width(2.2); c.stroke()
    for x in np.arange(140, SW, 330):     # rocks on the cliff
        rx, ry = x + rng.uniform(-40, 40), GY + rng.uniform(20, 70)
        poly(c, [(rx - 34, ry + 14), (rx - 22, ry - 10), (rx + 8, ry - 18), (rx + 34, ry + 2), (rx + 30, ry + 16)])
        c.set_source_rgb(*((.55, .52, .54) if not night else (.80, .82, .88))); c.fill_preserve(); c.set_source_rgb(*UINK); c.set_line_width(1.8); c.stroke()
    return dict(sky=to_np(sky), layers=[dict(img=to_np(far), sp=8), dict(img=to_np(sea), sp=30), dict(img=to_np(grd), sp=140)], front=[])


def wave(c, cx, base, h, curl, ev):
    """big curling wave; h = height, curl 0..1"""
    if h < 5: return
    s = h
    def P(px, py): return (cx + px * s, base + py * s)
    tip = (.38 + .22 * curl, -.92 + .40 * curl)
    pts = [P(-1.0, 0), P(-.62, -.28), P(-.30, -.70), P(-.05, -.98), P(.22, -1.02), P(tip[0] - .02, tip[1] - .12 * (1 - curl)),
           P(*tip), P(.30, -.70 + .1 * curl), P(.16, -.62), P(.10, -.40), P(.30, -.14), P(.80, 0)]
    pts = chaikin(pts, 2)
    poly(c, pts); c.set_source_rgb(.11, .24, .46); c.fill()
    for k, f in enumerate((.78, .56)):
        inner = [(cx + (x - cx) * f + s * .05 * k, base + (y - base) * f) for x, y in pts]
        poly(c, inner); c.set_source_rgb(*((.22, .40, .62) if k == 0 else (.40, .58, .72))); c.fill()
    c.set_source_rgb(*UINK); c.set_line_width(1.4)
    for k in range(5):
        f = .9 - k * .14; poly(c, [(cx + (x - cx) * f, base + (y - base) * f) for x, y in pts[4:-8]], False); c.stroke()
    poly(c, pts); c.set_source_rgb(*UINK); c.set_line_width(2.4); c.stroke()
    # foam claws along the crest
    crest_pts = pts[len(pts) // 4: int(len(pts) * .58)]
    for i, (x, y) in enumerate(crest_pts[::2]):
        a = -1.2 + i * .25
        for k in range(3):
            fx = x + 10 * math.cos(a + k * .5); fy = y + 10 * math.sin(a + k * .5)
            c.move_to(x, y); c.curve_to(x + 8, y - 10, fx + 10, fy - 4, fx + 6 * math.cos(a + 1.6), fy + 6)
            c.set_source_rgb(.97, .97, .93); c.set_line_width(4.2); c.stroke()
        circ(c, x, y, 6); c.set_source_rgb(.97, .97, .93); c.fill()
    r = np.random.default_rng(int(ev * 15))
    for i in range(26):
        x, y = P(r.uniform(-.2, .7), r.uniform(-1.15, -.75)); circ(c, x, y, r.uniform(2, 4.5)); c.set_source_rgb(.97, .97, .93); c.fill()


def serpent(c, e, ev):
    if e <= 0: return
    c.save(); c.rectangle(0, 0, PW, 796); c.clip()
    rise = (1 - e) * 560
    sp = [(505 + 44 * math.sin(s * 5.2) - 30 * s, 810 - 560 * s + rise) for s in np.linspace(0, 1, 40)]
    for lw, col in ((64, UINK), (58, (.18, .44, .40))):
        poly(c, sp, False); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_source_rgb(*col); c.set_line_width(lw); c.stroke()
    poly(c, [(x - 12, y) for x, y in sp], False); c.set_source_rgb(.88, .80, .55); c.set_line_width(18); c.stroke()
    c.set_line_width(1.4)
    for i, (x, y) in enumerate(sp[:-3]):
        if i % 2 == 0:
            c.arc(x + 8, y, 10, -.3, math.pi + .3); c.set_source_rgb(*UINK); c.stroke()
        if i % 3 == 0:
            poly(c, [(x + 24, y - 6), (x + 46, y - 18), (x + 26, y + 8)]); c.set_source_rgb(.78, .30, .20); c.fill_preserve(); c.set_source_rgb(*UINK); c.stroke()
    hx, hy = sp[-1]
    c.save(); c.translate(hx - 4, hy - 6); c.rotate(-.18 + .08 * math.sin(ev * 3))
    for pts, col in (([(-10, -20), (6, -64), (14, -18)], (.78, .30, .20)), ([(10, -14), (36, -52), (30, -8)], (.78, .30, .20)),
                     ([(0, 4), (-10, 10), (-70, 18), (-94, 34), (-62, 28), (-2, 26)], (.12, .30, .28)),
                     ([(0, -22), (-48, -28), (-96, -16), (-104, -4), (-62, 2), (0, 8)], (.20, .48, .42))):
        poly(c, pts); c.set_source_rgb(*col); c.fill_preserve(); c.set_source_rgb(*UINK); c.set_line_width(2); c.stroke()
    for k in range(5):
        poly(c, [(-36 - k * 12, 3), (-30 - k * 12, 12), (-42 - k * 12, 4)]); c.set_source_rgb(.97, .96, .92); c.fill()
    circ(c, -44, -14, 6); c.set_source_rgb(.97, .95, .80); c.fill(); circ(c, -45, -14, 3); c.set_source_rgb(.75, .08, .08); c.fill()
    c.set_source_rgb(*UINK); c.set_line_width(2)
    c.move_to(-98, -8); c.curve_to(-120, -20, -130, 10, -150, -6); c.stroke()
    c.move_to(-92, 2); c.curve_to(-112, 20, -126, 30, -146, 22); c.stroke()
    c.restore()
    if e < 1 or ev < 3.3:   # splash ring at the water line
        a = 1 - clamp01((ev - 3.0) / .4)
        for k in range(9):
            x = sp[0][0] - 70 + k * 18; y = 790 - 12 * abs(math.sin(k + ev * 6))
            c.move_to(x, 796); c.curve_to(x + 4, y - 20, x + 14, y - 26, x + 16, y - 10); c.set_source_rgba(.97, .97, .93, a); c.set_line_width(4); c.stroke()
    c.restore()


def bolt(c, ev):
    r = np.random.default_rng(int(ev * 30))
    pts = [(372, -10)]; x, y = 372, -10
    while y < 560:
        x += r.uniform(-34, 40); y += r.uniform(50, 80); pts.append((x, y))
    c.set_operator(cairo.OPERATOR_ADD)
    stroke_line(c, pts, (1, .9, .5), 22, .25)
    c.set_operator(cairo.OPERATOR_OVER)
    stroke_line(c, pts, UINK, 10); stroke_line(c, pts, (1, .96, .62), 5.5)
    bx, by = pts[3]
    br = [(bx, by), (bx - 50, by + 40), (bx - 70, by + 110)]
    stroke_line(c, br, UINK, 7); stroke_line(c, br, (1, .96, .62), 3)


def petals(c, ev, front):
    for i in range(16 if front else 34):
        r = np.random.default_rng((900 if front else 700) + i)
        s = r.uniform(7, 11) if front else r.uniform(3.5, 6.5)
        x = (r.uniform(0, PW) + ev * r.uniform(50, 120) + 30 * math.sin(ev * 2.2 + i)) % (PW + 40) - 20
        y = (r.uniform(0, PH) + ev * r.uniform(30, 80) + 25 * math.cos(ev * 1.7 + i * 2)) % PH
        c.save(); c.translate(x, y); c.rotate(ev * r.uniform(2, 5) + i); c.scale(s, s * .6)
        circ(c, 0, 0, 1); c.restore()
        c.set_source_rgb(.98, .74, .80); c.fill_preserve(); c.set_source_rgb(.72, .36, .46); c.set_line_width(.9); c.stroke()


def snow(c, ev, front):
    for i in range(40 if front else 110):
        r = np.random.default_rng((1900 if front else 1700) + i)
        s = r.uniform(2.5, 4.2) if front else r.uniform(1.2, 2.6)
        x = (r.uniform(0, PW) - ev * r.uniform(15, 45) + 12 * math.sin(ev * 1.5 + i)) % PW
        y = (r.uniform(0, PH) + ev * r.uniform(50, 110)) % PH
        circ(c, x, y, s); c.set_source_rgba(.97, .97, 1, .9); c.fill()


def wave_params(ev):
    if ev < .3: return 0, 0
    if ev < 1.0: return 520 * ease((ev - .3) / .7), .45 * ease((ev - .55) / .45)
    if ev < 1.25: return 520 - 60 * (ev - 1.0) / .25, .45 + .55 * ease((ev - 1.0) / .25)
    return max(0, 460 * (1 - ease((ev - 1.25) / .9))), 1.0


def back_ukiyo(c, st):
    ev = st["qe"]
    if st["style"] == "ukiyo2":
        snow(c, ev, False); return
    petals(c, ev, False)
    if 2.0 <= ev < 2.2 and int((ev - 2.0) * 30) % 3 != 2: bolt(c, 2.0)
    serpent(c, ease((ev - 2.5) / .6), ev)
    h, curl = wave_params(ev)
    c.save(); c.rectangle(0, 0, PW, 800); c.clip()
    c.translate(2 * 440, 0); c.scale(-1, 1); wave(c, 440, 800, h, curl, ev); c.restore()   # mirrored: curls left over the knight


def front_ukiyo(c, st):
    ev = st["qe"]
    if st["style"] == "ukiyo2":
        snow(c, ev, True); return
    if 1.0 <= ev < 1.7:     # spray over the knight when the wave breaks
        u = ev - 1.0; r = np.random.default_rng(55)
        for i in range(60):
            vx, vy = r.uniform(-460, -60), r.uniform(-480, -100)
            x = 260 + r.uniform(-90, 90) + vx * u; y = 380 + r.uniform(-50, 50) + vy * u + 900 * u * u
            circ(c, x, y, r.uniform(2.5, 6) * (1 - u / .7)); c.set_source_rgb(.97, .97, .93); c.fill()
    petals(c, ev, True)


def post_ukiyo(img, st):
    ev = st["qe"]
    f = img.astype(np.float32) * (WASHI * WOOD)[..., None] * np.array([.90, .96, 1.0], np.float32)
    img = f.clip(0, 255).astype(np.uint8)
    if st["style"] == "ukiyo":
        if 2.0 <= ev < 2.07: img = 255 - img
        elif 2.07 <= ev < 2.3: img = cv2.addWeighted(img, 1, np.full_like(img, 255), .45 * (1 - (ev - 2.07) / .23), 0)
        sh = 0
        if 1.0 <= ev < 1.5: sh = 9 * math.exp(-(ev - 1.0) * 7)
        if 2.0 <= ev < 2.4: sh = max(sh, 8 * math.exp(-(ev - 2.0) * 8))
        img = shake(img, sh, ev)
    return finish_panel(img, st["q"], vig=.55, grain=3)


# =============================== panel ======================================
BGS = {}
BACK = {"paper": back_paper, "comic": back_comic, "synth": back_synth, "glass": back_glass, "ukiyo": back_ukiyo, "ukiyo2": back_ukiyo}
FRONT = {"paper": front_paper, "comic": front_comic, "synth": front_synth, "glass": front_glass, "ukiyo": front_ukiyo, "ukiyo2": front_ukiyo}
POST = {"paper": post_paper, "comic": post_comic, "synth": post_synth, "glass": post_glass, "ukiyo": post_ukiyo, "ukiyo2": post_ukiyo}
KNIGHT = {"paper": knight_paper, "synth": knight_synth}


def strip(L, qe):
    off = int(L["sp"] * qe + 40)
    return np.ascontiguousarray(L["img"][:, off:off + PW])


def panel(style, t, ev, seed=0):
    stp = STEP[style]
    q = math.floor(t * stp + 1e-6) / stp
    qe = math.floor(ev * stp + 1e-6) / stp
    rng = np.random.default_rng(int(q * 100) + seed)
    B = BGS[style]
    acc = B["sky"][..., :3].astype(np.float32)
    for L in B["layers"]:
        cr = strip(L, qe)
        if style == "paper":
            cr = np.roll(cr, int(rng.integers(-1, 2)), 0)        # stop-motion jitter
        if L.get("sway"):
            k = L["sway"] * math.sin(q * 2.2 + L["sp"])
            cr = cv2.warpAffine(cr, np.float32([[1, k, -k * L["base"]], [0, 1, 0]]), (PW, PH), borderMode=cv2.BORDER_REPLICATE)
        if "neon" in L:
            cr = (cr.astype(np.float32) * neon_level(qe, L["neon"])).astype(np.uint8)
        K.over(acc, cr)
    base = np.dstack([acc.clip(0, 255).astype(np.uint8), np.full(acc.shape[:2], 255, np.uint8)])
    s, base = np_surf(base); c = cairo.Context(s)
    P = pose(style, q, qe)
    st = dict(t=t, q=q, ev=ev, qe=qe, P=P, rng=rng, style=style)
    BACK[style](c, st)
    if style in KNIGHT: KNIGHT[style](c, st)
    else: draw_knight(c, P, style)
    for L in B["front"]:
        fs, _keep = np_surf(strip(L, qe)); c.set_source_surface(fs); c.paint()
    FRONT[style](c, st)
    s.flush()
    return POST[style](base[..., :3].copy(), st)


# =============================== page layer ==================================
def heading(c, alpha):
    c.save()
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70); a = c.text_extents("One ")[4]
    c.select_font_face("Lora", 1, 1); c.set_font_size(78); b = c.text_extents("knight")[4]
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70); d = c.text_extents(",")[4]
    x = W / 2 - (a + b + d) / 2; y = 225
    c.set_source_rgba(1, 1, 1, alpha); c.move_to(x, y); c.show_text("One ")
    c.select_font_face("Lora", 1, 1); c.set_font_size(78); c.set_source_rgba(*GOLDT, alpha); c.move_to(x + a, y); c.show_text("knight")
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70); c.set_source_rgba(1, 1, 1, alpha); c.move_to(x + a + b, y); c.show_text(",")
    parts = [("5 ", (1, 1, 1)), ("NEW", GOLDT), (" AI animation styles", (1, 1, 1))]
    fs = 70
    c.select_font_face("Poppins", 0, 1); c.set_font_size(fs)
    tw = sum(c.text_extents(p)[4] for p, _ in parts)
    if tw > 1000: fs = 70 * 1000 / tw; c.set_font_size(fs); tw = sum(c.text_extents(p)[4] for p, _ in parts)
    x = W / 2 - tw / 2
    for p, col in parts:
        c.set_source_rgba(*col, alpha); c.move_to(x, 310); c.show_text(p); x += c.text_extents(p)[4]
    c.select_font_face("Poppins", 0, 0); c.set_font_size(30); t = "(same knight, new world)"; e = c.text_extents(t)[4]
    c.set_source_rgba(.75, .75, .78, alpha); c.move_to(W / 2 - e / 2, 362); c.show_text(t)
    c.restore()


def list_draw(c, active, alpha, since):
    c.save()
    for i, (_, _, _, label) in enumerate(SEGS):
        y = 760 + i * 92
        on = i == active; seen = i <= active
        c.select_font_face("Poppins", 0, 1); c.set_font_size(34)
        c.set_source_rgba(*(GOLDT if on else (.62, .62, .66)), alpha); c.move_to(70, y); c.show_text(f"{i + 1})")
        if seen:
            u = ease(since / .22) if on else 1.0
            fsz = 36 if on else 31
            c.select_font_face("Poppins", 0, 1 if on else 0); c.set_font_size(fsz)
            w = c.text_extents(label)[4]
            if w > 278: c.set_font_size(fsz * 278 / w)
            c.set_source_rgba(*((1, 1, 1) if on else (.78, .78, .82)), alpha * u); c.move_to(124 + 18 * (1 - u), y); c.show_text(label)
        if on:
            u = since / .25; sc = 1 + .6 * math.sin(math.pi * min(1, u)) if u < 1 else 1
            c.new_sub_path(); c.set_source_rgba(*GOLDT, alpha); c.arc(54, y - 12, 6 * sc, 0, TAU); c.fill()
    c.restore()


def init():
    global COMIC_HIT, SYNTH_D1, GLASS_CREST
    BGS["paper"] = bg_paper(); BGS["comic"] = bg_comic(); BGS["synth"] = bg_synth()
    BGS["glass"] = bg_glass(); BGS["ukiyo"] = bg_ukiyo(); BGS["ukiyo2"] = bg_ukiyo(True)
    Pc = pose("comic", 3.5, 1.0); COMIC_HIT = bp(Pc, crest(Pc)) + [52, -18]
    Ps = pose("synth", 7.02, 1.52); hd, u = sword_geo(Ps); SYNTH_D1 = bp(Ps, hd + u * 128)
    Pg = pose("glass", 11.0, 2.5); GLASS_CREST = bp(Pg, crest(Pg))


def main(tests=None):
    init()
    STARS = stars_bg()
    PM = rounded_mask(PW, PH, 28); TM = rounded_mask(TILE_W, TILE_H, 18)
    # soft ambient glow of the panel onto the page (quarter-res blurred rounded rect)
    gm = np.zeros((H // 4, W // 4), np.float32)
    cv2.rectangle(gm, (PX // 4, PY // 4), ((PX + PW) // 4, (PY + PH) // 4), 1.0, -1)
    GLOW = cv2.resize(cv2.GaussianBlur(gm, (0, 0), 14), (W, H))[..., None]

    def place(fr, img, x, y, m):
        h, w = img.shape[:2]; x0, y0 = int(round(x)), int(round(y))
        reg = fr[y0:y0 + h, x0:x0 + w].astype(np.float32)
        fr[y0:y0 + h, x0:x0 + w] = (reg * (1 - m) + img.astype(np.float32) * m).astype(np.uint8)

    def frame(i):
        t = i / FPS
        fr = STARS.copy()
        s = surf(W, H); c = cairo.Context(s)
        if t < 15.5:
            k = [j for j, (a, b, _, _) in enumerate(SEGS) if a <= t < b][0]
            a, b, style, _ = SEGS[k]
            dt = t - a
            img = panel(style, t, dt)                  # walk runs on global time -> match cut
            fl = [90, 45, 18]; fi = int(round(dt * FPS))
            if k > 0 and fi < 3: img = cv2.convertScaleAbs(img, alpha=1.0, beta=fl[fi])
            sc = 1 + 0.035 * max(0, 1 - dt / 0.18) if k > 0 else 1
            if sc != 1:
                img = cv2.resize(img, None, fx=sc, fy=sc); oy, ox = (img.shape[0] - PH) // 2, (img.shape[1] - PW) // 2
                img = img[oy:oy + PH, ox:ox + PW]
            col = cv2.resize(img, (1, 1), interpolation=cv2.INTER_AREA).reshape(3).astype(np.float32)
            fr = (fr.astype(np.float32) + GLOW * col * .42).clip(0, 255).astype(np.uint8)
            place(fr, img, PX, PY, PM)
            heading(c, 1.0); list_draw(c, k, 1.0, dt if k > 0 else 9)   # first item fully visible on frame 0 (thumbnail)
            rrect(c, PX + 1, PY + 1, PW - 2, PH - 2, 27); c.set_source_rgba(1, 1, 1, .16); c.set_line_width(2); c.stroke()
        else:
            u = t - 15.5
            fade = max(0, 1 - u / 0.3)
            if fade > 0:
                heading(c, fade); list_draw(c, 4, fade, 9)
            m = ease(u / 0.5)
            tx, ty = TILES[4][1], TILES[4][2]
            w = int(PW + (TILE_W - PW) * m); h = int(PH + (TILE_H - PH) * m)
            x = PX + (tx - PX) * m; y = PY + (ty - PY) * m
            for j, (st, x2, y2, ev0) in enumerate(TILES):
                if j == 4: continue
                d = ease((u - 0.15 - j * 0.07) / 0.35)
                if d <= 0: continue
                img = cv2.resize(panel(st, t, ev0 + u, seed=j), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
                sc = 0.85 + 0.15 * d
                tw, th = int(TILE_W * sc), int(TILE_H * sc)
                imgs = cv2.resize(img, (tw, th)); ms = cv2.resize(TM, (tw, th))[..., None]
                place(fr, imgs, x2 + (TILE_W - tw) / 2, y2 + (TILE_H - th) / 2, ms * d)
            img = cv2.resize(panel("ukiyo", t, t - 12.0), (w, h), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(PM if m < .5 else TM, (w, h))[..., None]
            place(fr, img, x, y, mm)
            if u > 0.45:
                steps = [0.6, 1.08, 0.97, 1.0]; kk = min(3, int((u - 0.45) * 12))
                cta(c, steps[kk], min(1, (u - 0.45) / 0.15))
        s.flush()
        ov = to_np(s).astype(np.float32); a = ov[..., 3:4] / 255
        return (ov[..., :3] + fr.astype(np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)

    if tests:
        for tt in tests:
            cv2.imwrite(os.path.join(HERE, f"test2_{tt:.2f}.jpg"), frame(int(round(tt * FPS))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return
    tmp = os.path.join(HERE, "video2_tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                         stdin=subprocess.PIPE)
    for i in range(NF):
        p.stdin.write(np.ascontiguousarray(frame(i)).tobytes())
        if i % 60 == 0: print("frame", i, flush=True)
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, os.path.join(HERE, "video2.mp4"))


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or None)
