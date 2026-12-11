"""One knight, 5 AI animation styles (w84itclips reel, 18 s, 9:16).

Render:  python3 music.py && python3 knight.py
         ffmpeg -i video.mp4 -i music.wav -map 0:v -map 1:a -c:v copy -c:a aac -shortest out.mp4
Test frames:  python3 knight.py 1.0 7.0 17.5
Needs: numpy, opencv-python, cairocffi, ffmpeg, fonts Poppins + Lora.
"""
import math, sys, os, subprocess
import numpy as np, cv2
import cairocffi as cairo

HERE = os.path.dirname(os.path.abspath(__file__))


def surf(w, h):
    return cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)


def to_np(s):
    s.flush()
    a = np.ndarray((s.get_height(), s.get_width(), 4), np.uint8, buffer=s.get_data())
    return a.copy()


def np_surf(a):
    a = np.ascontiguousarray(a)
    return cairo.ImageSurface.create_for_data(memoryview(a).cast("B"), cairo.FORMAT_ARGB32,
                                              a.shape[1], a.shape[0], a.shape[1] * 4), a


def rrect(c, x, y, w, h, r):
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    c.close_path()


W, H, FPS, DUR = 1080, 1920, 30, 18.0
NF = int(DUR * FPS)
PW, PH = 540, 960                       # style panel
PX, PY = 420, 470                       # panel position on the page
GY = 835                                # ground line inside the panel
HIPX, HIPY, KS = 250, 622, 1.12         # knight placement
STEEL = (0.68, 0.72, 0.80); DSTEEL = (0.38, 0.41, 0.49); GOLD = (0.93, 0.74, 0.30)
NAVY = (0.16, 0.24, 0.52); DNAVY = (0.09, 0.13, 0.30); LEATHER = (0.40, 0.25, 0.15)
SILVER = (0.90, 0.92, 0.96); PLUME = (0.22, 0.40, 0.82); VISOR = (0.06, 0.06, 0.09)

SEGS = [(0.0, 2.5, "clay", "Claymation"), (2.5, 5.5, "anime", "Anime"), (5.5, 8.5, "pixel", "Pixel Art"),
        (8.5, 12.0, "3d", "3D Animation"), (12.0, 15.5, "story", "Storybook")]
STEP = {"clay": 12, "anime": 15, "pixel": 8, "3d": 30, "story": 12, "story2": 12}


def mul(c, k): return tuple(min(1, max(0, v * k)) for v in c)


# =============================== geometry ====================================
def chaikin(pts, it=2):
    p = np.asarray(pts, float)
    for _ in range(it):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def ell(cx, cy, rx, ry, rot=0, n=36):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = rx * np.cos(a), ry * np.sin(a)
    cr, sr = math.cos(rot), math.sin(rot)
    return np.stack([cx + x * cr - y * sr, cy + x * sr + y * cr], 1)


def capsule(p0, p1, w0, w1, n=10):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0; L = np.hypot(*d) + 1e-6; u = d / L; nrm = np.array([-u[1], u[0]])
    pts = []
    for a in np.linspace(-math.pi / 2, math.pi / 2, n):
        pts.append(p1 + (u * math.cos(a) + nrm * math.sin(a)) * w1 / 2)
    for a in np.linspace(math.pi / 2, 3 * math.pi / 2, n):
        pts.append(p0 + (u * math.cos(a) + nrm * math.sin(a)) * w0 / 2)
    return np.array(pts)


def walk_pose(ph):
    bob = -5 * math.cos(2 * ph)
    a1 = 0.45 * math.sin(ph); a2 = -a1
    b1 = 0.75 * max(0, math.cos(ph)); b2 = 0.75 * max(0, -math.cos(ph))
    return dict(ph=ph, bob=bob, a1=a1, a2=a2, b1=b1, b2=b2, arm=-0.22 * math.sin(ph))


def leg_parts(a, b, off, dark):
    L = 92
    hip = np.array([off, 2.0])
    knee = hip + L * np.array([math.sin(a), math.cos(a)])
    foot = knee + L * np.array([math.sin(a - b), math.cos(a - b)])
    k = 0.72 if dark else 1.0
    u = (foot - knee) / L; n = np.array([-u[1], u[0]])
    parts = [("leather", capsule(hip, knee, 44, 36), mul(DSTEEL, k)),
             ("metal", capsule(hip + (knee - hip) * .15, knee, 40, 34), mul(STEEL, k)),
             ("metal", capsule(knee, foot - u * 10, 34, 28), mul(STEEL, k)),
             ("gold", capsule(knee + u * 14 + n * 6, foot - u * 22 + n * 5, 5, 4), mul(GOLD, k)),
             ("gold", ell(knee[0] + 6, knee[1], 22, 19, a), mul(GOLD, k)),
             ("metal", ell(knee[0] + 6, knee[1], 16, 14, a), mul(STEEL, k * 1.05)),
             ("metal", chaikin([(foot[0] - 18, foot[1] - 32), (foot[0] + 10, foot[1] - 36), (foot[0] + 40, foot[1] - 14),
                                (foot[0] + 50, foot[1] + 2), (foot[0] - 20, foot[1] + 4)], 1), mul(STEEL, k * .9)),
             ("gold", np.array([(foot[0] - 18, foot[1] - 2), (foot[0] + 48, foot[1] - 2), (foot[0] + 50, foot[1] + 4), (foot[0] - 20, foot[1] + 4)]), mul(GOLD, k))]
    return parts


def heater(c0, w, h, rot=0.0):
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, -h * .05), (w * .3, h * .3), (0, h / 2), (-w * .3, h * .3), (-w / 2, -h * .05)]
    p = chaikin(pts, 1)
    cr, sr = math.cos(rot), math.sin(rot)
    return np.stack([c0[0] + p[:, 0] * cr - p[:, 1] * sr, c0[1] + p[:, 0] * sr + p[:, 1] * cr], 1)


def knight_parts(P):
    ph = P["ph"]
    w = [12 * math.sin(ph * 2 + i) for i in range(3)]
    parts = []
    # cape (long, heavy)
    parts.append(("cloth", chaikin([(-20, -168), (-44, -150), (-70 + w[0] * .4, -40), (-104 + w[1], 80), (-130 + w[2], 172),
                                    (-70 + w[1] * .6, 160), (-30, 80), (-10, -130)]), DNAVY))
    parts.append(("gold", chaikin([(-130 + w[2], 172), (-70 + w[1] * .6, 160), (-72 + w[1] * .6, 168), (-128 + w[2], 180)], 1), mul(GOLD, .8)))
    # back tabard flap
    parts.append(("cloth", chaikin([(-42, -6), (-8, -6), (-14 + w[0] * .3, 80), (-48 + w[0] * .3, 74)], 1), mul(NAVY, .7)))
    parts += leg_parts(P["a2"], P["b2"], -8, True)
    # far pauldron
    parts.append(("metal", ell(-22, -162, 46, 34, -0.2), mul(STEEL, .7)))
    # far arm + broadsword
    # optional sword pose P["sword"] = (upper-arm angle, forearm angle, blade angle); default = walking carry
    ua, fa, ang = P.get("sword", (0.7, 1.55, -0.42 + 0.04 * math.sin(ph * 2)))
    sh = np.array([-10.0, -150]); el = sh + 58 * np.array([math.sin(ua), math.cos(ua)])
    hd = el + 54 * np.array([math.sin(fa), math.cos(fa)])
    parts.append(("metal", capsule(sh, el, 32, 28), mul(STEEL, .72)))
    parts.append(("metal", capsule(el, hd, 28, 26), mul(STEEL, .72)))
    u = np.array([math.cos(ang), math.sin(ang)]); n = np.array([-u[1], u[0]])
    tip = hd + u * 200
    parts.append(("silver", np.array([hd + u * 16 + n * 10, tip - u * 26 + n * 8, tip, tip - u * 26 - n * 8, hd + u * 16 - n * 10]), SILVER))
    parts.append(("dark", np.array([hd + u * 22 + n * 2, tip - u * 40 + n * 1.5, tip - u * 40 - n * 1.5, hd + u * 22 - n * 2]), mul(STEEL, .6)))
    parts.append(("gold", chaikin([hd + u * 10 + n * 30, hd + u * 18 + n * 26, hd + u * 16, hd + u * 18 - n * 26, hd + u * 10 - n * 30, hd + u * 6], 1), GOLD))
    parts.append(("cloth", capsule(hd - u * 24, hd + u * 8, 12, 12), PLUME))
    parts.append(("gold", ell(*(hd - u * 30), 9, 9), GOLD))
    parts.append(("metal", ell(*hd, 19, 17), mul(STEEL, .72)))
    # torso: barrel chest, tabard, trims, belt, far tasset
    parts.append(("metal", chaikin([(-30, -6), (8, -6), (6, 40), (-28, 44)], 1), mul(STEEL, .75)))
    parts.append(("metal", chaikin([(-36, -176), (30, -182), (54, -146), (54, -84), (40, -32), (30, -2), (-32, -2), (-46, -60), (-48, -136)]), STEEL))
    parts.append(("cloth", chaikin([(-18, -150), (42, -150), (50, -86), (40, -14), (-22, -14), (-28, -90)], 1), NAVY))
    parts.append(("gold", chaikin([(-18, -150), (42, -150), (42, -142), (-16, -142)], 1), GOLD))
    parts.append(("silver", ell(18, -100, 15, 15), SILVER))
    parts.append(("leather", np.array([(-38, -18), (44, -18), (42, 4), (-36, 4)]), LEATHER))
    parts.append(("gold", chaikin([(18, -24), (40, -24), (40, 10), (18, 10)], 1), GOLD))
    # gorget
    parts.append(("metal", ell(2, -176, 36, 16), mul(STEEL, .9)))
    # near leg + tassets + front tabard flap
    parts += leg_parts(P["a1"], P["b1"], 8, False)
    tq = 0.12 * math.sin(ph)
    parts.append(("metal", chaikin([(-8, -4), (40, -4), (44 + 10 * tq, 30), (0 + 10 * tq, 36)], 1), STEEL))
    parts.append(("metal", chaikin([(-4 + 10 * tq, 28), (44 + 12 * tq, 24), (48 + 16 * tq, 54), (4 + 16 * tq, 60)], 1), mul(STEEL, .94)))
    parts.append(("gold", chaikin([(4 + 16 * tq, 56), (48 + 16 * tq, 50), (48 + 16 * tq, 56), (4 + 16 * tq, 62)], 1), GOLD))
    parts.append(("cloth", chaikin([(26, -6), (52, -6), (56 + w[0] * .3, 86), (30 + w[0] * .3, 90)], 1), NAVY))
    parts.append(("gold", chaikin([(30 + w[0] * .3, 82), (56 + w[0] * .3, 78), (56 + w[0] * .3, 86), (30 + w[0] * .3, 90)], 1), GOLD))
    # helmet with big plume
    parts.append(("cloth", chaikin([(-2, -262), (-30, -282), (-78, -270), (-112, -232), (-88, -238), (-58, -244), (-20, -236)], 1), PLUME))
    parts.append(("metal", chaikin([(-36, -190), (-40, -242), (-20, -270), (22, -272), (44, -250), (48, -210), (40, -178), (-26, -176)]), STEEL))
    parts.append(("dark", np.array([(14, -230), (50, -232), (50, -220), (16, -218)]), VISOR))
    parts.append(("dark", np.array([(30, -218), (40, -218), (40, -186), (30, -186)]), VISOR))
    parts.append(("gold", np.array([(-4, -272), (6, -272), (8, -178), (-2, -178)]), GOLD))
    parts.append(("gold", chaikin([(-38, -196), (44, -196), (44, -186), (-38, -186)], 1), GOLD))
    # massive near pauldron
    parts.append(("gold", ell(-6, -156, 70, 50, -0.18), GOLD))
    parts.append(("metal", ell(-6, -158, 62, 44, -0.18), STEEL))
    parts.append(("metal", ell(-8, -128, 50, 22, -0.1), mul(STEEL, .9)))
    parts.append(("gold", chaikin([(-56, -126), (40, -132), (38, -122), (-54, -114)], 1), GOLD))
    for rx, ry in ((-40, -150), (-6, -176), (30, -166)):
        parts.append(("gold", ell(rx, ry, 5, 5), GOLD))
    # near arm with gauntlet + heater shield
    # optional shield pose P["shield"] = (upper-arm angle, forearm angle, shield tilt); default = arm swing
    a, fa2, srot = P.get("shield", (P["arm"], P["arm"] + 0.9, P["arm"] * .5))
    sh = np.array([4.0, -146]); el = sh + 60 * np.array([math.sin(a), math.cos(a)])
    hd = el + 56 * np.array([math.sin(fa2), math.cos(fa2)])
    parts.append(("metal", capsule(sh, el, 34, 30), STEEL))
    parts.append(("metal", capsule(el, hd, 30, 28), STEEL))
    parts.append(("gold", ell(*(el + (hd - el) * .55), 19, 17), GOLD))
    parts.append(("metal", ell(*hd, 20, 18), STEEL))
    c0 = (el + hd) / 2 + [16, 18]
    parts.append(("gold", heater(c0, 128, 160, srot), GOLD))
    parts.append(("cloth", heater(c0 + [0, -2], 112, 142, srot), NAVY))
    rays = []
    for i in range(12):
        t = i / 12 * 2 * math.pi
        rays.append(c0 + [0, -12] + 36 * np.array([math.cos(t), math.sin(t)])); rays.append(c0 + [0, -12] + 20 * np.array([math.cos(t + 0.26), math.sin(t + 0.26)]))
    parts.append(("silver", np.array(rays), SILVER))
    parts.append(("silver", ell(*(c0 + [0, -12]), 18, 18), SILVER))
    parts.append(("gold", ell(*(c0 + [0, -12]), 8, 8), GOLD))
    return parts


# =============================== knight painters =============================
def path(c, pts):
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.close_path()


def bbox(pts):
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def paint_part(c, kind, pts, col, style, rng):
    x0, y0, x1, y1 = bbox(pts)
    if style == "clay":
        g = cairo.RadialGradient(x0 + (x1 - x0) * .3, y0 + (y1 - y0) * .25, 1, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * .75)
        g.add_color_stop_rgb(0, *mul(col, 1.18)); g.add_color_stop_rgb(1, *mul(col, .68))
        path(c, pts); c.set_source(g); c.fill()
    elif style in ("anime", "pixel"):
        path(c, pts); c.set_source_rgb(*col); c.fill()
        g = cairo.LinearGradient(x0, y0, x1, y1)
        g.add_color_stop_rgba(0, 0, 0, 0, 0); g.add_color_stop_rgba(.56, 0, 0, 0, 0)
        g.add_color_stop_rgba(.56, *mul(col, .55), 1); g.add_color_stop_rgba(1, *mul(col, .55), 1)
        path(c, pts); c.set_source(g); c.fill()
        if kind in ("metal", "silver", "gold") and style == "anime":
            c.save(); path(c, pts); c.clip()
            c.set_source_rgba(1, 1, 1, .75)
            c.move_to(x0 + (x1 - x0) * .18, y0); c.line_to(x0 + (x1 - x0) * .32, y0); c.line_to(x0, y0 + (y1 - y0) * .45); c.line_to(x0, y0 + (y1 - y0) * .3); c.close_path(); c.fill()
            c.restore()
        path(c, pts); c.set_source_rgb(.06, .04, .08); c.set_line_width(2.6 if style == "anime" else 1.0 / 0.25 * .9); c.stroke()
    elif style == "3d":
        g = cairo.LinearGradient(x0, y0, x1, y1)
        g.add_color_stop_rgb(0, *mul(col, 1.35)); g.add_color_stop_rgb(.45, *col); g.add_color_stop_rgb(1, *mul(col, .45))
        path(c, pts); c.set_source(g); c.fill()
        if kind in ("metal", "silver", "gold"):
            cx, cy = x0 + (x1 - x0) * .32, y0 + (y1 - y0) * .28
            g = cairo.RadialGradient(cx, cy, 0, cx, cy, max(x1 - x0, y1 - y0) * .35)
            g.add_color_stop_rgba(0, 1, 1, 1, .65); g.add_color_stop_rgba(1, 1, 1, 1, 0)
            c.save(); path(c, pts); c.clip(); c.set_source(g); c.paint(); c.restore()
    elif style in ("story", "story2"):
        for k, a in ((0, .55), (1, .4)):
            jp = pts + rng.normal(0, 1.6, pts.shape)
            path(c, jp); c.set_source_rgba(*mul(col, 1.08 if k else .95), a); c.fill()
        jp = pts + rng.normal(0, 0.9, pts.shape)
        path(c, jp); c.set_source_rgba(.20, .13, .10, .85); c.set_line_width(1.7); c.stroke()


def draw_knight(c, t, style, rng):
    P = walk_pose(2 * math.pi * t / 1.05)
    c.save(); c.translate(HIPX, HIPY + P["bob"]); c.scale(KS, KS)
    for kind, pts, col in knight_parts(P):
        paint_part(c, kind, pts, col, style, rng)
    c.restore()


# =============================== backgrounds =================================
SW = 1500


def noise_tex(h, w, sigma, seed, amp):
    r = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32)
    r = cv2.GaussianBlur(r, (0, 0), sigma); r = r / (r.std() + 1e-6)
    return 1 + amp * r


CLAY_TEX = noise_tex(PH, SW, 3, 1, 0.06) * noise_tex(PH, SW, 0.8, 2, 0.03)
PAPER = (noise_tex(PH, PW, 1.2, 3, 0.04) * noise_tex(PH, PW, 12, 4, 0.05))


def layer(h=PH, w=SW):
    s = surf(w, h); return s, cairo.Context(s)


def twisted_tree(c, x, base, h, col, rng, moss=None):
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    pts = [(x, base)]; cx = x
    for i in range(1, 7):
        cx += rng.uniform(-18, 18); pts.append((cx, base - h * i / 6))
    for wdt, alpha in ((h * .09, 1),):
        c.set_source_rgb(*col); c.set_line_width(wdt)
        c.move_to(*pts[0])
        for p in pts[1:]: c.line_to(*p)
        c.stroke()
    for i in range(2, 6):
        px, py = pts[i]; d = rng.choice([-1, 1]); L = h * rng.uniform(.25, .45)
        c.set_line_width(h * .035)
        c.move_to(px, py); c.curve_to(px + d * L * .4, py - L * .5, px + d * L * .8, py - L * .2, px + d * L, py - L * .6); c.stroke()
        if moss:
            c.set_source_rgba(*moss, .9); c.set_line_width(3)
            for j in range(3):
                mx = px + d * L * (.4 + .2 * j); my = py - L * .4
                c.move_to(mx, my); c.line_to(mx + rng.uniform(-4, 4), my + rng.uniform(30, 70)); c.stroke()
            c.set_source_rgb(*col)


def bg_clay():
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, PH)
    g.add_color_stop_rgb(0, .10, .15, .15); g.add_color_stop_rgb(.75, .36, .44, .36); g.add_color_stop_rgb(1, .30, .36, .28)
    c.set_source(g); c.paint()
    g = cairo.RadialGradient(380, 230, 10, 410, 250, 80)
    g.add_color_stop_rgb(0, .97, .95, .80); g.add_color_stop_rgb(1, .80, .78, .62)
    c.set_source(g); c.arc(410, 250, 62, 0, 7); c.fill()
    rng = np.random.default_rng(4)
    far, c = layer()
    for x in np.arange(0, SW, 120):
        twisted_tree(c, x + rng.uniform(-30, 30), 760, rng.uniform(260, 380), (.17, .23, .18), rng)
    mid, c = layer()
    for x in np.arange(60, SW, 330):
        twisted_tree(c, x + rng.uniform(-40, 40), 820, rng.uniform(420, 560), (.20, .16, .11), rng, moss=(.36, .46, .24))
    grd, c = layer()
    c.move_to(0, GY - 20)
    for x in range(0, SW + 20, 20): c.line_to(x, GY - 10 + 8 * math.sin(x / 70))
    c.line_to(SW, PH); c.line_to(0, PH); c.close_path()
    g = cairo.LinearGradient(0, GY - 20, 0, PH); g.add_color_stop_rgb(0, .36, .31, .20); g.add_color_stop_rgb(1, .20, .17, .11)
    c.set_source(g); c.fill()
    for x in np.arange(40, SW, 210):
        px = x + rng.uniform(-30, 30); py = rng.uniform(870, 930)
        c.set_source_rgb(.12, .22, .22); c.save(); c.translate(px, py); c.scale(1, .28); c.arc(0, 0, rng.uniform(50, 90), 0, 7); c.restore(); c.fill()
        c.set_source_rgba(.7, .8, .75, .35); c.save(); c.translate(px - 15, py - 4); c.scale(1, .2); c.arc(0, 0, 20, 0, 7); c.restore(); c.fill()
        for k in range(4):  # reeds
            rx = px + rng.uniform(-60, 60); c.set_source_rgb(.28, .34, .16); c.set_line_width(4)
            c.move_to(rx, GY + 10); c.line_to(rx + rng.uniform(-6, 6), GY - rng.uniform(50, 90)); c.stroke()
            c.set_source_rgb(.30, .18, .10); c.save(); c.translate(rx, GY - 70); c.scale(.4, 1); c.arc(0, 0, 12, 0, 7); c.restore(); c.fill()
    out = []
    for s, sp in ((far, 20), (mid, 60), (grd, 140)):
        a = to_np(s).astype(np.float32)
        a[..., :3] *= CLAY_TEX[..., None]
        out.append((np.clip(a, 0, 255).astype(np.uint8), sp))
    sk = to_np(sky).astype(np.float32); sk[..., :3] *= CLAY_TEX[:, :PW, None]
    return np.clip(sk, 0, 255).astype(np.uint8), out


def bg_anime():
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, 760)
    g.add_color_stop_rgb(0, .16, .05, .12); g.add_color_stop_rgb(.55, .62, .14, .08); g.add_color_stop_rgb(1, .98, .52, .16)
    c.set_source(g); c.paint()
    rng = np.random.default_rng(6)
    for i in range(6):  # cel smoke clouds
        x, y, r = rng.uniform(0, PW), rng.uniform(80, 420), rng.uniform(60, 120)
        c.set_source_rgb(.22, .08, .12)
        for k in range(4): c.arc(x + k * r * .55, y + rng.uniform(-10, 10), r * rng.uniform(.5, .8), 0, 7); c.fill()
        c.set_source_rgb(.55, .17, .14)
        for k in range(4): c.arc(x + k * r * .55 - 6, y - r * .25, r * .35, math.pi, 2 * math.pi); c.fill()
    far, c = layer()
    for x in np.arange(100, SW, 480):
        h = rng.uniform(280, 360)
        c.move_to(x - 260, 780); c.line_to(x - 40, 780 - h); c.line_to(x + 40, 780 - h); c.line_to(x + 260, 780); c.close_path()
        c.set_source_rgb(.20, .08, .16); c.fill()
        c.move_to(x - 40, 780 - h); c.line_to(x + 40, 780 - h); c.line_to(x + 18, 780 - h + 20); c.line_to(x - 22, 780 - h + 18); c.close_path()
        c.set_source_rgb(1, .62, .2); c.fill()
        c.set_source_rgb(1, .45, .1); c.set_line_width(7)
        c.move_to(x, 780 - h + 18); c.curve_to(x + 30, 780 - h * .6, x - 20, 780 - h * .3, x + 40, 780); c.stroke()
    mid, c = layer()
    for x in np.arange(30, SW, 170):
        h = rng.uniform(120, 260); w2 = rng.uniform(40, 70)
        pts = [(x - w2, 800), (x - w2 * .5, 800 - h * .6), (x - w2 * .1, 800 - h), (x + w2 * .3, 800 - h * .7), (x + w2, 800)]
        path(c, pts); c.set_source_rgb(.10, .06, .09); c.fill()
        path(c, [(x - w2 * .1, 800 - h), (x + w2 * .3, 800 - h * .7), (x + w2, 800), (x + w2 * .7, 800), (x + w2 * .1, 800 - h * .7)])
        c.set_source_rgb(.85, .30, .12); c.fill()
    grd, c = layer()
    c.rectangle(0, GY - 14, SW, PH); c.set_source_rgb(.13, .08, .10); c.fill()
    c.rectangle(0, GY - 14, SW, 6); c.set_source_rgb(.55, .20, .12); c.fill()
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    for x in np.arange(0, SW, 90):
        c.set_source_rgb(1, .55, .12); c.set_line_width(3)
        y = rng.uniform(GY + 10, 900); c.move_to(x, y)
        for k in range(4): c.line_to(x + 20 * (k + 1) + rng.uniform(-5, 5), y + rng.uniform(-10, 10))
        c.stroke()
    g = cairo.LinearGradient(0, 905, 0, PH); g.add_color_stop_rgb(0, 1, .75, .25); g.add_color_stop_rgb(1, 1, .35, .06)
    c.rectangle(0, 910, SW, PH); c.set_source(g); c.fill()
    for x in np.arange(0, SW, 70):
        c.set_source_rgb(.25, .10, .08); c.save(); c.translate(x + rng.uniform(0, 30), rng.uniform(925, 950)); c.scale(1, .3)
        c.arc(0, 0, rng.uniform(14, 26), 0, 7); c.restore(); c.fill()
    return to_np(sky), [(to_np(far), 15), (to_np(mid), 55), (to_np(grd), 140)]


LR = 4  # pixel art downscale


def bg_pixel():
    pw, ph, sw = PW // LR, PH // LR, SW // LR
    sky = surf(pw, ph); c = cairo.Context(sky); c.set_antialias(cairo.ANTIALIAS_NONE)
    bands = [(.04, .06, .14), (.06, .10, .22), (.08, .16, .30), (.10, .24, .38), (.14, .32, .46)]
    for i, col in enumerate(bands):
        c.rectangle(0, i * ph / 5, pw, ph / 5 + 1); c.set_source_rgb(*col); c.fill()
    rng = np.random.default_rng(9)
    far = surf(sw, ph); c = cairo.Context(far); c.set_antialias(cairo.ANTIALIAS_NONE)
    for x in range(0, sw, 9):
        h = rng.integers(20, 70); c.set_source_rgb(.16, .34, .50)
        c.move_to(x, 0); c.line_to(x + 9, 0); c.line_to(x + 4, h); c.close_path(); c.fill()
    for x in range(0, sw, 23):
        h = rng.integers(25, 60); c.set_source_rgb(.30, .55, .70)
        c.move_to(x, 205); c.line_to(x + 6, 205 - h); c.line_to(x + 12, 205); c.close_path(); c.fill()
        c.set_source_rgb(.62, .85, .95); c.rectangle(x + 5, 205 - h + 4, 1, h - 8); c.fill()
    mid = surf(sw, ph); c = cairo.Context(mid); c.set_antialias(cairo.ANTIALIAS_NONE)
    for x in range(0, sw, 14):
        h = rng.integers(14, 46)
        c.set_source_rgb(.45, .75, .90); c.move_to(x, 0); c.line_to(x + 8, 0); c.line_to(x + 4, h); c.close_path(); c.fill()
        c.set_source_rgb(.85, .97, 1); c.rectangle(x + 2, 0, 1, h * .6); c.fill()
    grd = surf(sw, ph); c = cairo.Context(grd); c.set_antialias(cairo.ANTIALIAS_NONE)
    gy = GY // LR - 3
    c.rectangle(0, gy, sw, ph); c.set_source_rgb(.70, .86, .95); c.fill()
    c.rectangle(0, gy, sw, 2); c.set_source_rgb(.95, 1, 1); c.fill()
    c.rectangle(0, gy + 8, sw, ph); c.set_source_rgb(.50, .70, .85); c.fill()
    for x in range(0, sw, 11):
        c.set_source_rgb(.95, 1, 1); c.rectangle(x + rng.integers(0, 8), gy + rng.integers(10, 28), 3, 1); c.fill()
    return to_np(sky), [(to_np(far), 18 / LR), (to_np(mid), 60 / LR), (to_np(grd), 140 / LR)]


def bg_3d():
    sky, c = layer(PH, PW)
    g = cairo.LinearGradient(0, 0, 0, PH)
    g.add_color_stop_rgb(0, .02, .03, .09); g.add_color_stop_rgb(.7, .07, .10, .20); g.add_color_stop_rgb(1, .05, .07, .12)
    c.set_source(g); c.paint()
    for rr, a in ((220, .10), (130, .18), (85, .35)):
        g = cairo.RadialGradient(120, 190, 40, 120, 190, rr); g.add_color_stop_rgba(0, .8, .9, 1, a); g.add_color_stop_rgba(1, .8, .9, 1, 0)
        c.set_source(g); c.arc(120, 190, rr, 0, 7); c.fill()
    g = cairo.RadialGradient(108, 178, 5, 120, 190, 52); g.add_color_stop_rgb(0, 1, 1, .98); g.add_color_stop_rgb(1, .80, .86, .95)
    c.set_source(g); c.arc(120, 190, 48, 0, 7); c.fill()
    for i in range(5):  # god rays
        c.move_to(120, 190); c.line_to(300 + i * 70, PH); c.line_to(340 + i * 70, PH); c.close_path()
        c.set_source_rgba(.7, .8, 1, .035); c.fill()
    rng = np.random.default_rng(12)
    far, c = layer()
    for x in np.arange(0, SW, 70):
        twisted_tree(c, x + rng.uniform(-20, 20), 780, rng.uniform(300, 460), (.10, .14, .24), rng)
    mid, c = layer()
    for x in np.arange(40, SW, 260):
        twisted_tree(c, x + rng.uniform(-30, 30), 840, rng.uniform(480, 640), (.04, .05, .09), rng)
    grd, c = layer()
    g = cairo.LinearGradient(0, GY - 30, 0, PH); g.add_color_stop_rgb(0, .10, .13, .22); g.add_color_stop_rgb(1, .03, .04, .07)
    c.rectangle(0, GY - 20, SW, PH); c.set_source(g); c.fill()
    g = cairo.LinearGradient(0, GY - 20, 0, GY + 40); g.add_color_stop_rgba(0, .55, .65, .85, .35); g.add_color_stop_rgba(1, .55, .65, .85, 0)
    c.rectangle(0, GY - 20, SW, 60); c.set_source(g); c.fill()
    for x in np.arange(0, SW, 120):
        c.set_source_rgb(.06, .07, .11); c.save(); c.translate(x + rng.uniform(0, 60), rng.uniform(GY + 30, 940)); c.scale(1, .45)
        c.arc(0, 0, rng.uniform(16, 34), 0, 7); c.restore(); c.fill()
    farA = cv2.GaussianBlur(to_np(far), (0, 0), 3.5); midA = cv2.GaussianBlur(to_np(mid), (0, 0), 1.2)
    return to_np(sky), [(farA, 18), (midA, 60), (to_np(grd), 140)]


def wash(c, pts, col, a, rng, ink=True):
    for k in range(3):
        jp = pts + rng.normal(0, 3, pts.shape); path(c, jp); c.set_source_rgba(*col, a * (.6 if k else 1)); c.fill()
    if ink:
        jp = pts + rng.normal(0, 1.2, pts.shape)
        c.move_to(*jp[0])
        for p in jp[1:]: c.line_to(*p)
        c.set_source_rgba(.22, .15, .12, .7); c.set_line_width(1.6); c.stroke()


def bg_story(variant=1):
    sky, c = layer(PH, PW); rng = np.random.default_rng(20 + variant)
    g = cairo.LinearGradient(0, 0, 0, 800)
    if variant == 1:
        for o, col in ((0, (.62, .58, .78)), (.45, (.93, .66, .66)), (.8, (.99, .82, .60)), (1, (.99, .90, .72))): g.add_color_stop_rgb(o, *col)
    else:
        for o, col in ((0, (.30, .33, .42)), (.6, (.50, .54, .60)), (1, (.68, .70, .72))): g.add_color_stop_rgb(o, *col)
    c.set_source(g); c.paint()
    if variant == 1:
        c.set_source_rgba(1, .95, .7, .8); c.arc(360, 560, 70, 0, 7); c.fill()
    far, c = layer()
    if variant == 1:
        for x in np.arange(-100, SW, 360):
            h = rng.uniform(240, 360)
            pts = np.array([(x, 780), (x + 120, 780 - h * .7), (x + 180, 780 - h), (x + 260, 780 - h * .6), (x + 420, 780)], float)
            wash(c, chaikin(pts, 1), (.55, .52, .72), .55, rng)
    else:
        pts = np.array([(0, 780), (300, 640), (700, 600), (1100, 660), (SW, 780)], float); wash(c, chaikin(pts, 2), (.25, .27, .33), .7, rng)
        for bx, bw, bh in ((640, 40, 170), (690, 90, 110), (790, 40, 200), (840, 70, 120), (920, 38, 160)):
            p = np.array([(bx, 610), (bx, 610 - bh), (bx + bw * .5, 610 - bh - 30), (bx + bw, 610 - bh), (bx + bw, 610)], float)
            wash(c, p, (.16, .17, .22), .85, rng)
    mid, c = layer()
    for x in np.arange(0, SW, 280):
        h = rng.uniform(150, 230)
        pts = np.array([(x - 40, 830), (x + 40, 830 - h), (x + 120, 830 - h * .8), (x + 200, 830)], float)
        wash(c, pts, (.42, .46, .58) if variant == 1 else (.20, .22, .27), .6, rng)
        for k in range(3):
            tx = x + rng.uniform(0, 160); ty = 830 - rng.uniform(10, 60)
            c.set_source_rgba(.18, .25, .2, .8); c.move_to(tx, ty - 34); c.line_to(tx - 10, ty); c.line_to(tx + 10, ty); c.close_path(); c.fill()
    grd, c = layer()
    pts = np.array([(0, GY - 14)] + [(x, GY - 14 + 6 * math.sin(x / 50)) for x in range(0, SW + 1, 30)] + [(SW, PH), (0, PH)], float)
    wash(c, pts, (.80, .66, .42) if variant == 1 else (.45, .42, .38), .7, rng)
    for x in np.arange(0, SW, 60):
        sx, sy = x + rng.uniform(0, 40), rng.uniform(GY + 10, 940)
        wash(c, ell(sx, sy, rng.uniform(8, 18), rng.uniform(5, 9), 0, 10), (.55, .45, .35), .5, rng)
    return to_np(sky), [(to_np(far), 12), (to_np(mid), 40), (to_np(grd), 140)]


# =============================== panels ======================================
def over(dst, src):
    a = src[..., 3:4].astype(np.float32) / 255
    dst[...] = src[..., :3].astype(np.float32) + dst * (1 - a)


def crop_strip(strip, off, w):
    off = int(off) % (strip.shape[1] - w)
    return strip[:, off:off + w]


BGS = {}


def panel(style, tl, seed=0):
    """render one style panel at local time tl (seconds since the style started)"""
    q = math.floor(tl * STEP[style] + 1e-6) / STEP[style]
    rng = np.random.default_rng(int(q * 100) + seed)
    sky, layers = BGS[style]
    low = style == "pixel"
    w = PW // LR if low else PW
    acc = sky[..., :3].astype(np.float32).copy()
    for img, sp in layers:
        over(acc, crop_strip(img, sp * q + 40, w))
    base = np.dstack([acc.clip(0, 255).astype(np.uint8), np.full(acc.shape[:2], 255, np.uint8)])
    s, base = np_surf(base); c = cairo.Context(s)
    if low:
        c.set_antialias(cairo.ANTIALIAS_NONE); c.scale(1 / LR, 1 / LR)
    # dynamic scenery behind the knight
    if style == "clay":
        for i in range(5):
            x = (i * 160 - q * 25) % (PW + 200) - 100; y = 700 + 30 * math.sin(i)
            g = cairo.RadialGradient(x, y, 10, x, y, 140); g.add_color_stop_rgba(0, .85, .9, .85, .22); g.add_color_stop_rgba(1, .85, .9, .85, 0)
            c.set_source(g); c.save(); c.translate(x, y); c.scale(1, .35); c.translate(-x, -y); c.arc(x, y, 140, 0, 7); c.restore(); c.fill()
        for i in range(3):
            x = (i * 210 + 60 - q * 40) % PW; y = 520 + 40 * math.sin(q * 2 + i)
            g = cairo.RadialGradient(x, y, 1, x, y, 18); g.add_color_stop_rgba(0, .7, 1, .6, .9); g.add_color_stop_rgba(1, .7, 1, .6, 0)
            c.set_source(g); c.arc(x, y, 18, 0, 7); c.fill()
    if style == "3d":
        for i in range(6):
            x = (i * 190 + 80 - q * 60) % (PW + 100) - 50; y = 520 + (i * 53) % 180
            if math.sin(q * 1.7 + i * 2.1) > -0.6:
                for dx in (-9, 9):
                    g = cairo.RadialGradient(x + dx, y, 0, x + dx, y, 10); g.add_color_stop_rgba(0, 1, .85, .2, 1); g.add_color_stop_rgba(1, 1, .6, .1, 0)
                    c.set_source(g); c.arc(x + dx, y, 10, 0, 7); c.fill()
        for i in range(3):
            y = 700 + i * 50; off = (q * (12 + i * 6)) % 400
            g = cairo.LinearGradient(0, y - 40, 0, y + 40); g.add_color_stop_rgba(0, .6, .7, .9, 0); g.add_color_stop_rgba(.5, .6, .7, .9, .12); g.add_color_stop_rgba(1, .6, .7, .9, 0)
            c.rectangle(-off, y - 40, PW + 400, 80); c.set_source(g); c.fill()
        c.set_source_rgba(0, 0, 0, .45); c.save(); c.translate(HIPX + 10, GY + 2); c.scale(1, .12); c.arc(0, 0, 110, 0, 7); c.restore(); c.fill()
    if style in ("story", "story2"):
        if style == "story":
            x = PW + 120 - (q * 110) % (PW + 300); y = 300 + 20 * math.sin(q * 2)
            flap = math.sin(q * 9) * 28
            c.set_source_rgba(.18, .12, .12, .85)
            c.move_to(x - 40, y); c.curve_to(x - 10, y - 8, x + 30, y - 6, x + 60, y + 4); c.curve_to(x + 40, y + 6, x, y + 8, x - 40, y); c.fill()
            c.move_to(x - 50, y - 4); c.line_to(x - 66, y - 12); c.line_to(x - 46, y + 2); c.fill()
            c.move_to(x + 58, y + 2); c.curve_to(x + 80, y + 10, x + 96, y - 4, x + 110, y + 6); c.set_line_width(4); c.set_source_rgba(.18, .12, .12, .85); c.stroke()
            for s2 in (1, -0.6):
                c.move_to(x - 4, y - 4); c.line_to(x + 14, y - 50 - flap * s2); c.line_to(x + 36, y - 2); c.close_path(); c.fill()
        else:
            if (q * 3) % 4 < .35:
                c.set_source_rgba(1, 1, 1, .5); c.paint()
                c.set_source_rgba(1, 1, .9, .95); c.set_line_width(3)
                c.move_to(380, 0); c.line_to(350, 140); c.line_to(372, 150); c.line_to(330, 320); c.stroke()
            c.set_source_rgba(.25, .28, .35, .35); c.set_line_width(1.2)
            for i in range(60):
                x = (i * 37 + q * 300) % PW; y = (i * 91 + q * 900) % PH
                c.move_to(x, y); c.line_to(x - 8, y + 26); c.stroke()
    # knight
    if style == "3d":
        ks = surf(PW, PH); kc = cairo.Context(ks); draw_knight(kc, q, style, rng)
        k = to_np(ks); A = k[..., 3].astype(np.float32) / 255
        sh = np.roll(np.roll(A, 6, 0), 6, 1)
        rim = np.clip(A - sh, 0, 1); rim = cv2.GaussianBlur(rim, (0, 0), 1.2)
        kk = k.astype(np.float32)
        kk[..., 0] += rim * 255 * .9; kk[..., 1] += rim * 255 * .85; kk[..., 2] += rim * 255 * .7
        kk[..., :3] = np.minimum(kk[..., :3], kk[..., 3:4])
        ks2, _ = np_surf(kk.clip(0, 255).astype(np.uint8)); c.set_source_surface(ks2); c.paint()
    elif style == "clay":
        ks = surf(PW, PH); kc = cairo.Context(ks); draw_knight(kc, q, style, rng)
        k = to_np(ks).astype(np.float32); tex = CLAY_TEX[:, 300:300 + PW]
        k[..., :3] *= tex[..., None]; k[..., :3] = np.minimum(k[..., :3], k[..., 3:4])
        ks2, _ = np_surf(k.clip(0, 255).astype(np.uint8)); c.set_source_surface(ks2); c.paint()
    else:
        draw_knight(c, q, style, rng)
    # foreground particles
    if style == "anime":
        for i in range(40):
            r2 = np.random.default_rng(i)
            x = (r2.uniform(0, PW) - q * 30) % PW; y = PH - ((r2.uniform(0, PH) + q * r2.uniform(60, 160)) % PH)
            c.set_source_rgba(1, r2.uniform(.5, .9), .2, .9); c.arc(x, y, r2.uniform(1.5, 3.5), 0, 7); c.fill()
        if tl < 0.6 or (tl % 1.5) < 0.25:
            c.set_source_rgba(1, 1, 1, .35); c.set_line_width(2)
            for i in range(14):
                r2 = np.random.default_rng(int(q * 15) * 31 + i)
                y = r2.uniform(120, 760); x = r2.uniform(0, PW); L = r2.uniform(60, 180)
                c.move_to(x, y); c.line_to(x + L, y); c.stroke()
    if style == "pixel":
        c.set_source_rgb(.95, 1, 1)
        for i in range(70):
            r2 = np.random.default_rng(i)
            x = (r2.uniform(0, PW) - q * r2.uniform(200, 340)) % PW; y = (r2.uniform(0, PH) + q * r2.uniform(120, 220)) % PH
            c.rectangle(x, y, LR * (1 if i % 3 else 2), LR); c.fill()
    s.flush()
    out = base[..., :3].copy()
    if low:
        out = (np.round(out.astype(np.float32) / 34) * 34).clip(0, 255).astype(np.uint8)
        out = cv2.resize(out, (PW, PH), interpolation=cv2.INTER_NEAREST)
    if style in ("story", "story2"):
        out = (out.astype(np.float32) * PAPER[..., None] * np.array([0.97, 0.99, 1.0])).clip(0, 255).astype(np.uint8)
    if style == "clay":
        out = cv2.convertScaleAbs(out, alpha=1 + rng.uniform(-.02, .02))
    return out


# =============================== page layer ==================================
def stars_bg():
    s = surf(W, H); c = cairo.Context(s); c.set_source_rgb(0, 0, 0); c.paint()
    rng = np.random.default_rng(1)
    for i in range(420):
        x, y = rng.uniform(0, W), rng.uniform(0, H); r = rng.uniform(.4, 1.6)
        c.set_source_rgba(1, 1, 1, rng.uniform(.15, .8)); c.arc(x, y, r, 0, 7); c.fill()
    g = cairo.RadialGradient(W * .3, H * .5, 50, W * .3, H * .5, 700); g.add_color_stop_rgba(0, .12, .12, .16, .5); g.add_color_stop_rgba(1, 0, 0, 0, 0)
    c.set_source(g); c.paint()
    return to_np(s)[..., :3]


GOLDT = (0.95, 0.76, 0.32)


def heading(c, alpha):
    c.save()
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70)
    a = c.text_extents("One ")[4]
    c.select_font_face("Lora", 1, 1); c.set_font_size(78); b = c.text_extents("knight")[4]
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70); d = c.text_extents(",")[4]
    x = W / 2 - (a + b + d) / 2; y = 225
    c.set_source_rgba(1, 1, 1, alpha); c.move_to(x, y); c.show_text("One ")
    c.select_font_face("Lora", 1, 1); c.set_font_size(78); c.set_source_rgba(*GOLDT, alpha); c.move_to(x + a, y); c.show_text("knight")
    c.select_font_face("Poppins", 0, 1); c.set_font_size(70); c.set_source_rgba(1, 1, 1, alpha); c.move_to(x + a + b, y); c.show_text(",")
    c.select_font_face("Poppins", 1, 1); c.set_font_size(70); t = "5 AI animation styles"; e = c.text_extents(t)[4]
    c.move_to(W / 2 - e / 2, 310); c.show_text(t)
    c.select_font_face("Poppins", 0, 0); c.set_font_size(30); t = "(same knight, new world)"; e = c.text_extents(t)[4]
    c.set_source_rgba(.75, .75, .78, alpha); c.move_to(W / 2 - e / 2, 362); c.show_text(t)
    c.restore()


def list_draw(c, active, alpha):
    c.save()
    for i, (_, _, _, label) in enumerate(SEGS):
        y = 760 + i * 92
        on = i == active; seen = i <= active
        c.select_font_face("Poppins", 0, 1); c.set_font_size(34)
        c.set_source_rgba(*(GOLDT if on else (.62, .62, .66)), alpha); c.move_to(70, y); c.show_text(f"{i + 1})")
        if seen:
            c.select_font_face("Poppins", 0, 1 if on else 0); c.set_font_size(36 if on else 31)
            c.set_source_rgba(*((1, 1, 1) if on else (.78, .78, .82)), alpha); c.move_to(124, y); c.show_text(label)
        if on:
            c.new_sub_path(); c.set_source_rgba(*GOLDT, alpha); c.arc(54, y - 12, 6, 0, 7); c.fill()
    c.restore()


def cta(c, sc, alpha):
    c.save(); c.translate(W / 2, 925); c.scale(sc, sc)
    c.select_font_face("Poppins", 0, 1); c.set_font_size(62)
    t = "Find the prompt"; e = c.text_extents(t)[4]
    c.set_source_rgba(1, 1, 1, alpha); c.move_to(-e / 2, -8); c.show_text(t)
    parts = [("in the ", "p"), ("comments", "g"), (" or ", "p"), ("bio", "g")]
    def font(k):
        if k == "g": c.select_font_face("Lora", 1, 1); c.set_font_size(66)
        else: c.select_font_face("Poppins", 0, 1); c.set_font_size(62)
    tw = 0
    for p, k in parts: font(k); tw += c.text_extents(p)[4]
    x = -tw / 2
    for p, k in parts:
        font(k); c.set_source_rgba(*(GOLDT if k == "g" else (1, 1, 1)), alpha); c.move_to(x, 70); c.show_text(p); x += c.text_extents(p)[4]
    c.restore()


def rounded_mask(w, h, r):
    s = surf(w, h); c = cairo.Context(s); rrect(c, 0, 0, w, h, r); c.set_source_rgb(1, 1, 1); c.fill()
    return to_np(s)[..., 3].astype(np.float32)[..., None] / 255


def ease(u):
    u = min(max(u, 0), 1); return u * u * (3 - 2 * u)


TILE_W, TILE_H = 250, 444
TILES = [("clay", 135, 250), ("anime", 415, 250), ("pixel", 695, 250), ("3d", 135, 1075), ("story", 415, 1075), ("story2", 695, 1075)]
SEG_START = {s: a for a, b, s, _ in SEGS}; SEG_START["story2"] = 12.0


def main(tests=None):
    BGS["clay"] = bg_clay(); BGS["anime"] = bg_anime(); BGS["pixel"] = bg_pixel()
    BGS["3d"] = bg_3d(); BGS["story"] = bg_story(1); BGS["story2"] = bg_story(2)
    STARS = stars_bg()
    PM = rounded_mask(PW, PH, 28); TM = rounded_mask(TILE_W, TILE_H, 18)

    def place(fr, img, x, y, m):
        h, w = img.shape[:2]
        x0, y0 = int(round(x)), int(round(y))
        reg = fr[y0:y0 + h, x0:x0 + w].astype(np.float32)
        fr[y0:y0 + h, x0:x0 + w] = (reg * (1 - m) + img.astype(np.float32) * m).astype(np.uint8)

    def frame(i):
        t = i / FPS
        fr = STARS.copy()
        s = surf(W, H); c = cairo.Context(s)
        if t < 15.5:
            k = [j for j, (a, b, _, _) in enumerate(SEGS) if a <= t < b][0]
            a, b, style, _ = SEGS[k]
            img = panel(style, t)  # one continuous walk across cuts (match cut)
            dt = t - a
            if k > 0 and dt < 2 / FPS: img = cv2.convertScaleAbs(img, alpha=1.0, beta=70)
            sc = 1 + 0.035 * max(0, 1 - dt / 0.18) if k > 0 else 1
            if sc != 1:
                img = cv2.resize(img, None, fx=sc, fy=sc); oy, ox = (img.shape[0] - PH) // 2, (img.shape[1] - PW) // 2
                img = img[oy:oy + PH, ox:ox + PW]
            # soft glow behind the panel
            place(fr, img, PX, PY, PM)
            hl = 1.0; heading(c, hl); list_draw(c, k, 1.0)
        else:
            u = (t - 15.5)
            fade = max(0, 1 - u / 0.3)
            if fade > 0:
                heading(c, fade); list_draw(c, 4, fade)
            # main panel flies into its tile
            m = ease(u / 0.5)
            tx, ty = TILES[4][1], TILES[4][2]
            w = int(PW + (TILE_W - PW) * m); h = int(PH + (TILE_H - PH) * m)
            x = PX + (tx - PX) * m; y = PY + (ty - PY) * m
            for j, (st, x2, y2) in enumerate(TILES):
                if j == 4: continue
                d = ease((u - 0.15 - j * 0.07) / 0.35)
                if d <= 0: continue
                img = cv2.resize(panel(st, t - SEG_START[st] + 3.0, seed=j), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
                sc = 0.85 + 0.15 * d
                tw, th = int(TILE_W * sc), int(TILE_H * sc)
                imgs = cv2.resize(img, (tw, th)); ms = cv2.resize(TM, (tw, th))[..., None]
                place(fr, imgs, x2 + (TILE_W - tw) / 2, y2 + (TILE_H - th) / 2, ms * d)
            img = cv2.resize(panel("story", t - 12.0), (w, h), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(PM if m < .5 else TM, (w, h))[..., None]
            place(fr, img, x, y, mm)
            if u > 0.45:
                steps = [0.6, 1.08, 0.97, 1.0]; kk = min(3, int((u - 0.45) * 12))
                cta(c, steps[kk], min(1, (u - 0.45) / 0.15))
        s.flush()
        ov = to_np(s).astype(np.float32); a = ov[..., 3:4] / 255
        fr = (ov[..., :3] + fr.astype(np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)
        return fr

    if tests:
        for tt in tests:
            cv2.imwrite(os.path.join(HERE, f"test_{tt:.2f}.jpg"), frame(int(round(tt * FPS))), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    tmp = os.path.join(HERE, "video_tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for i in range(NF):
        p.stdin.write(np.ascontiguousarray(frame(i)).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, os.path.join(HERE, "video.mp4"))


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or None)
