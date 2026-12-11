"""Code-effect short (w84itclips): a screen recording of a CSS/JS effect in a macOS-style window,
with word-by-word captions, punch-ins, a zoom and a "Like & comment" end card. 1080x1920, no music.

Usage:  python3 effect_short.py config.json            -> full render
        python3 effect_short.py config.json 1.5 4.0    -> test frames
"""
import math, subprocess, os, sys
import numpy as np, cv2
import cairocffi as cairo
import json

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


HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else os.path.join(HERE, "config.json")))
W, H, FPS = 1080, 1920, 30
END_N = int(CFG.get("end_seconds", 1.9) * FPS)
GREEN = tuple(int(CFG.get("accent", "#5CFFB0")[i:i + 2], 16) / 255 for i in (1, 3, 5))
OUT_DIR = os.path.dirname(os.path.abspath(CFG.get("output", os.path.join(HERE, "short.mp4"))))
WIN_X, WIN_W = 40, 1000
BAR = 58
WIN_Y = 330


def build_edit():
    """cut + speed the recording into edit.mp4 (30 fps), return its frame size and count"""
    sp = CFG.get("speed", 1.25); segs = CFG["segments"]; cr = CFG.get("crop_px", 2)
    parts = "".join(f"[0:v]trim={a}:{b},setpts=(PTS-STARTPTS)/{sp}[s{i}];" for i, (a, b) in enumerate(segs))
    chain = "".join(f"[s{i}]" for i in range(len(segs)))
    out = os.path.join(OUT_DIR, "edit.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", CFG["recording"], "-filter_complex",
                    parts + chain + f"concat=n={len(segs)}:v=1:a=0,fps=30,crop=iw-{2 * cr}:ih-{2 * cr}:{cr}:{cr},scale=trunc(iw/2)*2:trunc(ih/2)*2[v]",
                    "-map", "[v]", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", out], check=True)
    pr = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", out],
                        capture_output=True, text=True, check=True).stdout.strip().split(",")
    return out, int(pr[0]), int(pr[1]), int(pr[2])


EDIT, SRC_W, SRC_H, FOOT_N = build_edit()
NF = FOOT_N + END_N
FOOT_H = int(round(WIN_W * SRC_H / SRC_W))
CAP_Y = WIN_Y + BAR + FOOT_H + 120                   # caption baseline area

CAPS = [(c["start"], c["end"], [(w, 1 if w in c.get("highlight", []) else 0) for w in c["text"].split()], c.get("sub", ""))
        for c in CFG["captions"]]


def ease(u):
    u = min(max(u, 0), 1); return u * u * (3 - 2 * u)


def back(u):
    u = min(max(u, 0), 1); c1 = 1.7; return 1 + (c1 + 1) * (u - 1) ** 3 + c1 * (u - 1) ** 2


def background():
    s = surf(W, H); c = cairo.Context(s)
    g = cairo.LinearGradient(0, 0, 0, H); g.add_color_stop_rgb(0, .045, .05, .055); g.add_color_stop_rgb(1, .02, .025, .03)
    c.set_source(g); c.paint()
    c.set_source_rgba(1, 1, 1, .035); c.set_line_width(1)
    for x in range(0, W, 60): c.move_to(x + .5, 0); c.line_to(x + .5, H); c.stroke()
    for y in range(0, H, 60): c.move_to(0, y + .5); c.line_to(W, y + .5); c.stroke()
    for cx, cy, r, a in ((540, 700, 620, .16), (200, 1500, 500, .06), (900, 250, 420, .07)):
        g = cairo.RadialGradient(cx, cy, 0, cx, cy, r); g.add_color_stop_rgba(0, *GREEN, a); g.add_color_stop_rgba(1, *GREEN, 0)
        c.set_source(g); c.paint()
    # top label
    c.select_font_face("Poppins", 0, 1); c.set_font_size(34)
    t = CFG.get("title", "Hover effect"); e = c.text_extents(t)
    pill = CFG.get("pill", "CSS + Canvas"); c.select_font_face("Poppins", 0, 0); c.set_font_size(26); pe = c.text_extents(pill)
    total = e[4] + 22 + pe[4] + 36
    x = W / 2 - total / 2; y = 245
    c.select_font_face("Poppins", 0, 1); c.set_font_size(34); c.set_source_rgb(.92, .95, .93); c.move_to(x, y); c.show_text(t)
    px = x + e[4] + 22
    rrect(c, px, y - 32, pe[4] + 36, 44, 22); c.set_source_rgba(*GREEN, .14); c.fill_preserve(); c.set_source_rgba(*GREEN, .6); c.set_line_width(1.5); c.stroke()
    c.select_font_face("Poppins", 0, 0); c.set_font_size(26); c.set_source_rgb(*GREEN); c.move_to(px + 18, y - 1); c.show_text(pill)
    return to_np(s)[..., :3]


def window_chrome():
    """window frame (shadow + bar) as BGRA premultiplied, full page size"""
    s = surf(W, H); c = cairo.Context(s)
    sh = surf(W, H); cs = cairo.Context(sh)
    rrect(cs, WIN_X, WIN_Y + 24, WIN_W, BAR + FOOT_H, 26); cs.set_source_rgba(0, 0, 0, .75); cs.fill()
    sa = cv2.GaussianBlur(to_np(sh), (0, 0), 28)
    ss, _ = np_surf(sa); c.set_source_surface(ss); c.paint()
    g = cairo.RadialGradient(W / 2, WIN_Y + 360, 100, W / 2, WIN_Y + 360, 640); g.add_color_stop_rgba(0, *GREEN, .10); g.add_color_stop_rgba(1, *GREEN, 0)
    c.set_source(g); c.paint()
    rrect(c, WIN_X, WIN_Y, WIN_W, BAR + FOOT_H, 26); c.set_source_rgb(.11, .115, .125); c.fill()
    rrect(c, WIN_X + .5, WIN_Y + .5, WIN_W - 1, BAR + FOOT_H - 1, 26); c.set_source_rgba(1, 1, 1, .12); c.set_line_width(1.5); c.stroke()
    for i, col in enumerate(((1, .37, .34), (1, .74, .18), (.16, .78, .25))):
        c.set_source_rgb(*col); c.arc(WIN_X + 34 + i * 30, WIN_Y + BAR / 2, 8, 0, 7); c.fill()
    c.select_font_face("Poppins", 0, 0); c.set_font_size(24); t = CFG.get("window_title", "effect.html"); e = c.text_extents(t)
    c.set_source_rgba(.85, .88, .9, .75); c.move_to(W / 2 - e[4] / 2, WIN_Y + BAR / 2 + 8); c.show_text(t)
    return to_np(s)


def foot_mask():
    s = surf(WIN_W, FOOT_H); c = cairo.Context(s)
    c.move_to(0, 0); c.line_to(WIN_W, 0); c.line_to(WIN_W, FOOT_H - 26); c.arc(WIN_W - 26, FOOT_H - 26, 26, 0, math.pi / 2)
    c.line_to(26, FOOT_H); c.arc(26, FOOT_H - 26, 26, math.pi / 2, math.pi); c.close_path()
    c.set_source_rgb(1, 1, 1); c.fill()
    return to_np(s)[..., 3].astype(np.float32)[..., None] / 255


def bolt(c, x, y, s, col, a=1):
    c.save(); c.translate(x, y); c.scale(s, s)
    c.move_to(4, -20); c.line_to(-10, 3); c.line_to(-1, 3); c.line_to(-5, 20); c.line_to(10, -4); c.line_to(1, -4); c.line_to(6, -20); c.close_path()
    c.set_source_rgba(*col, a); c.fill(); c.restore()


def caption(c, t):
    for t0, t1, words, sub in CAPS:
        if not (t0 <= t < t1): continue
        out = ease((t1 - t) / 0.12) if t1 - t < 0.12 else 1
        c.select_font_face("Poppins", 0, 1); c.set_font_size(76)
        sp = c.text_extents(" ")[4]
        ws = [62 if w == "\u2192" else c.text_extents(w)[4] for w, _ in words]
        icon = CFG.get("hook_bolt", True) and words[-1][1] and t0 < 0.2
        total = sum(ws) + sp * (len(ws) - 1) + (60 if icon else 0)
        x = W / 2 - total / 2; y = CAP_Y
        for i, ((w, hl), wd) in enumerate(zip(words, ws)):
            k = back((t - t0 - i * 0.07) / 0.22)
            if k > 0:
                c.save(); c.translate(x + wd / 2, y - 26); c.scale(.6 + .4 * k, .6 + .4 * k); c.translate(-(x + wd / 2), -(y - 26))
                a = min(1, k) * out
                if hl:
                    c.set_source_rgba(*GREEN, a * .25)
                    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                        c.move_to(x + dx, y + dy); c.show_text(w)
                if w == "\u2192":
                    c.set_source_rgba(*GREEN, a); c.set_line_width(7); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)
                    c.move_to(x + 4, y - 26); c.line_to(x + 56, y - 26); c.stroke()
                    c.move_to(x + 38, y - 44); c.line_to(x + 57, y - 26); c.line_to(x + 38, y - 8); c.stroke()
                else:
                    c.set_source_rgba(*(GREEN if hl else (.96, .97, .96)), a); c.move_to(x, y); c.show_text(w)
                c.restore()
            x += wd + sp
        if icon:
            k = back((t - t0 - len(words) * 0.07) / 0.25)
            if k > 0: bolt(c, x + 18, y - 28, 1.6 * k, GREEN, out)
        ka = ease((t - t0 - 0.25) / 0.25) * out
        if ka > 0:
            c.select_font_face("Poppins", 0, 0); c.set_font_size(34); e = c.text_extents(sub)
            c.set_source_rgba(.70, .74, .72, ka); c.move_to(W / 2 - e[4] / 2, y + 66); c.show_text(sub)


def heart(c, x, y, s, col):
    c.save(); c.translate(x, y); c.scale(s, s)
    c.move_to(0, 14); c.curve_to(-26, -4, -20, -26, 0, -12); c.curve_to(20, -26, 26, -4, 0, 14); c.close_path()
    c.set_source_rgb(*col); c.fill(); c.restore()


def bubble(c, x, y, s, col):
    c.save(); c.translate(x, y); c.scale(s, s)
    rrect(c, -22, -18, 44, 30, 10); c.move_to(-8, 11); c.line_to(-14, 22); c.line_to(2, 11); c.close_path()
    c.set_source_rgb(*col); c.fill(); c.restore()


def main(tests=None):
    BG = background(); CH = window_chrome(); FM = foot_mask()
    cha = CH[..., 3:4].astype(np.float32) / 255
    base = (CH[..., :3].astype(np.float32) + BG.astype(np.float32) * (1 - cha)).astype(np.uint8)
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", EDIT, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                           stdout=subprocess.PIPE)
    FR = []
    for i in range(FOOT_N):
        b = dec.stdout.read(SRC_W * SRC_H * 3)
        if len(b) < SRC_W * SRC_H * 3: break
        FR.append(np.frombuffer(b, np.uint8).reshape(SRC_H, SRC_W, 3))
    dec.wait()
    n_src = len(FR)
    Z = CFG.get("zoom", {})
    ZC = tuple(Z.get("center", (SRC_W / 2, SRC_H / 2)))

    def foot_view(img, t):
        z = 1.0
        if Z and Z["start"] <= t < Z["end"]:
            zz = Z.get("scale", 1.3) - 1
            z = 1 + zz * ease((t - Z["start"]) / .5) - zz * ease((t - Z["end"] + .55) / .45)
        pin = 1 + sum(.035 * max(0, 1 - abs(t - p) / .18) for p in CFG.get("punch_times", []))
        z *= pin
        zs = max(.01, Z.get('scale', 1.3) - 1) if Z else .3
        cx = SRC_W / 2 + (ZC[0] - SRC_W / 2) * min(1, (z - 1) / zs)
        cy = SRC_H / 2 + (ZC[1] - SRC_H / 2) * min(1, (z - 1) / zs)
        sc = WIN_W / SRC_W * z
        M = np.float32([[sc, 0, WIN_W / 2 - sc * cx], [0, sc, FOOT_H / 2 - sc * cy]])
        return cv2.warpAffine(img, M, (WIN_W, FOOT_H), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def frame(i):
        t = i / FPS
        fr = base.copy()
        if i < FOOT_N:
            img = foot_view(FR[min(i, n_src - 1)], t)
            y0 = WIN_Y + BAR
            reg = fr[y0:y0 + FOOT_H, WIN_X:WIN_X + WIN_W].astype(np.float32)
            fr[y0:y0 + FOOT_H, WIN_X:WIN_X + WIN_W] = (reg * (1 - FM) + img.astype(np.float32) * FM).astype(np.uint8)
            s = surf(W, H); c = cairo.Context(s); caption(c, t)
        else:
            img = foot_view(FR[n_src - 1], (FOOT_N - 1) / FPS)
            y0 = WIN_Y + BAR
            reg = fr[y0:y0 + FOOT_H, WIN_X:WIN_X + WIN_W].astype(np.float32)
            fr[y0:y0 + FOOT_H, WIN_X:WIN_X + WIN_W] = (reg * (1 - FM) + img.astype(np.float32) * FM).astype(np.uint8)
            u = (i - FOOT_N) / FPS
            k = ease(u / .35)
            if k > 0:
                bl = cv2.GaussianBlur(fr, (0, 0), 1 + 22 * k)
                fr = cv2.addWeighted(bl, 1 - .45 * k, np.zeros_like(bl), .45 * k, 0)
            s = surf(W, H); c = cairo.Context(s)
            p = back((u - .15) / .35)
            if p > 0:
                c.save(); c.translate(W / 2, 900); c.scale(.6 + .4 * p, .6 + .4 * p)
                c.select_font_face("Poppins", 0, 1); c.set_font_size(96)
                parts = [(p, GREEN if k else (.96, .97, .96)) for p, k in CFG.get("end_text", [["Like", 0], [" & ", 0], ["comment", 1]])]
                tw = sum(c.text_extents(x)[4] for x, _ in parts); x = -tw / 2
                for txt, col in parts:
                    c.set_source_rgba(*col, min(1, p)); c.move_to(x, 30); c.show_text(txt); x += c.text_extents(txt)[4]
                c.restore()
            for j, (fn, dx) in enumerate(((heart, -70), (bubble, 70))):
                q = back((u - .45 - j * .12) / .3)
                if q > 0: fn(c, W / 2 + dx, 1060, 2.2 * q, GREEN if j else (1, .36, .45))
            q = back((u - .7) / .3)
            if q > 0: bolt(c, W / 2, 760, 2.4 * q, GREEN)
        s.flush()
        ov = to_np(s).astype(np.float32); a = ov[..., 3:4] / 255
        return (ov[..., :3] + fr.astype(np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)

    if tests:
        for tt in tests:
            cv2.imwrite(os.path.join(OUT_DIR, f"test_{tt:.2f}.jpg"), frame(int(round(tt * FPS))), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    tmp = os.path.join(OUT_DIR, "short_tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                          "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    for i in range(NF):
        p.stdin.write(np.ascontiguousarray(frame(i)).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, CFG.get("output", os.path.join(HERE, "short.mp4")))


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:] if not x.endswith(".json")] or None)
