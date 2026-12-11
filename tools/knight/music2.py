"""Episode 2 soundtrack: 18 s epic hybrid-orchestral track, 120 BPM, E minor, cuts on the beat.
Each style has its own colour (paper pizzicato, comic brass hits, synth arps, cathedral organ + choir,
taiko + koto) and every on-screen interaction has a synced sound effect. Writes music2.wav.
"""
import os, wave
import numpy as np

SR = 44100; DUR = 18.0; N = int(SR * DUR); BEAT = 0.5
L = np.zeros(N); R = np.zeros(N); rng = np.random.default_rng(7)
CUTS = [2.5, 5.5, 8.5, 12.0, 15.5]


def f(m): return 440 * 2 ** ((m - 69) / 12)
def T(n): return np.arange(n) / SR


def add(x, t, pan=0.0, g=1.0):
    i = int(round(t * SR)); x = np.asarray(x)[:max(0, N - i)] * g
    L[i:i + len(x)] += x * (1 - pan) * .9; R[i:i + len(x)] += x * (1 + pan) * .9


def adsr(n, a=.01, rel=.08):
    t = T(n); dur = n / SR
    return np.minimum(1, t / a) * np.clip((dur - t) / rel, 0, 1)


def band(n, lo, hi, seed=0):
    x = np.random.default_rng(seed).normal(size=n); X = np.fft.rfft(x); fr = np.fft.rfftfreq(n, 1 / SR)
    X[(fr < lo) | (fr > hi)] = 0; y = np.fft.irfft(X, n); return y / (np.abs(y).max() + 1e-9)


def lowpass(x, fc):
    X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR); X *= 1 / (1 + (fr / fc) ** 4); return np.fft.irfft(X, len(x))


def sweep_noise(dur, f0, f1, seed=0):
    """noise whose band moves from f0 to f1 (built from crossfaded bands)"""
    n = int(dur * SR); t = np.linspace(0, 1, n); out = np.zeros(n)
    cs = np.geomspace(min(f0, f1), max(f0, f1), 9)
    pos = np.log(f0 + (f1 - f0) * t ** 2 if f1 > f0 else f0 + (f1 - f0) * t)
    for k, cf in enumerate(cs):
        g = np.exp(-((pos - np.log(cf)) / .35) ** 2)
        out += band(n, cf / 1.4, cf * 1.4, seed + k) * g
    return out / (np.abs(out).max() + 1e-9)


# ------------------------------ instruments ---------------------------------
def kick(g=.9):
    n = int(.45 * SR); t = T(n); fr = 48 + 120 * np.exp(-t * 32)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 6.5) * g


def taiko(g=1.0, pitch=62):
    n = int(.9 * SR); t = T(n); fr = pitch + 40 * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 4.5)
    skin = lowpass(np.random.default_rng(1).normal(size=n), 900) * np.exp(-t * 28) * .6
    return (body + skin) * g


def ka(g=.25):
    n = int(.08 * SR); return band(n, 1500, 6000, 3) * np.exp(-T(n) * 70) * g


def snare(g=.5):
    n = int(.3 * SR); t = T(n)
    return (band(n, 1200, 9000, 5) * .7 * np.exp(-t * 16) + np.sin(2 * np.pi * 185 * t) * .5 * np.exp(-t * 24)) * g


def hat(g=.08):
    n = int(.05 * SR); return band(n, 7000, 16000, 9) * np.exp(-T(n) * 80) * g


def string_note(m, dur, amp=.06, bright=7):
    n = int(dur * SR); t = T(n)
    s = sum(np.sin(2 * np.pi * f(m) * (1 + d) * k * t) / k for k in range(1, bright) for d in (-.004, .004))
    return s * adsr(n, .015, .05) * amp / 2


def pizz(m, amp=.11):
    n = int(.5 * SR); t = T(n)
    return sum(np.sin(2 * np.pi * f(m) * k * t) * np.exp(-t * (9 + 5 * k)) / k for k in range(1, 6)) * amp


def brass(m, dur, amp=.09):
    n = int(dur * SR); t = T(n); vib = 1 + .004 * np.sin(2 * np.pi * 5.3 * t) * np.minimum(1, t / .3)
    ph = 2 * np.pi * f(m) * np.cumsum(vib) / SR
    bright = np.minimum(1, t / .06)
    s = sum(np.sin(k * ph) / k ** (1.4 - .3 * bright) for k in range(1, 10))
    return s * np.minimum(1, t / .035) * np.clip((dur - t) / .09, 0, 1) * amp


def choir(ms, dur, amp=.05, vowel=(700, 1150)):
    n = int(dur * SR); t = T(n); out = np.zeros(n)
    e = np.minimum(1, t / .35) * np.clip((dur - t) / .4, 0, 1)
    for m in ms:
        for d, vr in ((-.005, 5.1), (0, 5.6), (.005, 4.8)):
            f0 = f(m) * (1 + d); ph = 2 * np.pi * f0 * np.cumsum(1 + .006 * np.sin(2 * np.pi * vr * t)) / SR
            for k in range(1, 24):
                fk = f0 * k
                if fk > 5000: break
                w = np.exp(-((fk - vowel[0]) / 260) ** 2) + .7 * np.exp(-((fk - vowel[1]) / 320) ** 2) + .15
                out += np.sin(k * ph) * w / k ** .5
    return out * e * amp / (3 * len(ms))


def organ(ms, dur, amp=.05):
    n = int(dur * SR); t = T(n); out = np.zeros(n)
    for m in ms:
        for ratio, w in ((.5, .6), (1, 1), (2, .7), (3, .35), (4, .3), (6, .12)):
            out += np.sin(2 * np.pi * f(m) * ratio * t * (1 + .0015 * np.sin(2 * np.pi * 6 * t))) * w
    return out * np.minimum(1, t / .12) * np.clip((dur - t) / .5, 0, 1) * amp / len(ms)


def koto(m, amp=.12):
    n = int(1.3 * SR); t = T(n); f0 = f(m) * (1 + .01 * np.exp(-t * 30))
    s = sum(np.sin(2 * np.pi * f0 * k * t) * np.exp(-t * (2.5 + 2.2 * k)) / k ** .8 for k in range(1, 9))
    return s * amp


def arp(m, amp=.05):
    n = int(.22 * SR); t = T(n)
    s = sum(np.sin(2 * np.pi * f(m) * k * t) / k for k in range(1, 12)); s = lowpass(s, 2500)
    return s * np.exp(-t * 14) * amp


def boom(g=.7):
    n = int(1.5 * SR); t = T(n)
    return (np.sin(2 * np.pi * np.cumsum(38 + 40 * np.exp(-t * 5)) / SR) * np.exp(-t * 2.6) + lowpass(rng.normal(size=n), 400) * .5 * np.exp(-t * 6)) * g


def riser(dur=.55, g=.22):
    n = int(dur * SR); e = np.linspace(0, 1, n) ** 2.2
    return sweep_noise(dur, 400, 9000, 11) * e * g


def impact(g=.5):
    n = int(.6 * SR); k = np.zeros(n); kk = kick(1.0); k[:len(kk)] = kk
    return (band(n, 200, 12000, 13) * np.exp(-T(n) * 12) * .6 + k) * g


# ------------------------------ sound effects -------------------------------
def rustle(dur=.35, g=.12):
    n = int(dur * SR); am = np.abs(lowpass(np.random.default_rng(21).normal(size=n), 40)); am /= am.max()
    return band(n, 2000, 7000, 22) * am * np.sin(np.pi * np.arange(n) / n) * g


def flutter(dur=.7, g=.16):
    n = int(dur * SR); t = T(n)
    am = (np.sin(2 * np.pi * 17 * t) > 0).astype(float) * np.exp(-t * 2.5)
    return lowpass(band(n, 600, 5000, 23) * am, 4000) * g


def yelp(g=.12):
    n = int(.28 * SR); t = T(n); fr = 1150 - 550 * t / t[-1]
    ph = 2 * np.pi * np.cumsum(fr) / SR
    return (np.sin(ph) + .4 * np.sin(2 * ph) + .2 * np.sin(3 * ph)) * np.sin(np.pi * t / t[-1]) * g


def whistle(f0, f1, dur, g=.07):
    n = int(dur * SR); t = T(n); ph = 2 * np.pi * np.cumsum(np.linspace(f0, f1, n)) / SR
    return (np.sin(ph) + .3 * band(n, f0 * .8, f0 * 1.3, 24)) * np.sin(np.pi * t / t[-1]) * g


def clang(g=.35):
    n = int(1.6 * SR); t = T(n); f0 = 430
    s = sum(np.sin(2 * np.pi * f0 * r * t) * np.exp(-t * d) * a for r, d, a in
            ((1, 2.2, 1), (2.76, 3.0, .8), (5.40, 4.2, .6), (8.93, 5.5, .4), (13.34, 7, .25)))
    return (s + band(n, 2000, 12000, 25) * np.exp(-t * 60) * 1.5) * g


def crumble(dur=.9, g=.25):
    n = int(dur * SR); x = np.zeros(n); r = np.random.default_rng(26)
    for i in r.integers(0, n - 2000, 60): x[i:i + 2000] += band(2000, 200, 3000, int(i)) * np.exp(-T(2000) * 60) * r.uniform(.2, 1)
    return x * np.exp(-T(n) * 3) * g


def laser_scan(g=.08):
    n = int(.65 * SR); t = T(n); fr = 1600 + 800 * np.sin(np.pi * t / t[-1] * 2)
    s = np.sign(np.sin(2 * np.pi * np.cumsum(fr) / SR)) * (.6 + .4 * np.sin(2 * np.pi * 28 * t))
    return lowpass(s, 5000) * np.sin(np.pi * t / t[-1]) * g


def swoosh(g=.25):
    n = int(.28 * SR); return sweep_noise(.28, 600, 7000, 27) * np.sin(np.pi * np.arange(n) / n) ** 2 * g


def zap(g=.3):
    n = int(.35 * SR); t = T(n); fr = 200 + 2800 * np.exp(-t * 14)
    car = np.sin(2 * np.pi * np.cumsum(fr) / SR + 3 * np.sin(2 * np.pi * 90 * t))
    return (car * np.exp(-t * 9) + band(n, 1000, 12000, 28) * np.exp(-t * 20) * .8) * g


def sparks(dur=.8, g=.12):
    n = int(dur * SR); x = np.zeros(n); r = np.random.default_rng(29)
    for i in r.integers(0, n - 400, 140): x[i:i + 400] += band(400, 4000, 15000, int(i) % 50) * np.exp(-T(400) * 200) * r.uniform(.3, 1)
    return x * np.exp(-T(n) * 3.5) * g


def buzz(dur, g=.025):
    n = int(dur * SR); t = T(n); return lowpass(np.sign(np.sin(2 * np.pi * 120 * t)), 1800) * g


def grind(g=.18):
    n = int(.4 * SR); am = np.abs(lowpass(np.random.default_rng(30).normal(size=n), 60)); am /= am.max()
    return band(n, 80, 500, 31) * am * np.sin(np.pi * np.arange(n) / n) * g


def wail(g=.07):
    n = int(.75 * SR); t = T(n); fr = (760 - 260 * t / t[-1]) * (1 + .03 * np.sin(2 * np.pi * 6 * t))
    ph = 2 * np.pi * np.cumsum(fr) / SR
    return (np.sin(ph) + .25 * np.sin(2 * ph)) * np.sin(np.pi * t / t[-1]) * g


def shimmer(g=.06):
    n = int(1.2 * SR); t = T(n)
    return sum(np.sin(2 * np.pi * f(m) * t) for m in (88, 91, 95, 100)) * np.minimum(1, t / .05) * np.exp(-t * 2.5) * g


def glass_crack(g=.3):
    n = int(1.0 * SR); t = T(n); r = np.random.default_rng(32)
    s = sum(np.sin(2 * np.pi * r.uniform(2500, 9000) * t) * np.exp(-t * r.uniform(6, 14)) for _ in range(14)) / 6
    x = np.zeros(n)
    for i in r.integers(0, int(.25 * SR), 30): x[i:i + 300] += band(300, 3000, 15000, int(i) % 40) * np.exp(-T(300) * 150)
    return (s + x) * g


def surge(dur=.75, g=.3):
    n = int(dur * SR); return sweep_noise(dur, 150, 2500, 33) * np.linspace(0, 1, n) ** 1.6 * g


def crash(g=.5):
    n = int(1.6 * SR); t = T(n)
    return (band(n, 100, 9000, 34) * np.exp(-t * 2.8) * .9 + lowpass(np.random.default_rng(35).normal(size=n), 250) * np.exp(-t * 3) * .8) * g


def thunder(g=.5):
    n = int(2.2 * SR); t = T(n)
    crackle = band(n, 1500, 10000, 36) * np.exp(-t * 18)
    rumble = lowpass(np.random.default_rng(37).normal(size=n), 160) * (np.minimum(1, t / .08) * np.exp(-t * 1.6))
    return (crackle * .9 + rumble / (np.abs(rumble).max() + 1e-9) * 1.2) * g


def roar(g=.22):
    n = int(.9 * SR); t = T(n); fr = 78 - 18 * t / t[-1]
    s = sum(np.sin(2 * np.pi * np.cumsum(fr) / SR * k) / k for k in range(1, 14))
    am = .6 + .4 * np.abs(lowpass(np.random.default_rng(38).normal(size=n), 30)) * 4
    return lowpass(s * am, 1400) * np.sin(np.pi * t / t[-1]) ** .6 * g


# ------------------------------ arrangement ---------------------------------
PROG = [(40, [52, 55, 59]), (36, [48, 52, 55]), (43, [50, 55, 59]), (38, [50, 54, 57])]   # Em C G D, 2 s each
for bar in range(8):
    t0 = bar * 2.0; root, ch = PROG[bar % 4]
    if t0 >= 15.5: break
    # strings: low ostinato in 16ths (pizzicato in the paper section)
    for e in range(16):
        te = t0 + e * .125
        if te >= 15.5: break
        m = root + [0, 12, 7, 12][e % 4] + 12
        if te < 2.5: add(pizz(m, .14), te, -.2); add(pizz(m - 12, .08), te, .2) if e % 4 == 0 else None
        else: add(string_note(m, .12, .05), te, -.25)
    # sustained pad
    add(string_note(ch[0] + 12, min(2.0, 15.5 - t0), .025, 5) + string_note(ch[2] + 12, min(2.0, 15.5 - t0), .02, 5), t0, .2)
    # drums
    for b in range(4):
        tb = t0 + b * BEAT
        if tb >= 15.5: continue
        if tb < 2.5:
            add(taiko(.75 if b in (0, 2) else .45), tb)
            if b in (1, 3): add(ka(.15), tb, -.3)
        elif tb < 12.0:
            add(kick(.85), tb)
            if b in (1, 3): add(snare(.5), tb, .1)
            for h in range(2): add(hat(), tb + h * .25, .35)
        else:
            add(taiko(.9), tb); add(ka(.22), tb + .25, -.3)
            if b == 3: add(taiko(.5, 90), tb + .25, .3)
    if 5.5 <= t0 < 8.5 or 5.5 <= t0 + 1.9 < 8.5:   # synthwave arps
        for e in range(16):
            te = t0 + e * .125
            if 5.5 <= te < 8.5: add(arp([ch[0] + 24, ch[1] + 24, ch[2] + 24, ch[1] + 36][e % 4], .045), te, [.4, -.4][e % 2])
# melody (brass), heroic
MEL = [(0.5, 64, .5), (1.0, 67, .5), (1.5, 71, .9), (2.5, 76, 1.0), (3.5, 74, .5), (4.0, 72, .5), (4.5, 71, 1.0),
       (5.5, 74, .5), (6.0, 76, .5), (6.5, 79, 1.0), (7.5, 78, .5), (8.0, 74, .5), (8.5, 76, 1.4), (10.0, 79, .5),
       (10.5, 83, 1.0), (11.5, 81, .5), (12.0, 79, .5), (12.5, 76, .5), (13.0, 83, 1.0), (14.0, 81, .5), (14.5, 79, .5), (15.0, 78, .5)]
for t, m, d in MEL: add(brass(m, d * .95, .075), t, -.08); add(brass(m - 12, d * .95, .045), t, .08)
# opening hit (hook on frame 0)
add(impact(.6), 0.0); add(taiko(1.0), 0.0)
for m in (40, 52, 59, 64): add(brass(m, .45, .06), 0.0)
# cut transitions: riser into each cut + impact on the beat
for c in CUTS:
    add(riser(), c - .55, .15); add(impact(.45 if c < 15.5 else .7), c)
# --- style colours on each cut
add(rustle(.4, .14), 0.05, -.3)                                               # paper
for k, m in enumerate((79, 83, 86)): add(brass(m, .18, .05), 2.5 + k * .07)    # comic brass stab
for k, m in enumerate((64, 71, 76, 83)): add(arp(m, .07), 5.5 + k * .06, .2)   # synth
add(organ([40, 52, 55, 59, 64], 2.2, .09), 8.5)                               # cathedral organ
add(choir([64, 67, 71], 3.4, .05), 8.6)
add(taiko(1.1, 55), 12.0); add(koto(76, .13), 12.0, .3)                       # taiko + koto
for k, m in enumerate((76, 77, 81, 83, 84, 88)): add(koto(m, .07), 12.5 + k * .5, [.3, -.3][k % 2])
# --- interactions (sync with knight2.py)
add(rustle(.3, .18), .45, .4); add(flutter(.8, .2), .5, .5)                    # birds burst from the bush
add(rustle(.25, .12), 1.35, .5)                                               # wolf peeks
add(yelp(.13), 1.88, .5); add(rustle(.3, .1), 1.85, .6)                       # wolf flips and runs
add(whistle(2200, 1300, .22, .06), 3.28, .4); add(clang(.38), 3.5, .2)        # CLANG!
add(whistle(1400, 500, .38, .05), 4.12, -.4); add(boom(.75), 4.5, -.3); add(crumble(.9, .3), 4.52, -.3)   # boulder
add(buzz(1.55), 5.5, .3); add(buzz(1.05), 7.25, .3)                           # neon hum, cut out after the slash
add(laser_scan(.09), 5.95, .4)                                                # drones scan
add(swoosh(.3), 6.84, .2); add(zap(.32), 7.02, .35); add(sparks(.8, .16), 7.04, .4)   # slash, drone splits
add(grind(.2), 9.5, .3)                                                       # gargoyle turns its head
add(wail(.08), 10.6, .4)                                                      # ghost dives
add(shimmer(.08), 11.0, -.1); add(glass_crack(.32), 11.05, -.35)              # shield flare + glass cracks
add(surge(.72, .28), 12.3, .3); add(crash(.55), 13.0, .2)                     # the wave rises and breaks
add(thunder(.55), 14.0, .1)                                                   # lightning
add(roar(.24), 14.5, .4); add(crash(.2), 14.5, .4)                            # sea serpent rises
# finale
add(boom(.8), 15.5); add(choir([52, 59, 64, 67, 71], 2.5, .07), 15.5)
for m in (40, 52, 59, 64): add(brass(m, 2.3, .06), 15.5)
for k, m in enumerate((88, 95)): add(koto(m, .08), 15.95 + k * .1)
# master: short hall reverb, gentle glue, fade
ir_n = int(1.4 * SR); it = np.arange(ir_n) / SR; ir = np.random.default_rng(3).normal(size=ir_n) * np.exp(-it * 4.2); ir[:200] = 0; ir *= .04


def conv(x):
    nf = 1 << (len(x) + ir_n - 1).bit_length(); return np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:len(x)]


L2 = L + conv(L); R2 = R + conv(R)
fade = np.ones(N); fn = int(.7 * SR); fade[-fn:] = np.linspace(1, 0, fn) ** 2
st = np.stack([L2, R2], 1) * fade[:, None]
st = np.tanh(st / np.abs(st).max() * 1.6) / np.tanh(1.6) * .89
with wave.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "music2.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st * 32767).astype(np.int16).tobytes())
print("music2.wav written")
