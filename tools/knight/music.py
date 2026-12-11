import numpy as np, wave
SR = 44100; DUR = 18.0; N = int(SR * DUR); B = 0.5
L = np.zeros(N); R = np.zeros(N); rng = np.random.default_rng(3)
f = lambda m: 440 * 2 ** ((m - 69) / 12)
def add(x, t, pan=0.0, g=1.0):
    i = int(t * SR); x = x[:max(0, N - i)] * g
    L[i:i + len(x)] += x * (1 - pan); R[i:i + len(x)] += x * (1 + pan)
def env(n, a, d): t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-t * d)
def kick():
    n = int(.4 * SR); t = np.arange(n) / SR; fr = 50 + 110 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 7) * .9
def snare():
    n = int(.25 * SR); t = np.arange(n) / SR
    return (rng.normal(size=n) * .5 * np.exp(-t * 18) + np.sin(2 * np.pi * 190 * t) * .4 * np.exp(-t * 25)) * .55
def hat():
    n = int(.06 * SR); x = np.diff(rng.normal(size=n + 1)); return x * np.exp(-np.arange(n) / SR * 60) * .12
def saw(m, dur, amp, cut=8):
    n = int(dur * SR); t = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * f(m) * k * t) / k for k in range(1, cut))
    return s * env(n, .01, 1.2) * amp
def pad(ms, dur, amp=.05):
    n = int(dur * SR); t = np.arange(n) / SR; e = np.minimum(1, t / .3) * np.clip((dur - t) / .3, 0, 1)
    s = 0
    for m in ms:
        for d in (-.006, 0, .006):
            s = s + sum(np.sin(2 * np.pi * f(m) * (1 + d) * k * t) / k for k in range(1, 5))
    return s * e * amp / 3
def brass(m, dur, amp=.09):
    n = int(dur * SR); t = np.arange(n) / SR; vib = 1 + .004 * np.sin(2 * np.pi * 5.5 * t)
    ph = 2 * np.pi * f(m) * np.cumsum(vib) / SR
    s = sum(np.sin(k * ph) / k ** 1.1 for k in range(1, 9))
    return s * np.minimum(1, t / .04) * np.clip((dur - t) / .08, 0, 1) * amp
def boom():
    n = int(1.2 * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (40 + 30 * np.exp(-t * 6)) * t) * np.exp(-t * 3) + rng.normal(size=n) * .3 * np.exp(-t * 10)) * .6
def whoosh(dur=.45):
    n = int(dur * SR); x = rng.normal(size=n); y = np.zeros(n); a = 0; fc = np.linspace(300, 6000, n)
    for i in range(n):
        k = 2 * np.pi * fc[i] / SR; a += min(1, k) * (x[i] - a); y[i] = a
    return y * np.sin(np.pi * np.arange(n) / n) ** 2 * .35
def pluck(m, amp=.12, dec=4):
    n = int(1.2 * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * f(m) * t) + .3 * np.sin(4 * np.pi * f(m) * t)) * np.exp(-t * dec) * amp
def square(m, dur, amp=.06):
    n = int(dur * SR); t = np.arange(n) / SR
    return np.sign(np.sin(2 * np.pi * f(m) * t)) * amp * np.exp(-t * 6)
# progression Dm Bb F C per bar (2 s)
prog = [(50, [62, 65, 69]), (46, [62, 65, 70]), (53, [60, 65, 69]), (48, [60, 64, 67])]
for bar in range(9):
    t0 = bar * 2.0; root, ch = prog[bar % 4]
    if t0 < 15.5:
        add(pad(ch, 2.05), t0)
        for e in range(8): add(saw(root - 12 if e % 2 == 0 else root, .24, .08, 6), t0 + e * .25)
    for b in range(4):
        tb = t0 + b * B
        if tb >= 15.5: continue
        if tb >= 0.5: add(kick(), tb)
        if b in (1, 3) and tb >= 1.0: add(snare(), tb)
        for h in range(2): add(hat(), tb + h * .25, pan=.3)
mel = [(0.5, 74, .5), (1.0, 77, .5), (1.5, 81, 1.0), (2.5, 79, .5), (3.0, 77, .5), (3.5, 74, 1.0), (4.5, 72, .5), (5.0, 74, .5),
       (5.5, 77, 1.0), (6.5, 81, .5), (7.0, 84, .5), (7.5, 81, 1.0), (8.5, 79, .5), (9.0, 77, .5), (9.5, 76, 1.0), (10.5, 77, .5),
       (11.0, 79, .5), (11.5, 81, 1.5), (13.0, 84, .5), (13.5, 86, .5), (14.0, 84, .5), (14.5, 81, 1.0)]
for t, m, d in mel: add(brass(m, d * .95), t, pan=-.1)
# cut sounds with a flavour per style
for t in (2.5, 5.5, 8.5, 12.0, 15.5): add(whoosh(), t - .42, pan=.2)
add(np.concatenate([pluck(62 + 12, .1, 3)]), 0.0)
add(np.sin(2 * np.pi * np.cumsum(np.linspace(300, 700, int(.25 * SR))) / SR) * np.exp(-np.arange(int(.25 * SR)) / SR * 10) * .12, 0.02)  # clay boing
n = int(.5 * SR); add(np.sin(2 * np.pi * 2400 * np.arange(n) / SR) * np.exp(-np.arange(n) / SR * 8) * .08 + rng.normal(size=n) * np.exp(-np.arange(n) / SR * 20) * .05, 2.5)  # anime shing
for i, m in enumerate([72, 76, 79, 84]): add(square(m, .1), 5.5 + i * .06)          # 8-bit blip
add(boom(), 8.5, g=.8)                                                              # 3D boom
for i, m in enumerate([62, 65, 69, 72, 74, 77, 81, 84]): add(pluck(m, .07, 3), 12.0 + i * .045, pan=-.3 + i * .08)  # harp
# finale
add(boom(), 15.5); add(pad([62, 65, 69, 74], 2.5, .07), 15.5)
for m in (50, 57, 62): add(brass(m, 2.3, .07), 15.5)
for i, m in enumerate([86, 93]): add(pluck(m, .09, 2.5), 15.95 + i * .08)
ir_n = int(1.2 * SR); it = np.arange(ir_n) / SR; ir = rng.normal(size=ir_n) * np.exp(-it * 5); ir[0] = 0; ir *= .045
def conv(x):
    nf = 1 << (len(x) + ir_n - 1).bit_length(); return np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:len(x)]
L = L + conv(L); R = R + conv(R)
fade = np.ones(N); fn = int(.6 * SR); fade[-fn:] = np.linspace(1, 0, fn) ** 2
st = np.stack([L, R], 1) * fade[:, None]; st = np.tanh(st / np.abs(st).max() * 1.4) * .75
with wave.open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'music.wav'), 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st * 32767).astype(np.int16).tobytes())
