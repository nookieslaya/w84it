# Code-effect shorts toolkit

Turns a screen recording of a CSS/JS effect into a 1080×1920 short in the house style of @w84itclips. Everything is set in `config.json`; the code does not change between episodes.

## Render
```
pip install numpy opencv-python cairocffi   # + ffmpeg, font Poppins
python3 effect_short.py config.json 1.5 4.0   # test frames (test_*.jpg)
python3 effect_short.py config.json           # full short -> "output"
```
The script cuts and speeds the recording itself (`segments`, `speed`), then composes the frames. Output has a silent audio track (no music: the owner adds a sound in the app).

## House style (keep it identical in every episode)
- Near-black graphite background with a faint 60 px grid and soft glows in the **accent colour** (default `#5CFFB0`; change only if the effect's own colour clashes).
- Top label at y≈245: bold title (e.g. "Hover effect") + outlined pill with the tech (e.g. "CSS + Canvas").
- Recording in a macOS-style window: 1000 px wide at x=40, y=330, 58 px dark title bar with red/yellow/green dots and a generic file name (e.g. `hover-effect.html`). **Never show the owner's library name.**
- Captions under the window: Poppins Bold 76 px, words pop in one by one, 1 key word in the accent colour, an arrow "→" drawn as a vector; grey Poppins 34 px tech sub-line from the owner's own description of how the effect works.
- First caption is the hook (≤ 5 words) with a small accent lightning icon.
- Punch-in (+3.5 %) on each key moment (`punch_times`), one slow zoom on the detail worth seeing (`zoom`).
- End card ~1.9 s: last frame blurred and dimmed, centred "Like & comment" (comment in accent) with heart, speech bubble and bolt icons. Nothing else on screen.
- Length 10–15 s, speed ×1.25, idle stretches cut, 30 fps. English only. Bottom ~22 % and the right edge stay free for the app UI.

## Post caption pattern
Hook line + one sentence on what happens + one line with the tech + "🔓 500 likes and I'll share the full code publicly." + a question + 5 hashtags (#webdev #frontend #css #javascript #uidesign).

## Episodes
1. Shattered 3×3 image tiles with Canvas lightning (hover snaps them together) — `config.json` in this folder.
