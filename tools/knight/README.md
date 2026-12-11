# Knight reel toolkit

Code for the reel "One knight, 5 AI animation styles" (@w84itclips). Everything is drawn with code (Python + cairo + OpenCV), rendered to a 1080×1920, 30 fps, 18 s MP4, with an original synthesized soundtrack.

## Files
- `knight.py` — the whole video: knight model, five style painters, scrolling backgrounds, page layout (heading, style list, panel), collage ending, CTA.
- `music.py` — 18 s epic track at 120 BPM (cuts on the beat), with a sound flavour per style cut. Writes `music.wav`.

## Render
```
pip install numpy opencv-python cairocffi   # + ffmpeg, fonts Poppins and Lora
python3 music.py && python3 knight.py
ffmpeg -i video.mp4 -i music.wav -map 0:v -map 1:a -c:v copy -c:a aac -shortest "One knight.mp4"
python3 knight.py 1.0 7.0 17.5   # test frames only (test_*.jpg)
```

## Design that must stay consistent
- **Knight** (`knight_parts`): original human knight in chunky fantasy-MMO plate armour: massive gold-rimmed pauldron with rivets and lames, barrel breastplate, navy tabard (chest panel + front/back flaps to the knee) with gold trim, plate tassets covering the hip–thigh joint, knee cops, sabatons, great helm with visor slit, gold ridge and a big blue plume, long navy cape with gold hem, heater shield (navy, gold rim, **silver sun** crest), broadsword with curved gold crossguard and blue grip. No WoW/Alliance lion or other brand emblems.
- **Walk**: profile, left → right, period 1.05 s, same position and size in every style (`HIPX, HIPY, KS`). The walk is continuous across cuts, so every cut is a match cut on the same step.
- **Layout**: black starry page; heading "One *knight*, 5 AI animation styles" (Poppins + Lora italic gold) and "(same knight, new world)"; numbered list on the left (active item gold with a dot, later items show only the number); style panel 540×960 at (420, 470) with rounded corners; ending = 6-tile collage (2 rows of 3) + CTA "Find the prompt in the *comments* or *bio*". Never use "Comment … for the prompt".
- **Timing**: styles at 0–2.5, 2.5–5.5, 5.5–8.5, 8.5–12, 12–15.5 s; collage 15.5–18 s. Cut = 2-frame flash + small scale punch.

## How a style is built
Each style is a key in `STEP` (pose rate: stop-motion styles step their poses), a branch in `paint_part` (how one knight part is filled: gradients, cel shadow + outline, watercolour wash + ink, low-res pixels…), a background builder `bg_<style>()` returning a sky plus parallax strips `(image, speed px/s)`, and optional per-frame extras in `panel()` (particles, eyes, mist, dragon, lightning). Register the style in `SEGS`, `BGS` (in `main`) and `TILES`.

Styles in v2: clay (haunted swamp), anime (volcanic wasteland), pixel (ice cave, drawn at 1/4 size then nearest-neighbour upscaled), 3d (cursed forest, gradients + rim light), story / story2 (watercolour mountain pass with dragon / stormy castle).

## Episode 2: "One knight, 5 NEW AI animation styles"
- `knight2.py`: imports the knight, walk, page helpers and CTA from `knight.py`; adds five new styles with a reactive world. `music2.py`: new 120 BPM E-minor track with synced sound effects. Writes `video2.mp4` / `music2.wav`.
```
python3 music2.py && python3 knight2.py
ffmpeg -i video2.mp4 -i music2.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest "One knight 5 NEW AI animation styles.mp4"
python3 knight2.py 0.7 3.55 7.1   # test frames only (test2_*.jpg)
```
- Styles (`SEGS` in knight2.py, same timing as ep. 1): `paper` (paper cut-out forest, 12 fps stop-motion, layer drop shadows + fibre, brass split pins on the knight) · `comic` (halftone castle siege, ink outlines, Ben-Day shading, comic frame) · `synth` (neon synthwave ruins, perspective grid, bloom, scanlines, chromatic aberration, grid reflection) · `glass` (stained-glass cathedral, Voronoi glass + lead lines, light shafts) · `ukiyo` (woodblock cliff, washi + wood grain) · bonus tile `ukiyo2` (snowy night, red moon).
- Knight reactions: `knight_parts` in knight.py accepts optional `P["shield"]` and `P["sword"]` arm poses (defaults = the original walk, so ep. 1 renders unchanged). Poses per style are keyframed in `POSE_KEYS`; the legs keep walking, so cuts stay match cuts.
- Interaction timeline (local seconds after each cut; music2.py uses the same global times): paper birds burst 0.5, wolf peeks 1.35 / flips 1.85 · comic arrow CLANG 1.0, boulder BOOM 2.0 · synth laser scan 0.45-1.1, slash hits the drone 1.52 · glass gargoyle turns 1.0, ghost hits the shield 2.5, glass cracks 2.55 · ukiyo wave breaks 1.0, lightning 2.0, sea serpent 2.5.
- Polish over ep. 1: panel colour glow on the page, thin panel border, 3-frame cut flash, list items slide in, per-style grading, vignette, film grain, camera shake on impacts. Collage tiles replay each style's key moment (`TILES` event times).
