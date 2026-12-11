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
