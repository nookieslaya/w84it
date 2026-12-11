# w84it — AI video prompt pages

Static site for the prompts behind the w84itclips shorts (made with Claude, ChatGPT and other tools). Netlify serves the `site/` folder as is.

## Pages
- `/` — neutral landing page (no prompt list).
- `/p/<slug>/` — one page per prompt. Each client gets only this link. Slugs end with a random suffix so other prompts can't be guessed.
- `/<studio_path>/` — private studio list for the owner: search, tag filters, copy client link, copy prompt. The path is in `content/prompts.json`. It is unlisted, not password protected.
- Every page has `noindex`, and `robots.txt` blocks search engines.

## Adding a prompt
1. Add an entry to `content/prompts.json`: `id`, `slug` (with a random suffix), `date`, `title`, `desc`, `tags` and `versions` — a list of `{label, text}`, one per tool (e.g. "For Claude", "For ChatGPT", "For Kling, Seedance, Veo"). One version hides the tabs.
2. Run `python3 build.py`, commit and push. Netlify redeploys automatically.
