"""Builds the static prompt site into ./site from content/prompts.json.

Run:  python3 build.py
Netlify serves ./site as-is (no build step needed there).
"""
import html, json, os, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(ROOT, "content", "prompts.json"), encoding="utf-8"))
SITE = os.path.join(ROOT, "site")
E = html.escape

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">')

BASE_CSS = """
:root{color-scheme:dark;--bg:#0d1430;--panel:#16204a;--line:#2a3670;--ink:#f4f1ea;--mute:#b9bdd6;--gold:#f2c14e;--ember:#ff7a1a}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
a{color:var(--gold)}
.band{padding-block:clamp(24px,4vw,48px);padding-inline:max(5vw,16px)}
.wrap{max-width:1180px;margin:0 auto}
h1{font:700 clamp(32px,5vw,48px)/1.05 Fraunces,Georgia,serif;letter-spacing:-.02em;margin:0 0 10px;text-wrap:balance}
.mute{color:var(--mute)}
button{font:600 15px Inter,sans-serif;min-height:44px;padding:10px 16px;border-radius:10px;cursor:pointer}
button:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
.gold{background:var(--gold);color:#1a1405;border:1px solid var(--gold)}
.ghost{background:transparent;color:var(--gold);border:1px solid var(--gold)}
.toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%) translateY(20px);background:var(--ink);color:#0d1430;padding:12px 18px;border-radius:12px;font-weight:600;opacity:0;transition:.25s;pointer-events:none}
.toast.show{opacity:1;transform:translateX(-50%)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""

COPY_JS = """
const toast=document.getElementById('toast');let tt;
const say=m=>{toast.textContent=m;toast.classList.add('show');clearTimeout(tt);tt=setTimeout(()=>toast.classList.remove('show'),1800)};
const copyText=async(t,ok)=>{try{await navigator.clipboard.writeText(t);say(ok)}catch(e){
 const ta=document.createElement('textarea');ta.value=t;ta.style.position='fixed';ta.style.opacity='0';document.body.appendChild(ta);ta.select();
 let d=false;try{d=document.execCommand('copy')}catch(_){}ta.remove();say(d?ok:'Select the text and copy it manually')}};
"""


def head(title, desc, robots="noindex, nofollow", rel="../../"):
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{E(title)}</title><meta name="description" content="{E(desc)}"><meta name="robots" content="{robots}">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎁</text></svg>">
{FONTS}<style>{BASE_CSS}</style>"""


# ------------------------------------------------------------- prompt page
def prompt_page(p):
    v = p["versions"]
    return head(f'{p["title"]} · AI video prompt', p["desc"]) + """
<style>
main .wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:clamp(20px,3vw,40px);align-items:start}
.shot{border-radius:18px;overflow:hidden;border:1px solid var(--line);aspect-ratio:16/10;background:#0a0f26}
.shot img{width:100%;height:100%;object-fit:cover;display:block}
.steps{list-style:none;margin:18px 0 0;padding:0;display:grid;gap:10px}
.steps li{display:grid;grid-template-columns:30px minmax(0,1fr);gap:10px}
.steps b{display:grid;place-items:center;width:30px;height:30px;border-radius:50%;background:var(--gold);color:#1a1405;font-weight:600}
.tabs{display:flex;gap:6px;flex-wrap:wrap;background:#0f1738;padding:4px;border-radius:12px;width:fit-content;max-width:100%;margin-bottom:12px}
.tab{color:var(--mute);background:transparent;border:0;border-radius:9px;font-weight:500}
.tab.on{background:var(--ink);color:#0d1430}
pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.6 Inter,sans-serif;color:#e7e6f3;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}
.actions{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:12px}
.count{color:var(--mute);font-size:13px;margin-left:auto;white-space:nowrap}
.copy.done{background:#7fd6a0;border-color:#7fd6a0}
@media(max-width:820px){main .wrap{grid-template-columns:minmax(0,1fr)}}
</style></head><body>
<main class="band"><div class="intro" style="max-width:1180px;margin:0 auto 22px">
  <h1>""" + E(p["title"]) + """</h1>
  <p class="mute" style="margin:0;max-width:62ch">""" + E(p["desc"]) + """</p>
</div><div class="wrap">
 <section>
  <div class="shot"><img src="../../""" + E(p["img"]) + f"""" alt="Still from the {E(p["title"])} video"></div>
  <ol class="steps">
   <li><b>1</b><span>Pick the version for your tool.</span></li>
   <li><b>2</b><span>Copy the prompt and paste it into Claude or your video generator.</span></li>
   <li><b>3</b><span>Attach a clear photo of your product, ideally on a plain background.</span></li>
  </ol>
 </section>
 <section>
  <div class="tabs" role="tablist">
   <button class="tab on" data-v="claude" role="tab" aria-selected="true">For Claude</button>
   <button class="tab" data-v="ai" role="tab" aria-selected="false">For Kling, Seedance, Veo</button>
  </div>
  <pre data-v="claude">{E(v["claude"])}</pre>
  <pre data-v="ai" hidden>{E(v["ai"])}</pre>
  <div class="actions"><button class="gold copy" id="copy">Copy prompt</button><span class="count" id="count"></span></div>
  <p class="mute" style="margin-top:22px">More prompts with every reel: <a href="{E(DATA["instagram"])}">@4itclips</a></p>
 </section>
</div></main>
<div class="toast" id="toast" role="status" aria-live="polite"></div>
<script>{{
{COPY_JS}
const tabs=document.querySelectorAll('.tab'),pres=document.querySelectorAll('pre'),count=document.getElementById('count'),cb=document.getElementById('copy');
const cur=()=>document.querySelector('pre:not([hidden])');const upd=()=>count.textContent=cur().textContent.length+' characters';
tabs.forEach(b=>b.addEventListener('click',()=>{{tabs.forEach(x=>{{x.classList.toggle('on',x===b);x.setAttribute('aria-selected',x===b)}});pres.forEach(p=>p.hidden=p.dataset.v!==b.dataset.v);upd()}}));
cb.addEventListener('click',()=>{{copyText(cur().textContent,'Prompt copied');cb.classList.add('done');cb.textContent='Copied';setTimeout(()=>{{cb.classList.remove('done');cb.textContent='Copy prompt'}},1600)}});
upd();
}}</script></body></html>
"""


# ------------------------------------------------------------- owner studio
def studio_page(prompts):
    items = [dict(title=p["title"], desc=p["desc"], date=p["date"], tags=p.get("tags", []),
                  url="/p/" + p["slug"] + "/", img="/" + p["img"], claude=p["versions"]["claude"], ai=p["versions"]["ai"])
             for p in sorted(prompts, key=lambda p: p["date"], reverse=True)]
    js_data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return head("Prompt studio", "Private list of all prompts.", rel="../") + """
<style>
.top{display:flex;gap:16px;flex-wrap:wrap;align-items:end;justify-content:space-between}
.search{flex:1 1 320px;max-width:520px}
.search input{width:100%;font:16px Inter,sans-serif;padding:12px 14px;border-radius:12px;border:1px solid var(--line);background:var(--panel);color:var(--ink);min-height:48px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.chip{background:transparent;border:1px solid var(--line);color:var(--mute);border-radius:999px;min-height:38px;padding:6px 14px;font-weight:500}
.chip.on{background:var(--ink);color:#0d1430;border-color:var(--ink)}
.list{display:grid;gap:14px;margin-top:22px}
.row{display:grid;grid-template-columns:160px minmax(0,1fr) auto;gap:16px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:12px}
.row img{width:160px;aspect-ratio:16/10;object-fit:cover;border-radius:10px;display:block}
.row h2{font:700 22px/1.15 Fraunces,Georgia,serif;margin:0 0 4px}
.row p{margin:0;color:var(--mute);font-size:15px}
.meta{font-size:13px;color:var(--mute);margin-top:6px}
.url{font-size:13px;color:var(--gold);overflow-wrap:anywhere}
.btns{display:flex;gap:8px;flex-wrap:wrap;justify-content:end}
.empty{color:var(--mute);padding:30px 0}
mark{background:var(--gold);color:#1a1405;border-radius:3px}
@media(max-width:760px){.row{grid-template-columns:96px minmax(0,1fr)}.row img{width:96px}.btns{grid-column:1/-1;justify-content:start}}
</style></head><body>
<main class="band"><div class="wrap">
 <div class="top">
  <div><h1>Prompt studio</h1><p class="mute" style="margin:0">Only you have this link. Each client gets the link to one prompt.</p></div>
  <label class="search"><span class="mute" style="font-size:13px">Search titles, tags and prompt text (press /)</span>
   <input id="q" type="search" placeholder="e.g. santa, reindeer, lights" autocomplete="off"></label>
 </div>
 <div class="chips" id="chips"></div>
 <div class="list" id="list"></div>
</div></main>
<div class="toast" id="toast" role="status" aria-live="polite"></div>
<script>{
""" + COPY_JS + "const DATA=" + js_data + """;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const hl=(s,q)=>{const e=esc(s);if(!q)return e;const i=e.toLowerCase().indexOf(esc(q).toLowerCase());return i<0?e:e.slice(0,i)+'<mark>'+e.slice(i,i+esc(q).length)+'</mark>'+e.slice(i+esc(q).length)};
const tags=[...new Set(DATA.flatMap(d=>d.tags))].sort();let tag='';
const q=document.getElementById('q'),list=document.getElementById('list'),chips=document.getElementById('chips');
const drawChips=()=>{chips.innerHTML=['All',...tags].map(t=>`<button class="chip${(t==='All'?!tag:tag===t)?' on':''}" data-t="${esc(t)}">${esc(t)}</button>`).join('')};
const draw=()=>{const s=q.value.trim().toLowerCase();
 const rows=DATA.filter(d=>(!tag||d.tags.includes(tag))&&(!s||[d.title,d.desc,d.tags.join(' '),d.claude,d.ai].join(' ').toLowerCase().includes(s)));
 list.innerHTML=rows.length?rows.map((d,i)=>`<article class="row"><img src="${esc(d.img)}" alt="">
  <div><h2>${hl(d.title,s)}</h2><p>${hl(d.desc,s)}</p><div class="meta">${esc(d.date)} · ${d.tags.map(esc).join(', ')}</div>
  <div class="url">${esc(location.origin+d.url)}</div></div>
  <div class="btns"><button class="gold" data-a="link" data-i="${DATA.indexOf(d)}">Copy client link</button>
  <button class="ghost" data-a="claude" data-i="${DATA.indexOf(d)}">Copy prompt</button>
  <a class="ghost" style="display:inline-grid;place-items:center;min-height:44px;padding:0 16px;border-radius:10px;text-decoration:none;font-weight:600" href="${esc(d.url)}" target="_blank" rel="noopener">Open</a></div></article>`).join('')
  :'<p class="empty">No prompts match. Clear the search or pick another tag.</p>'};
chips.addEventListener('click',e=>{const b=e.target.closest('.chip');if(!b)return;tag=b.dataset.t==='All'?'':b.dataset.t;drawChips();draw()});
list.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;const d=DATA[+b.dataset.i];
 if(b.dataset.a==='link')copyText(location.origin+d.url,'Client link copied');else copyText(d.claude,'Prompt copied')});
q.addEventListener('input',draw);
document.addEventListener('keydown',e=>{if(e.key==='/'&&document.activeElement!==q){e.preventDefault();q.focus()}});
drawChips();draw();
}</script></body></html>
"""


def landing_page():
    return head("4itclips · AI video prompts", "AI video prompts from 4itclips reels.", rel="") + f"""
<style>main{{min-height:100svh;display:grid;place-items:center;text-align:center}}main p{{max-width:46ch;margin:0 auto 18px}}</style></head><body>
<main class="band"><div>
 <h1>Looking for a prompt?</h1>
 <p class="mute">Every reel has its own prompt link. Find it in the pinned comment or in the bio of the reel you watched.</p>
 <a class="gold" style="display:inline-grid;place-items:center;min-height:48px;padding:0 20px;border-radius:12px;text-decoration:none;font-weight:600" href="{E(DATA["instagram"])}">Open @4itclips on Instagram</a>
</div></main></body></html>
"""


def main():
    # clean generated folders, keep images
    for d in os.listdir(SITE):
        full = os.path.join(SITE, d)
        if d in ("img",): continue
        shutil.rmtree(full) if os.path.isdir(full) else os.remove(full)
    w = lambda rel, s: (os.makedirs(os.path.dirname(os.path.join(SITE, rel)), exist_ok=True),
                        open(os.path.join(SITE, rel), "w", encoding="utf-8").write(s))
    w("index.html", landing_page())
    for p in DATA["prompts"]:
        w(f'p/{p["slug"]}/index.html', prompt_page(p))
    w(f'{DATA["studio_path"]}/index.html', studio_page(DATA["prompts"]))
    w("robots.txt", "User-agent: *\nDisallow: /\n")
    w("_headers", "/*\n  X-Robots-Tag: noindex, nofollow\n")
    w("404.html", landing_page())
    print("built", len(DATA["prompts"]), "prompts")


if __name__ == "__main__":
    main()
