"""Crochet Yarn Helper: phone-friendly web app (Streamlit version, free hosting).

Files that must sit next to this one:
  yarn_model.keras, yarn_types.csv, patterns.csv
Optional: a folder called stitch_photos with chain.jpg, slip.jpg, sc.jpg, hdc.jpg,
  dc.jpg, magic.jpg, hook.jpg, darning.jpg, scissors.jpg, markers.jpg, counter.jpg
"""
import os
import io
import base64

import numpy as np
import pandas as pd
import tensorflow as tf
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

st.set_page_config(page_title="Crochet Yarn Helper", page_icon="🧶", layout="centered")
#the app logo
ICON_URL = "https://raw.githubusercontent.com/luminelenzo-cloud/crochet-yarn-helper/main/icon.png"

components.html(f"""
<script>
const d = window.parent.document;
d.querySelectorAll('link[rel*="icon"]').forEach(e => e.remove());
for (const rel of ['icon', 'apple-touch-icon']) {{
  const l = d.createElement('link');
  l.rel = rel;
  l.href = '{ICON_URL}';
  if (rel === 'apple-touch-icon') l.sizes = '180x180';
  d.head.appendChild(l);
}}
</script>
""", height=0)
HERE = os.path.dirname(os.path.abspath(__file__))
names = ['fine', 'fluffy', 'lace', 'worsted']   # same order as training
CONFIDENCE_MIN = 0.60


# ---------------------------------------------------------------- data + model

def clean_columns(df):
    """Fix header typos and spacing so the code always finds the right columns."""
    cols = []
    for c in df.columns:
        c = str(c).strip().lower().replace(' ', '_')
        if c in ('class_nam', 'group'):
            c = 'class_name'
        if c.startswith('best_uses'):
            c = 'best_uses'
        cols.append(c)
    df.columns = cols
    return df


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(os.path.join(HERE, 'yarn_model.keras'))


@st.cache_data
def load_tables():
    yarn = clean_columns(pd.read_csv(os.path.join(HERE, 'yarn_types.csv')).fillna(''))
    patterns = clean_columns(pd.read_csv(os.path.join(HERE, 'patterns.csv')).fillna(''))
    return yarn, patterns


def g(row, col):
    """Safe getter: returns '' if the column does not exist."""
    return row[col] if col in row.index else ''


def get_patterns(ids_text, patterns):
    """Turn 'WO01, WO02' into a list of markdown links found in the Patterns sheet."""
    ids = [i.strip() for i in str(ids_text).split(',') if i.strip()]
    lines = []
    for pid in ids:
        match = patterns[patterns['pattern_id'] == pid]
        if match.empty:
            continue
        p = match.iloc[0]
        lines.append(f"- [{p['title']}]({p['url']}) ({p['source']}, {p['difficulty']})")
    return lines


def predict(pil_img):
    """Returns (message, data). data is None when there is nothing to show."""
    model = load_model()
    yarn, patterns = load_tables()

    arr = np.array(pil_img.convert('RGB'))
    arr = tf.image.resize(arr, (224, 224)).numpy().astype('float32')
    pred = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    best = int(np.argmax(pred))
    conf = float(pred[best])

    if conf < CONFIDENCE_MIN:
        return "I'm not sure, try another photo with better lighting.", None

    match = yarn[yarn['class_name'] == names[best]]
    if match.empty:
        return f"The model says '{names[best]}' but that name is not in your yarn_types table.", None
    r = match.iloc[0]

    data = {
        'title': f"{g(r, 'display_name')} yarn",
        'conf': conf,
        'hook': f"{g(r, 'hook_min_mm')} to {g(r, 'hook_max_mm')} mm",
        'uses': g(r, 'best_uses'),
        'stitches': g(r, 'best_stitches'),
        'difficulty': f"{g(r, 'difficulty')} ({g(r, 'difficulty_reason')})",
        'tip': g(r, 'tip'),
        'mistake': g(r, 'common_mistakes'),
        'substitute': g(r, 'substitute_yarn'),
        'yardage': g(r, 'yardage_estimate'),
        'care': g(r, 'care'),
        'patterns': get_patterns(g(r, 'pattern_ids'), patterns),
        'tun_suit': g(r, 'tunisian_suitability'),
        'tun_uses': g(r, 'tunisian_best_uses'),
        'tun_stitches': g(r, 'tunisian_stitches'),
        'tun_tip': g(r, 'tunisian_tip'),
        'tun_links': get_patterns(g(r, 'tunisian_pattern_ids'), patterns),
    }
    return "", data


# ---------------------------------------------------------------- design

def icon(s):
    return (f'<svg width="{s}" height="{s}" viewBox="0 0 100 100" aria-label="logo">'
            '<rect width="100" height="100" rx="24" fill="#C2185B"/>'
            '<path d="M22 84L78 24" stroke="#fff" stroke-width="7" stroke-linecap="round"/>'
            '<path d="M78 24c2-3 8-3 8 1.5 0 3.5-4.5 4-6.5 1.5" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round"/>'
            '<circle cx="46" cy="58" r="25" fill="#FDE3EA"/>'
            '<path d="M27 48c10 5 28 5 40-2M24 60c12 5 30 5 44-2M38 36c4 14 3 30-3 44" fill="none" stroke="#C2185B" stroke-opacity=".55" stroke-width="2.4" stroke-linecap="round"/>'
            '<path d="M68 52c8-2 6-12 14-14" fill="none" stroke="#FDE3EA" stroke-width="3" stroke-linecap="round"/></svg>')


def ball(c, s, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{s}" height="{s}" viewBox="0 0 24 24">'
            f'<circle cx="12" cy="12" r="10.5" fill="{c}"/>'
            '<path d="M4 9c5 2 11 2 16-1M3 14c6 2 12 2 18-1M9 2.5c1.5 6 1 13-1 19" fill="none" stroke="#5A2A3A" stroke-opacity=".35" stroke-width="1.1" stroke-linecap="round"/></svg>')


def hook(c, s, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke-linecap="round">'
            f'<path d="M4 20L16 8" stroke="{c}" stroke-width="3.6"/>'
            '<path d="M16 8l2.6-2.6c1-1 2.6 0 1.8 1.3-.6.9-1.8.6-2.1 0" stroke="#5A2A3A" stroke-width="1.6"/></svg>')


def strand(c, w, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{w}" height="{w // 2}" viewBox="0 0 90 45" fill="none" stroke="{c}" stroke-width="3.4" stroke-linecap="round">'
            '<path d="M4 32c14-28 24 14 38-6s24-14 44-8"/></svg>')


DECOR = (ball("#F2A0B8", 62, -12, "left:6px;top:8px", 0) + hook("#F9C6A8", 70, 28, "right:10px;top:10px", 1)
         + ball("#F9C6A8", 40, 10, "right:18px;top:120px", 2) + strand("#B9D4B0", 84, -8, "left:4px;top:100px", 1.5))

HERO_PAGE = """
<style>
body {margin:0; background:#FFF7F3; font-family:'Quicksand',sans-serif;}
#hero {position:relative; height:230px; text-align:center;}
#hero .ttl {position:relative; padding-top:70px;}
#hero .ttl svg {display:block; margin:0 auto;}
#hero h1 {margin:6px 0 0; color:#5A2A3A; font-size:28px;}
#hero p {margin:4px 0 0; color:#7A5566;}
.fl {position:absolute; transform:rotate(var(--r)); animation:fl 5s ease-in-out infinite;}
@keyframes fl {0%,100%{transform:translateY(0) rotate(var(--r))} 50%{transform:translateY(-10px) rotate(var(--r))}}
@media (prefers-reduced-motion: reduce) {.fl {animation:none;}}
</style>
<div id="hero">""" + DECOR + '<div class="ttl">' + icon(64) + """
<h1>Crochet Yarn Helper</h1>
<p>Snap your yarn, get the hook size, tips and patterns.</p></div></div>
"""

BANNER = ('<div style="display:flex;align-items:center;gap:12px;padding:22px 20px;'
          'border-radius:0 0 28px 28px;background:#F9C6D4;margin-bottom:12px">' + icon(46) +
          '<div><h1 style="margin:0;font-size:22px;color:#5A2A3A">Crochet Yarn Helper</h1>'
          '<p style="margin:4px 0 0;font-size:14px;color:#5A2A3A">Snap your yarn, get the hook size, tips and patterns.</p></div></div>')

PAGE_CSS = """
<style>
.stApp {background:#FFF7F3;}
.block-container {max-width:560px; padding-top:1rem;}
header[data-testid="stHeader"] {background:transparent;}
div.stButton > button {background:#F9C6D4; color:#5A2A3A; border:0; border-radius:999px;
    font-weight:700; padding:0.5rem 1.5rem; box-shadow:0 6px 18px rgba(194,24,91,.15);}
div.stButton > button:hover {background:#F2A0B8; color:#5A2A3A;}
div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-radius:20px;}
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label {color:#4A3040;}
.stApp a {color:#C2185B; font-weight:700;}
div[role="radiogroup"] label {background:#fff; border:1.5px solid #E7A3B8; border-radius:999px; padding:6px 16px; margin-right:6px;}
div[role="radiogroup"] label:has(input:checked) {background:#F9C6D4; border-color:#C2185B;}
[data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #E7A3B8; border-radius:24px; padding:24px;}
[data-testid="stFileUploaderDropzone"] button {background:#F9C6D4; color:#5A2A3A; border:0; border-radius:999px; font-weight:700;}
[data-testid="stCameraInput"] > div {border-radius:24px; overflow:hidden;}
[data-testid="stCameraInput"] button {background:#F9C6D4; color:#5A2A3A; border:0; border-radius:999px; font-weight:700;}
[data-testid="stExpander"] {background:#fff; border:0; border-radius:18px; box-shadow:0 4px 14px rgba(194,24,91,.10);}
</style>
"""


def photo(key):
    """Show your own photo if stitch_photos/<key>.jpg exists next to this file."""
    for ext in ('jpg', 'jpeg', 'png', 'webp'):
        p = os.path.join(HERE, 'stitch_photos', f'{key}.{ext}')
        if os.path.exists(p):
            im = Image.open(p).convert('RGB')
            im.thumbnail((160, 160))
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=80)
            data = base64.b64encode(buf.getvalue()).decode()
            return (f'<img src="data:image/jpeg;base64,{data}" alt="{key}" '
                    'style="width:72px;height:72px;object-fit:cover;border-radius:14px">')
    return ''


def sym(inner):
    return ('<svg width="40" height="40" viewBox="0 0 40 40" fill="none" stroke="#5A2A3A" '
            'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            + inner + '</svg>')


# YouTube Short IDs. Leave '' for no video (the tools are photos only).
VIDEOS = {
    'chain': '7v-mssy5rKU',
    'slip': 'y70CjT8XXnY',
    'sc': 'xl-HOQFfhWI',
    'hdc': '6IkAhQYJXec',
    'dc': 'kIM2iQi14Z0',
    'magic': 'F4eQO8RnAIY',
    'hook': '', 'darning': '', 'scissors': '', 'markers': '', 'counter': '',
}


def row(icon_svg, title, desc, key):
    vid = VIDEOS.get(key, '')
    watch = ''
    if vid:
        watch = (f'<details data-v="{vid}" style="margin-top:6px">'
                 '<summary style="cursor:pointer;color:#C2185B;font-weight:700;font-size:14px">&#9654; Watch video</summary></details>'
                 '<script>(function(){var d=document.currentScript.previousElementSibling;'
                 'd.addEventListener("toggle",function(){if(d.open&&!d.querySelector("iframe")){'
                 'var f=document.createElement("iframe");f.src="https://www.youtube.com/embed/"+d.dataset.v;'
                 'f.style.cssText="width:200px;height:356px;border:0;border-radius:12px;margin-top:8px;display:block";'
                 'f.allow="autoplay; encrypted-media; picture-in-picture";'
                 'f.referrerPolicy="strict-origin-when-cross-origin";'
                 'f.allowFullscreen=true;d.appendChild(f);}});})();</script>')
    return ('<div style="display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #F0D5DD">'
            f'<div style="flex:none;width:44px;text-align:center">{icon_svg}</div>'
            f'<div style="flex:1"><b>{title}</b><div style="font-size:14px">{desc}</div>{watch}</div>'
            f'{photo(key)}</div>')


STITCHES = [
    (sym('<ellipse cx="20" cy="20" rx="12" ry="7"/>'), "Chain (ch)", "The base of every project", "chain"),
    (sym('<circle cx="20" cy="20" r="4.5" fill="#5A2A3A"/>'), "Slip stitch (sl st)", "Joins rounds and finishes the edge", "slip"),
    (sym('<path d="M20 8v24M8 20h24"/>'), "Single crochet (sc)", "The easiest stitch, tight and dense", "sc"),
    (sym('<path d="M10 9h20M20 9v24"/>'), "Half double crochet (hdc)", "Between single and double crochet", "hdc"),
    (sym('<path d="M10 9h20M20 9v24M14 18l12-5"/>'), "Double crochet (dc)", "Taller stitch, works up fast", "dc"),
    (sym('<circle cx="20" cy="20" r="10"/><path d="M26 27c3 4 7 5 9 5"/>'), "Magic ring", "Starts round pieces like plushies", "magic"),
]

TOOLS = [
    (sym('<path d="M8 32L28 12" stroke-width="4"/><path d="M28 12l3-3c1.5-1.5 4 0 3 1.8-.8 1.3-2.6 1-3 .2"/>'), "Crochet hook", "The size is on your yarn label", "hook"),
    (sym('<path d="M6 34L33 7"/><ellipse cx="33" cy="7" rx="2" ry="4.5" transform="rotate(45 33 7)"/>'), "Darning needle", "Also called a yarn needle, for weaving in ends", "darning"),
    (sym('<circle cx="12" cy="30" r="4"/><circle cx="28" cy="30" r="4"/><path d="M15 27L30 8M25 27L10 8"/>'), "Scissors", "Small and sharp", "scissors"),
    (sym('<circle cx="20" cy="22" r="9"/><path d="M20 13v-5"/>'), "Stitch markers", "Mark the start of a round", "markers"),
    (sym('<rect x="8" y="10" width="24" height="20" rx="4"/><text x="20" y="25" text-anchor="middle" font-size="12" fill="#5A2A3A" stroke="none">12</text>'), "Row counter", "Keeps track of your rows", "counter"),
]

PLAYLIST = "PLLpVur4DPg1jlHpxaXYxXMDJK3AUCbwL_"


# ---------------------------------------------------------------- sound

def play_sound(kind):
    notes = {'click': [[660, 0.08]],
             'done': [[523, 0.12], [659, 0.12], [784, 0.25]]}[kind]
    components.html(f"""
<script>
try {{
  const AC = window.parent.AudioContext || window.parent.webkitAudioContext;
  const ctx = new AC();
  let t = ctx.currentTime;
  for (const [f, d] of {notes}) {{
    const o = ctx.createOscillator(); const g = ctx.createGain();
    o.frequency.value = f; o.connect(g); g.connect(ctx.destination);
    g.gain.setValueAtTime(0.5, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + d);
    o.start(t); o.stop(t + d); t += d;
  }}
}} catch (e) {{}}
</script>""", height=0)


# ---------------------------------------------------------------- pages

st.markdown(PAGE_CSS, unsafe_allow_html=True)
st.session_state.setdefault('entered', False)

sound = st.session_state.pop('sound', None)
if sound:
    play_sound(sound)

components.html("""
<script>
(function () {
  const w = window.parent;
  if (w.__crochetClick) return;
  w.__crochetClick = true;
  const AC = w.AudioContext || w.webkitAudioContext;
  let ctx;
  w.document.addEventListener('click', function (e) {
    if (!e.target.closest('[role="tab"], [data-testid="stExpander"] summary, div[role="radiogroup"] label')) return;
    try {
      ctx = ctx || new AC();
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.frequency.value = 600;
      o.connect(g);
      g.connect(ctx.destination);
      const t = ctx.currentTime;
      g.gain.setValueAtTime(0.5, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      o.start(t);
      o.stop(t + 0.08);
    } catch (err) {}
  }, true);
})();
</script>
""", height=0)


def show_result(d):
    st.markdown(f"### {d['title']}  ({d['conf'] * 100:.0f}% sure)")
    st.markdown(f"**Hook:** {d['hook']}")
    st.markdown(f"**Best uses:** {d['uses']}")

    with st.expander("Tips and common mistakes", expanded=True):
        st.markdown(f"**Tip:** {d['tip']}")
        st.markdown(f"**Common mistake:** {d['mistake']}")
        st.markdown(f"**Best stitches:** {d['stitches']}")
        st.markdown(f"**Difficulty:** {d['difficulty']}")

    with st.expander("Patterns for this yarn", expanded=True):
        if d['patterns']:
            st.markdown("\n".join(d['patterns']))
        else:
            st.write("No pattern added yet.")

    with st.expander("Tunisian crochet option"):
        st.markdown(f"**Suitability:** {d['tun_suit']}")
        if d['tun_suit'] != 'rarely':
            st.markdown(f"**Best uses:** {d['tun_uses']}")
            st.markdown(f"**Stitches:** {d['tun_stitches']}")
        st.markdown(f"**Tip:** {d['tun_tip']}")
        if d['tun_links']:
            st.markdown("\n".join(d['tun_links']))

    with st.expander("Care, yardage and substitutes"):
        st.markdown(f"**Care:** {d['care']}")
        st.markdown(f"**Yardage:** {d['yardage']}")
        st.markdown(f"**Substitute:** {d['substitute']}")


WORK_PAGE = r"""
<style>
body{margin:0;font-family:sans-serif;color:#4A3040}
.box{background:#fff;border-radius:20px;padding:14px 16px}
h3{margin:0 0 4px;color:#5A2A3A}
p.s{margin:0 0 12px;font-size:14px}
.btn{display:inline-block;background:#F9C6D4;color:#5A2A3A;border-radius:999px;font-weight:700;padding:10px 18px;margin:0 6px 8px 0;cursor:pointer;font-size:15px}
input[type=text]{width:100%;box-sizing:border-box;padding:10px 12px;border:1.5px solid #E7A3B8;border-radius:14px;font-size:15px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}
.card{background:#FFF7F3;border-radius:16px;overflow:hidden;padding-bottom:4px}
.card img{width:100%;height:140px;object-fit:cover;display:block}
.card .t{padding:6px 8px;font-size:13px}
.card .t b{display:block;color:#5A2A3A}
.card a,.card button{font-size:13px;color:#C2185B;font-weight:700;background:none;border:0;padding:4px 8px;cursor:pointer;text-decoration:none}
.msg{font-size:14px;margin-top:8px}
</style>
<div class="box">
<h3>My crochet work</h3>
<p class="s">Photos are saved only on this phone. Nobody else can see them.</p>
<input type="text" id="name" placeholder="Name your project (optional)" maxlength="40">
<label class="btn" for="cam">Take a photo</label>
<label class="btn" for="gal">Add from gallery</label>
<input id="cam" type="file" accept="image/*" capture="environment" hidden>
<input id="gal" type="file" accept="image/*" hidden>
<div class="msg" id="msg"></div>
<div class="grid" id="grid"></div>
</div>
<script>
var DB='crochet-archive', ST='works';
var msg=document.getElementById('msg'), grid=document.getElementById('grid');
function openDb(){return new Promise(function(res,rej){var r=indexedDB.open(DB,1);
  r.onupgradeneeded=function(){r.result.createObjectStore(ST,{keyPath:'id'});};
  r.onsuccess=function(){res(r.result);};r.onerror=function(){rej(r.error);};});}
function tx(mode,fn){return openDb().then(function(db){return new Promise(function(res,rej){
  var t=db.transaction(ST,mode);var out=fn(t.objectStore(ST));
  t.oncomplete=function(){res(out&&out.result);};t.onerror=function(){rej(t.error);};});});}
function getAll(){return tx('readonly',function(s){return s.getAll();});}
function put(it){return tx('readwrite',function(s){return s.put(it);});}
function remove(id){return tx('readwrite',function(s){return s.delete(id);});}
function shrink(file){return new Promise(function(res,rej){
  var url=URL.createObjectURL(file),img=new Image();
  img.onload=function(){var k=Math.min(1,1000/Math.max(img.width,img.height));
    var c=document.createElement('canvas');c.width=Math.round(img.width*k);c.height=Math.round(img.height*k);
    c.getContext('2d').drawImage(img,0,0,c.width,c.height);URL.revokeObjectURL(url);
    res(c.toDataURL('image/jpeg',0.8));};
  img.onerror=function(){rej(new Error('bad image'));};img.src=url;});}
function render(){getAll().then(function(items){
  items.sort(function(a,b){return b.id-a.id;});
  grid.innerHTML='';
  if(!items.length){msg.textContent='Nothing saved yet. Take your first photo!';return;}
  msg.textContent=items.length+' saved';
  items.forEach(function(it){
    var card=document.createElement('div');card.className='card';
    var im=document.createElement('img');im.src=it.data;card.appendChild(im);
    var t=document.createElement('div');t.className='t';
    var b=document.createElement('b');b.textContent=it.name||'My project';
    var d=document.createElement('span');d.textContent=new Date(it.id).toLocaleDateString();
    t.appendChild(b);t.appendChild(d);card.appendChild(t);
    var a=document.createElement('a');a.textContent='Download';a.href=it.data;a.download=(it.name||'crochet')+'.jpg';
    var x=document.createElement('button');x.textContent='Delete';
    x.onclick=function(){if(confirm('Delete this photo?')){remove(it.id).then(render);}};
    card.appendChild(a);card.appendChild(x);grid.appendChild(card);
  });
}).catch(function(){msg.textContent='Saving is not available in this browser.';});}
function add(file){if(!file)return;msg.textContent='Saving...';
  shrink(file).then(function(data){
    return put({id:Date.now(),name:document.getElementById('name').value.trim(),data:data});})
  .then(function(){document.getElementById('name').value='';render();})
  .catch(function(){msg.textContent='Could not save this photo.';});}
['cam','gal'].forEach(function(id){var el=document.getElementById(id);
  el.onchange=function(){add(el.files[0]);el.value='';};});
render();
</script>
"""


def rows_box(items):
    return ('<div style="font-family:sans-serif;color:#4A3040;background:#fff;'
            'border-radius:20px;padding:6px 16px">' + ''.join(row(*i) for i in items) + '</div>')


if not st.session_state.entered:
    components.html(HERO_PAGE, height=250)
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        if st.button("Your crochet assistant", use_container_width=True):
            st.session_state.sound = 'click'
            st.session_state.entered = True
            st.rerun()
else:
    st.markdown(BANNER, unsafe_allow_html=True)
    tab_helper, tab_start, tab_work = st.tabs(["Yarn Helper", "Start here", "My work"])

    with tab_helper:
        st.markdown("**1.** Choose how to add your yarn. **2.** Add a clear photo. **3.** Read the result below.")
        source = st.radio("How do you want to add your yarn?",
                          ["Take a photo", "Upload a photo"], horizontal=True)
        if source == "Take a photo":
            chosen = st.camera_input("Take a photo of your yarn")
        else:
            chosen = st.file_uploader("Choose a photo from your gallery",
                                      type=["jpg", "jpeg", "png", "webp"])
        st.caption("Tip: good light and a close-up of the yarn work best.")

        with st.container(border=True):
            if chosen is None:
                st.write("Your result will appear here after you add a photo.")
            else:
                with st.spinner("Looking at your yarn..."):
                    message, data = predict(Image.open(chosen))
                if data is None:
                    st.warning(message)
                else:
                    show_result(data)
                    key = (chosen.name, chosen.size)
                    if st.session_state.get('last_done') != key:
                        st.session_state.last_done = key
                        play_sound('done')

    with tab_start:
        watch, stitches, tools = st.tabs(["Watch", "Stitches", "Tools"])
        with watch:
            st.markdown("Watch these in order, they start from the very basics.")
            components.iframe(f"https://www.youtube.com/embed/videoseries?list={PLAYLIST}", height=300)
            st.markdown(f"[Open the playlist on YouTube](https://youtube.com/playlist?list={PLAYLIST})")
        with stitches:
            components.html(rows_box(STITCHES), height=600, scrolling=True)
        with tools:
            components.html(rows_box(TOOLS), height=100 * len(TOOLS) + 30)

    with tab_work:
        components.html(WORK_PAGE, height=720, scrolling=True)

    if st.button("Back to welcome"):
        st.session_state.sound = 'click'
        st.session_state.entered = False
        st.rerun()
