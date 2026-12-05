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
    model = load_model()
    yarn, patterns = load_tables()

    arr = np.array(pil_img.convert('RGB'))
    arr = tf.image.resize(arr, (224, 224)).numpy().astype('float32')
    pred = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    best = int(np.argmax(pred))
    conf = float(pred[best])

    if conf < CONFIDENCE_MIN:
        return "I'm not sure, try another photo with better lighting."

    match = yarn[yarn['class_name'] == names[best]]
    if match.empty:
        return f"The model says '{names[best]}' but that name is not in your yarn_types table."
    r = match.iloc[0]

    out = [f"## {g(r, 'display_name')} yarn ({conf * 100:.0f}% sure)"]
    out.append(f"**Hook:** {g(r, 'hook_min_mm')} to {g(r, 'hook_max_mm')} mm")
    out.append(f"**Best uses:** {g(r, 'best_uses')}")
    out.append(f"**Best stitches:** {g(r, 'best_stitches')}")
    out.append(f"**Difficulty:** {g(r, 'difficulty')} ({g(r, 'difficulty_reason')})")
    out.append(f"**Tip:** {g(r, 'tip')}")
    out.append(f"**Common mistake:** {g(r, 'common_mistakes')}")
    out.append(f"**Substitute:** {g(r, 'substitute_yarn')}")
    out.append(f"**Yardage:** {g(r, 'yardage_estimate')}")
    out.append(f"**Care:** {g(r, 'care')}")

    links = get_patterns(g(r, 'pattern_ids'), patterns)
    if links:
        out.append("### Patterns\n" + "\n".join(links))

    out.append("### Tunisian option")
    out.append(f"**Suitability:** {g(r, 'tunisian_suitability')}")
    if g(r, 'tunisian_suitability') != 'rarely':
        out.append(f"**Best uses:** {g(r, 'tunisian_best_uses')}")
        out.append(f"**Stitches:** {g(r, 'tunisian_stitches')}")
    out.append(f"**Tip:** {g(r, 'tunisian_tip')}")
    t_links = get_patterns(g(r, 'tunisian_pattern_ids'), patterns)
    if t_links:
        out.append("\n".join(t_links))

    return "\n\n".join(out)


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


def row(icon_svg, title, desc, key):
    return ('<div style="display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #F0D5DD">'
            f'<div style="flex:none;width:44px;text-align:center">{icon_svg}</div>'
            f'<div style="flex:1"><b>{title}</b><div style="font-size:14px">{desc}</div></div>'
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

PLAYER = (
    '<div style="position:relative;width:100%;padding-bottom:56.25%;'
    'border-radius:18px;overflow:hidden;margin:8px 0">'
    f'<iframe src="https://www.youtube.com/embed/videoseries?list={PLAYLIST}" '
    'title="Crochet for beginners playlist" '
    'style="position:absolute;inset:0;width:100%;height:100%;border:0" '
    'allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" '
    'allowfullscreen></iframe></div>'
    '<p style="font-size:14px">Video not showing? '
    f'<a href="https://youtube.com/playlist?list={PLAYLIST}" target="_blank" style="color:#C2185B">'
    'Open the playlist on YouTube</a></p>'
)

START_HTML = (
    '<div style="font-family:sans-serif;color:#4A3040;background:#fff;border-radius:20px;padding:16px 20px">'
    '<h2 style="margin:0 0 6px">New to crochet? Start here</h2>'
    '<p>Watch these in order, they start from the very basics.</p>'
    + PLAYER +
    '<h3>Basic stitches (US terms)</h3>' + ''.join(row(*s) for s in STITCHES) +
    '<h3>What you need</h3>' + ''.join(row(*t) for t in TOOLS) +
    '</div>'
)


# ---------------------------------------------------------------- pages

st.markdown(PAGE_CSS, unsafe_allow_html=True)

if 'entered' not in st.session_state:
    st.session_state.entered = False

if not st.session_state.entered:
    components.html(HERO_PAGE, height=250)
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        if st.button("Your crochet assistant", use_container_width=True):
            st.session_state.entered = True
            st.rerun()
else:
    st.markdown(BANNER, unsafe_allow_html=True)
    tab_helper, tab_start = st.tabs(["Yarn Helper", "Start here"])

    with tab_helper:
        shot = st.camera_input("Take a photo of your yarn")
        uploaded = st.file_uploader("Or upload one", type=["jpg", "jpeg", "png", "webp"])
        chosen = shot or uploaded

        with st.container(border=True):
            if chosen is None:
                st.write("Your result will appear here after you take or upload a photo.")
            else:
                with st.spinner("Looking at your yarn..."):
                    result = predict(Image.open(chosen))
                st.markdown(result)

    with tab_start:
        components.html(START_HTML, height=1700, scrolling=True)
