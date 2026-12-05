import os
import re
import json
import html
import time
import base64
import inspect
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
import networkx as nx
import onnxruntime as ort
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(page_title="Poirot | Persian NER", page_icon="🔎",
                   layout="wide", initial_sidebar_state="collapsed")

BASE_DIR = Path(__file__).resolve().parent
HF_REPO_ID = os.getenv("HF_REPO_ID", "alireza380/poirot-persian-ner")
HF_REVISION = os.getenv("HF_REVISION", "main")
MODEL_FILENAME = "model_int8.onnx"
MAX_LENGTH = 512
CHUNK_TOKEN_LIMIT = 440
CHUNK_OVERLAP = 32
MAX_CHARS = 20000
CPU_THREADS = min(os.cpu_count() or 2, 4)

INTRO_SECONDS = 5
MIN_LOADER_SECONDS = 5
ANALYZE_LABEL = "🔍 بررسی پرونده"
INTRO_TEXT = ("Hastings, mon ami — AI is my detective’s cane: it illuminates the clues, "
              "but the heart of truth still belongs to humans")
DEFAULT_TEXT = ("هرکول پوآرو به همراه کاپیتان هستینگز به لندن سفر کرد. "
                "پوآرو در هتل کارلتون اقامت داشت. "
                "بازرس جپ در لندن از پوآرو درباره قتل پرسید.")

ASCII_ART = r"""
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠪⣂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠨⣿⣧⡀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠠⣿⣿⣧⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⢀⣾⣾⣦⣄⠀⠀⠀⠀⠀⠀⣀⣠⣤⣶⣶⣶⣶⣄⠀⠀⠀⠀⠀⣀⣿⣿⣿⣆⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⣸⡻⣪⣻⣻⣆⠀⠀⠀⠀⣺⡿⡿⡻⡯⣋⡈⠛⠻⣲⡀⠀⠀⠀⣾⣿⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠠⡺⣊⣚⣻⣿⡆⠀⠀⠀⠢⣲⣪⣪⣀⣀⡈⠢⠀⠈⡀⠀⠀⠀⣾⣿⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⣨⡾⣯⣻⣻⡟⠀⠀⠀⠀⠠⡊⡻⠢⡛⠛⠻⠂⠀⠀⠀⠀⠀⢀⣿⣿⣿⡿⠋⡀⡀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠊⠀⠀⠂⠊⠀⠀⠀⠀⠀⠀⠈⠀⠂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⡿⠋⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠊⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠢⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⣺⣾⣶⣶⡶⠚⠛⠢⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⡀⡺⣫⣺⣮⣦⣦⣦⣤⣀⡀⠀⢀⡢⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⡑⡾⣾⣿⣿⡿⣿⣿⣿⣿⣿⡿⠋⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⡀⡀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠠⡺⣶⡫⡩⡋⡉⡈⡈⠉⡉⠈⠂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡂⡻⡻⠃⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⡪⡂⠂⡀⠂⡀⠂⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡀⡀⣠⡂⡀⠊⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⣪⣢⡺⠎⠊⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⡂⡀⠀⡀⡀⡀⡀⡀⡀⣠⣠⣠⣂⣢⣾⡾⠛⠈⠀⠀⠀⠀⠀⣸⣶⡆⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠢⣺⣺⣾⣾⣾⣾⣿⣾⡿⠿⠛⠉⠀⠀⠀⠀⠀⣀⣠⣴⣾⣿⣿⣿⡄⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⣀⡀⠀⠺⡺⣻⣾⡿⠟⠋⠀⠀⠀⠀⠀⣀⣠⣤⣶⣾⣿⣿⣿⣿⣿⣿⣿⣿⣦⡀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⣰⣿⣿⠀⠀⣢⡺⣪⣾⡧⢀⣀⣤⣴⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣧⣀⡀⠀⠀
⠀⠀⠀⠀⠀⠀⣰⣿⣿⣿⣦⣀⣬⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⣀
⠀⠀⠀⠀⢀⣠⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠿⠛⠋⠉⣠⣶⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿
⠀⠀⣠⣶⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣧⠀⠀⣠⣾⣿⣿⣿⣿⠿⠿⢿⡿⣿⡿⣿⡿⢿⣿⡿⠿⢿⣿⠿⠿⣿⣿
⣠⣾⣿⣿⣿⣿⡿⠛⠋⠛⠊⠊⠻⢿⣿⠟⣠⣾⣿⣿⣿⣿⣿⣿⢸⣿⢸⣧⢸⠃⣿⡇⡆⣿⡇⢸⡀⡿⢸⡇⢸⣿
⣿⣿⣿⡿⡻⠋⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⢸⣿⢸⣿⡌⣸⣿⢠⡇⢻⡇⢘⣀⡿⢸⡇⢸⣿
⣿⡿⡫⠊⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⢸⣿⢸⣿⠃⣿⡿⢨⣥⢸⡇⢸⣿⡿⢸⡇⢸⣿
⡫⠊⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣸⣿⣸⣿⣸⣿⣧⣾⣿⣨⣧⣸⣿⣿⣌⣣⣾⣿
⠀⠀⠀⠀⠀⠀⠀⣀⣴⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣯⣯⣯⣯⣯⣯⣯⣯⣯⡯⣯⣯⣯⣯⣯⣯⣿⣿
⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣾⣿⣫⣲⣬⣿⣿⣧⣺⣯⣻⣛⣂⣪⣿⣿
⠀⠀⢀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣾⣿⣿⣿⣿⣿⣿⣿
"""

LABEL_COLORS = {"PER": "#3976C6", "LOC": "#26966D"}
LABEL_NAMES_FA = {"PER": "شخص", "LOC": "مکان"}


def normalize_chars(text):
    """طول متن تغییر نمی‌کند تا موقعیت موجودیت‌ها ثابت بماند."""
    return text.translate(str.maketrans({"\u200c": " ", "\u200d": " ", "ي": "ی", "ك": "ک"}))


def alias_key(name):
    return " ".join(normalize_chars(name).replace("آ", "ا").split())


ALIASES = {
    "هرکول پوآرو": ["هرکول پوارو", "پوآرو", "پوارو", "آقای پوآرو", "آقای پوارو",
                    "موسیو پوآرو", "موسیو پوارو"],
    "هستینگز": ["کاپیتان هستینگز", "آرتور هستینگز", "آرتر هستینگز"],
}
ALIAS_LOOKUP = {alias_key(a): main for main, items in ALIASES.items() for a in [main, *items]}

# تشخیص نوع رابطه بر اساس کلیدواژه‌های جمله (ترتیب = اولویت)
RELATION_RULES = [
    ("جنایت", "#C0392B", {"قتل", "کشت", "کشته", "قاتل", "مقتول", "جسد", "جنایت", "مظنون", "دزدید", "سرقت"}),
    ("ناپدیدی", "#E056A0", {"ناپدید", "مفقود", "گمشده", "ربوده"}),
    ("خانواده", "#8E44AD", {"همسر", "همسرش", "برادر", "برادرش", "خواهر", "خواهرش", "پدر", "پدرش", "مادر", "مادرش", "پسر", "دختر", "ازدواج"}),
    ("گفت‌وگو", "#D35400", {"گفت", "پرسید", "پاسخ", "گفتگو", "صحبت", "نامه", "تلفن"}),
    ("سفر", "#2980B9", {"سفر", "رفت", "رفتند", "آمد", "آمدند", "رسید", "رسیدند", "بازگشت", "برگشت", "حرکت"}),
    ("اقامت", "#16A085", {"اقامت", "زندگی", "ساکن", "ماند", "خانه", "منزل"}),
    ("همراهی", "#B7860B", {"همراه", "همراهی", "دوست", "دوستش", "همکار", "ملاقات", "دیدار"}),
]
DEFAULT_RELATION = ("هم‌رخدادی", "#9A8F7A")
PLACE_RELATION = ("حضور در مکان", "#2ECC9A")
PRONOUN_RELATION = ("ارجاع ضمیر (حدسی)", "#7F8CFF")
RELATION_COLORS = {name: color for name, color, _ in RELATION_RULES}
RELATION_COLORS.update([PLACE_RELATION, PRONOUN_RELATION, DEFAULT_RELATION])


# ============================================================
# 2. STYLE
# ============================================================

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;800&display=swap');
html, body, [class*="css"] { font-family:'Vazirmatn',Tahoma,sans-serif !important; }
.stApp { background:radial-gradient(circle at 8% 8%,#F7EACB 0,transparent 27%),linear-gradient(135deg,#FFFDF7,#FFF9EC 55%,#FFFDF7); color:#303746; }
[data-testid="stHeader"] { background:transparent; }
.hero { padding:22px; margin-bottom:22px; border:1px solid #E8D9B9; border-radius:24px; background:rgba(255,251,240,.92); box-shadow:0 10px 35px rgba(104,79,32,.07); text-align:center; }
.hero h1 { color:#26354D; font-size:clamp(2rem,5vw,3.2rem); font-weight:800; margin:0; }
.hero pre { font-family:'Courier New',monospace; font-size:10px; line-height:1; color:#9A835B; background:transparent; display:inline-block; }
.stTextArea textarea { direction:rtl; text-align:right; font-size:16px; background:#FFFEFA; color:#303746; }
.stButton > button { border:1px solid #C59A48; background:linear-gradient(135deg,#F5D991,#E7C273); color:#283449; border-radius:13px; font-weight:700; min-height:44px; }
.result-panel { background:rgba(255,255,255,.85); border:1px solid #E9DFC9; border-radius:18px; padding:18px; direction:rtl; text-align:right; line-height:2.6; white-space:pre-wrap; }
.entity-tag { padding:2px 7px; border-radius:8px; font-weight:700; border:1px solid; }
.overlay { position:fixed; inset:0; z-index:999999; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; padding:24px; }
.intro { background:radial-gradient(circle,#2B3A55,#0F1522 75%); }
.intro .quote { direction:ltr; max-width:850px; color:#F5D991; font-family:Georgia,serif; font-style:italic; font-size:clamp(1.4rem,3.4vw,2.4rem); line-height:1.6; animation:appear 1.6s ease both; }
.intro .bar { width:260px; height:3px; margin-top:34px; background:rgba(245,217,145,.2); }
.intro .bar i { display:block; height:100%; background:#F5D991; animation:fill 5s linear both; }
.loading { background:rgba(20,26,40,.72); backdrop-filter:blur(7px); }
.window { direction:rtl; background:#FFFDF5; border:2px solid #C49A45; border-radius:24px; padding:34px 42px; max-width:520px; box-shadow:0 25px 80px rgba(0,0,0,.4); animation:appear .35s ease both; }
.window .lens { font-size:64px; display:inline-block; animation:search 1.6s ease-in-out infinite; }
.window h2 { color:#9C7425; font-size:1.6rem; font-weight:800; }
.window p { color:#6F6C63; }
@keyframes appear { from {opacity:0; transform:translateY(18px) scale(.97);} to {opacity:1; transform:none;} }
@keyframes fill { from {width:0;} to {width:100%;} }
@keyframes search { 0%,100% {transform:translateX(-35px) rotate(-12deg);} 50% {transform:translateX(35px) rotate(12deg);} }
</style>""", unsafe_allow_html=True)


# ============================================================
# 3. INTRO (فقط یک بار در هر ورود)
# ============================================================

if not st.session_state.get("intro_done"):
    intro = st.empty()
    intro.markdown(
        f'<div class="overlay intro"><div class="quote">{html.escape(INTRO_TEXT)}</div>'
        '<div class="bar"><i></i></div></div>', unsafe_allow_html=True)
    time.sleep(INTRO_SECONDS)
    intro.empty()
    st.session_state["intro_done"] = True


# ============================================================
# 4. MUSIC (پیش‌فرض خاموش؛ با کلیک «بررسی پرونده» روشن می‌شود)
# ============================================================

MUSIC_JS = """
<script>
(function () {
  const W = __TARGET__, D = W.document;
  if (D.getElementById("poirot-bgm")) return;

  // کد در خود صفحه اصلی اجرا می‌شود تا با بازسازی iframe از کار نیفتد
  const boot = function (b64) {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const audio = document.createElement("audio");
    audio.id = "poirot-bgm";
    audio.src = URL.createObjectURL(new Blob([bytes], {type: "audio/mpeg"}));
    audio.loop = true;
    audio.volume = 0.5;
    document.body.appendChild(audio);

    const btn = document.createElement("button");
    btn.id = "poirot-music-btn";
    btn.type = "button";
    btn.style.cssText = "position:fixed;top:14px;left:14px;width:46px;height:46px;border-radius:50%;border:1px solid #C59A48;background:#F5D991;cursor:pointer;z-index:1000001;font-size:20px;";
    const paint = () => { btn.textContent = audio.paused ? "🔇" : "🎵"; };
    audio.onplay = audio.onpause = paint;
    paint();
    btn.onclick = () => { audio.paused ? audio.play() : audio.pause(); };
    document.body.appendChild(btn);

    // پخش درون همان رویداد کلیک، تا مرورگر آن را مسدود نکند
    document.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (b && b.innerText.includes("بررسی پرونده")) audio.play().catch(() => {});
    }, true);
  };

  const s = D.createElement("script");
  s.textContent = "(" + boot.toString() + ")('__AUDIO__');";
  D.body.appendChild(s);
})();
</script>
"""


def find_audio_file():
    for folder in (BASE_DIR / "assets", BASE_DIR):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() == ".mp3":
                    return path
    return None


@st.cache_resource(show_spinner=False)
def load_audio_base64(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def render_frame(content, height):
    if hasattr(st, "iframe"):
        st.iframe(content, height=max(height, 1))
    else:
        import streamlit.components.v1 as components
        components.html(content, height=height)


def render_music():
    path = find_audio_file()
    if not path:
        st.caption("فایل mp3 در پوشه assets یا کنار app.py پیدا نشد.")
        return
    code = MUSIC_JS.replace("__AUDIO__", load_audio_base64(str(path)))
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
        st.html(code.replace("__TARGET__", "window"), unsafe_allow_javascript=True)
    else:
        render_frame(code.replace("__TARGET__", "window.parent"), 0)


# ============================================================
# 5. MODEL & INFERENCE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    model_dir = Path(snapshot_download(
        repo_id=HF_REPO_ID, revision=HF_REVISION, token=os.getenv("HF_TOKEN"),
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.txt", MODEL_FILENAME]))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in config["id2label"].items()}
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True, local_files_only=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    session = ort.InferenceSession(str(model_dir / MODEL_FILENAME), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session, id2label


def sentence_spans(text):
    spans, start = [], 0
    for match in re.finditer(r"[.!?؟؛\n]+", text):
        if text[start:match.end()].strip():
            spans.append((start, match.end()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def split_long_span(text, start, end, tokenizer):
    offsets = tokenizer(text[start:end], add_special_tokens=False,
                        return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) <= CHUNK_TOKEN_LIMIT:
        return [(start, end)]
    chunks = []
    for i in range(0, len(offsets), CHUNK_TOKEN_LIMIT - CHUNK_OVERLAP):
        j = min(i + CHUNK_TOKEN_LIMIT, len(offsets))
        chunks.append((start + offsets[i][0], start + offsets[j - 1][1]))
        if j == len(offsets):
            break
    return chunks


def decode_chunk(chunk, base, tokenizer, session, id2label):
    encoded = tokenizer(chunk, return_tensors="np", return_offsets_mapping=True,
                        truncation=True, max_length=MAX_LENGTH)
    offsets = encoded.pop("offset_mapping")[0].tolist()
    inputs = {}
    for item in session.get_inputs():
        value = encoded[item.name] if item.name in encoded else np.zeros_like(encoded["input_ids"])
        inputs[item.name] = np.asarray(value, dtype=np.int64)
    predictions = session.run(None, inputs)[0][0].argmax(axis=-1).tolist()

    found, current = [], None
    for pred, (s, e) in zip(predictions, offsets):
        if s == e:
            continue
        label = str(id2label.get(pred, "O")).upper()
        kind = label[-3:] if label.endswith(("-PER", "-LOC")) else None
        if kind is None:
            current = None
            continue
        # زیرواژه‌های چسبیده همیشه ادامه همان موجودیت‌اند
        if current and current["type"] == kind and (not label.startswith("B-") or s + base == current["end"]):
            current["end"] = e + base
        else:
            current = {"type": kind, "start": s + base, "end": e + base}
            found.append(current)
    return found


PLACE_PREFIX = re.compile(
    r"(?<!\w)(?:هتل|خیابان|میدان|ایستگاه|عمارت|رستوران|کافه)(?: +(?:گراند|بزرگ|رویال))? +$")


def complete_span(text, item):
    """موجودیت را تا مرز کامل واژه گسترش می‌دهد (مثلاً «پول» ← «متروپول»)."""
    start, end = item["start"], item["end"]
    while start < end and text[start].isspace():
        start += 1
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    if item["type"] == "LOC":
        prefix = PLACE_PREFIX.search(text[:start])
        if prefix:
            start = prefix.start()
    item["start"], item["end"] = start, end
    return item


def predict_entities(text, tokenizer, session, id2label):
    found = []
    for s_start, s_end in sentence_spans(text):
        for start, end in split_long_span(text, s_start, s_end, tokenizer):
            found += decode_chunk(text[start:end], start, tokenizer, session, id2label)

    found = [complete_span(text, x) for x in found]
    merged = []
    for item in sorted(found, key=lambda x: (x["start"], x["end"])):
        if merged and item["start"] < merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
        else:
            merged.append(item)

    for item in merged:
        raw = text[item["start"]:item["end"]]
        item["start"] += len(raw) - len(raw.lstrip())
        item["end"] -= len(raw) - len(raw.rstrip())
        name = " ".join(raw.split())
        item["entity"] = ALIAS_LOOKUP.get(alias_key(name), name) if item["type"] == "PER" else name
    return [x for x in merged if x["entity"]]


# ============================================================
# 6. GRAPH
# ============================================================

def detect_relations(sentence):
    words = set(re.findall(r"[آ-ی]+", normalize_chars(sentence)))
    return [name for name, _, keys in RELATION_RULES if words & keys] or [DEFAULT_RELATION[0]]


def build_graph(text, entities):
    graph = nx.Graph()
    for ent in entities:
        name = ent["entity"]
        if name not in graph:
            graph.add_node(name, type=ent["type"], count=0)
        graph.nodes[name]["count"] += 1

    def link(a, b, relations, sentence):
        if not graph.has_edge(a, b):
            graph.add_edge(a, b, weight=0, relations=Counter(), evidence=[])
        edge = graph[a][b]
        edge["weight"] += 1
        edge["relations"].update(relations)
        edge["evidence"].append(sentence)

    previous_people, previous_sentence = [], ""
    for start, end in sentence_spans(text):
        found = [e for e in entities if start <= e["start"] < end]
        names = list(dict.fromkeys(e["entity"] for e in found))
        people = [n for n in names if graph.nodes[n]["type"] == "PER"]
        sentence = text[start:end].strip()
        for a, b in combinations(names, 2):
            kinds = {graph.nodes[a]["type"], graph.nodes[b]["type"]}
            if kinds == {"PER"}:
                link(a, b, detect_relations(sentence), sentence)
            else:
                link(a, b, [PLACE_RELATION[0]], sentence)

        # «آن‌ها» به اشخاص جمله قبل برمی‌گردد؛ فقط اولین شخص جمله فعلی وصل می‌شود
        if people and re.search(r"(?<!\w)(آن ?ها|ایشان)(?!\w)", normalize_chars(sentence)):
            for other in previous_people:
                if other not in people:
                    link(people[0], other, [PRONOUN_RELATION[0]], previous_sentence + " " + sentence)
        previous_people, previous_sentence = people, sentence
    return graph


def main_relation(counter):
    order = list(RELATION_COLORS)
    return min(counter, key=lambda r: (r == DEFAULT_RELATION[0], -counter[r], order.index(r)))


def analyze_nodes(graph):
    degree = nx.degree_centrality(graph) if len(graph) > 1 else {n: 0 for n in graph}
    between = nx.betweenness_centrality(graph)
    if graph.number_of_edges():
        groups = nx.community.greedy_modularity_communities(graph, weight="weight")
    else:
        groups = [{n} for n in graph]
    group_of = {n: i + 1 for i, members in enumerate(groups) for n in members}
    rows = [{"نام": n, "نوع": LABEL_NAMES_FA[d["type"]], "تکرار": d["count"],
             "ارتباطات": graph.degree(n), "مرکزیت": round(degree[n], 2),
             "نقش واسطه": round(between[n], 2), "گروه": group_of[n]}
            for n, d in graph.nodes(data=True)]
    return pd.DataFrame(rows).sort_values(["ارتباطات", "تکرار"], ascending=False)


def edge_table(graph):
    return pd.DataFrame([{"از": a, "به": b, "رابطه": "، ".join(d["relations"]),
                          "قدرت": d["weight"], "شاهد": " | ".join(d["evidence"])}
                         for a, b, d in graph.edges(data=True)])


GRAPH_HTML = """<!doctype html><html dir="rtl"><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;700&display=swap');
body{margin:0;font-family:Vazirmatn,Tahoma,sans-serif;color:#EDE6D6;background:#111827;border-radius:18px;overflow:hidden}
#bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:10px 14px;font-size:13px;background:#192235}
select,button{font-family:inherit;background:#25334A;color:#F5D991;border:1px solid #C49A45;border-radius:8px;padding:4px 10px}
#wrap{position:relative}svg{width:100%;height:600px;display:block;touch-action:none;direction:ltr;background:radial-gradient(circle,#1E2A44,#0D121F)}
.link{stroke-linecap:round;stroke-dasharray:10 5;animation:flow 1s linear infinite;cursor:pointer}
@keyframes flow{to{stroke-dashoffset:-15}}
text{direction:rtl;text-anchor:middle;paint-order:stroke;stroke:#0D121F;stroke-width:4px;fill:#FFF8E6;pointer-events:none}
.elabel{font-size:11px}.nlabel{font-size:14px;font-weight:700}.node{cursor:grab}.dim{opacity:.1}
#info{position:absolute;top:10px;right:10px;width:260px;max-height:560px;overflow:auto;background:rgba(25,34,53,.95);border:1px solid #C49A45;border-radius:12px;padding:12px;font-size:13px;line-height:1.9;display:none}
#legend span{margin-left:10px}
</style></head><body>
<div id="bar"><label>رابطه <select id="rel"><option value="">همه</option></select></label>
<label>حداقل قدرت <input id="min" type="range" min="1" value="1"> <b id="minv">1</b></label>
<label><input id="lab" type="checkbox" checked> برچسب روابط</label>
<button id="reset">چیدمان مجدد</button><div id="legend"></div></div>
<div id="wrap"><svg id="svg" viewBox="0 0 1000 600"></svg><div id="info"></div></div>
<script>
const G = __DATA__, NS = "http://www.w3.org/2000/svg", $ = id => document.getElementById(id);
const svg = $("svg"), info = $("info");
function make(tag, attrs, parent, txt) {
  const el = document.createElementNS(NS, tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  if (txt !== undefined) el.textContent = txt;
  parent.appendChild(el); return el;
}
const lines = make("g", {}, svg), dots = make("g", {}, svg);
const byId = {};
G.nodes.forEach(n => byId[n.id] = n);
G.edges.forEach(e => {
  e.a = byId[e.source]; e.b = byId[e.target];
  e.line = make("line", {class:"link", stroke:G.colors[e.main], "stroke-width":Math.min(2 + e.weight * 1.5, 10)}, lines);
  e.text = make("text", {class:"elabel"}, lines, e.main + (e.weight > 1 ? " ×" + e.weight : ""));
  e.line.onclick = ev => { ev.stopPropagation(); focus(x => x === e, e.source + " ↔ " + e.target, [e]); };
});
G.nodes.forEach(n => {
  n.r = 16 + Math.min(n.count * 3 + n.degree * 2, 26);
  n.g = make("g", {class:"node"}, dots);
  make("circle", {r:n.r + 6, fill:G.types[n.type], opacity:.22}, n.g);
  make("circle", {r:n.r, fill:G.types[n.type], stroke:"#F5D991", "stroke-width":2}, n.g);
  make("text", {y:5, style:"font-size:18px"}, n.g, n.type === "PER" ? "👤" : "📍");
  make("text", {class:"nlabel", y:n.r + 20}, n.g, n.id);
  n.g.onpointerdown = ev => { drag = n; moved = false; svg.setPointerCapture(ev.pointerId); };
});
let alpha = 1, drag = null, moved = false;
function layout() {
  G.nodes.forEach((n, i) => {
    const t = 2 * Math.PI * i / G.nodes.length;
    n.x = 500 + 220 * Math.cos(t); n.y = 300 + 200 * Math.sin(t); n.vx = n.vy = 0;
  });
  alpha = 1;
}
function step() {
  const N = G.nodes;
  for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
    const a = N[i], b = N[j], dx = b.x - a.x || .1, dy = b.y - a.y || .1;
    const d2 = Math.max(dx * dx + dy * dy, 400), d = Math.sqrt(d2), f = 9000 / d2 * alpha;
    a.vx -= dx / d * f; a.vy -= dy / d * f; b.vx += dx / d * f; b.vy += dy / d * f;
  }
  G.edges.forEach(e => {
    const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y, d = Math.hypot(dx, dy) || 1;
    const f = (d - 190) * .02 * alpha;
    e.a.vx += dx / d * f; e.a.vy += dy / d * f; e.b.vx -= dx / d * f; e.b.vy -= dy / d * f;
  });
  N.forEach(n => {
    n.vx += (500 - n.x) * .006 * alpha; n.vy += (300 - n.y) * .009 * alpha;
    n.vx *= .82; n.vy *= .82;
    if (n !== drag) { n.x += n.vx; n.y += n.vy; }
    n.x = Math.max(60, Math.min(940, n.x)); n.y = Math.max(50, Math.min(540, n.y));
    n.g.setAttribute("transform", `translate(${n.x},${n.y})`);
  });
  G.edges.forEach(e => {
    e.line.setAttribute("x1", e.a.x); e.line.setAttribute("y1", e.a.y);
    e.line.setAttribute("x2", e.b.x); e.line.setAttribute("y2", e.b.y);
    e.text.setAttribute("x", (e.a.x + e.b.x) / 2); e.text.setAttribute("y", (e.a.y + e.b.y) / 2 - 6);
  });
  alpha = Math.max(alpha * .99, .02);
  requestAnimationFrame(step);
}
function focus(match, title, edges) {
  const keep = new Set();
  G.edges.forEach(e => {
    const on = match(e); e.line.classList.toggle("dim", !on); e.text.classList.toggle("dim", !on);
    if (on) { keep.add(e.a); keep.add(e.b); }
  });
  if (byId[title]) keep.add(byId[title]);
  G.nodes.forEach(n => n.g.classList.toggle("dim", !keep.has(n)));
  info.style.display = "block"; info.textContent = "";
  const add = (tag, txt) => { const el = document.createElement(tag); el.textContent = txt; info.appendChild(el); };
  add("h3", title);
  if (!edges.length) add("p", "ارتباطی ثبت نشده است.");
  edges.forEach(e => {
    add("b", `${e.source} ↔ ${e.target} (${e.relations.join("، ")})`);
    e.evidence.forEach(s => add("p", "« " + s + " »"));
  });
}
function clearFocus() {
  document.querySelectorAll(".dim").forEach(el => el.classList.remove("dim")); info.style.display = "none";
}
function point(ev) { return new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse()); }
svg.onpointermove = ev => { if (!drag) return; const p = point(ev); drag.x = p.x; drag.y = p.y; moved = true; alpha = Math.max(alpha, .25); };
svg.onpointerup = ev => {
  if (drag && !moved) { const n = drag; focus(e => e.a === n || e.b === n, n.id, G.edges.filter(e => e.a === n || e.b === n)); }
  else if (!drag && ev.target === svg) clearFocus();
  drag = null;
};
function filter() {
  const r = $("rel").value, m = +$("min").value; $("minv").textContent = m;
  G.edges.forEach(e => {
    const show = e.weight >= m && (!r || e.relations.includes(r));
    e.line.style.display = show ? "" : "none";
    e.text.style.display = show && $("lab").checked ? "" : "none";
  });
}
[...new Set(G.edges.flatMap(e => e.relations))].forEach(r => {
  $("rel").add(new Option(r, r));
  const s = document.createElement("span"); s.textContent = "● " + r; s.style.color = G.colors[r]; $("legend").appendChild(s);
});
$("min").max = Math.max(1, ...G.edges.map(e => e.weight));
$("rel").onchange = $("min").oninput = $("lab").onchange = filter;
$("reset").onclick = () => { clearFocus(); layout(); };
layout(); step();
</script></body></html>"""


def graph_html(graph):
    data = {
        "colors": RELATION_COLORS,
        "types": LABEL_COLORS,
        "nodes": [{"id": n, "type": d["type"], "count": d["count"], "degree": graph.degree(n)}
                  for n, d in graph.nodes(data=True)],
        "edges": [{"source": a, "target": b, "weight": d["weight"], "main": main_relation(d["relations"]),
                   "relations": list(d["relations"]), "evidence": d["evidence"][:6]}
                  for a, b, d in graph.edges(data=True)],
    }
    return GRAPH_HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


# ============================================================
# 7. INTERFACE
# ============================================================

art = "\n".join(line for line in ASCII_ART.splitlines() if line.strip())
portrait = f"<pre>{html.escape(art)}</pre>" if art else '<div style="font-size:56px">🕵️‍♂️</div>'
st.html(f'<div class="hero">{portrait}<h1>Poirot NER</h1><div dir="rtl">پرونده‌ای برای کشف نام‌ها و مکان‌ها</div></div>')
render_music()

try:
    with st.spinner("در حال بارگذاری مدل..."):
        tokenizer, session, id2label = load_model()
except Exception as exc:
    st.error(f"خطا در بارگذاری مدل: {exc}")
    st.stop()

st.session_state.setdefault("user_text", DEFAULT_TEXT)


def clear_case():
    st.session_state["user_text"] = ""
    st.session_state.pop("result", None)


st.markdown("#### ✍️ روایت خود را وارد کنید:")
user_text = st.text_area("متن", key="user_text", height=170, max_chars=MAX_CHARS,
                         label_visibility="collapsed")
col1, col2, _ = st.columns([1.5, 1, 3])
analyze = col1.button(ANALYZE_LABEL, type="primary", use_container_width=True)
col2.button("پاک کردن", on_click=clear_case, use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("لطفاً متنی برای بررسی وارد کنید.")
    else:
        loader = st.empty()
        loader.markdown(
            '<div class="overlay loading"><div class="window"><div class="lens">🧐🔎</div>'
            '<h2>موسیو پوآرو در حال واکاوی ماجراست!</h2>'
            '<p>سلول‌های خاکستری مشغول کارند...</p></div></div>', unsafe_allow_html=True)
        started = time.time()
        try:
            entities = predict_entities(normalize_chars(user_text), tokenizer, session, id2label)
            st.session_state["result"] = (user_text, entities)
            time.sleep(max(0, MIN_LOADER_SECONDS - (time.time() - started)))
        finally:
            loader.empty()

if "result" in st.session_state:
    text, entities = st.session_state["result"]
    if not entities:
        st.info("هیچ شخص یا مکانی در این روایت پیدا نشد.")
        st.stop()

    graph = build_graph(text, entities)
    nodes_df = analyze_nodes(graph)

    st.markdown("### 🕵️‍♂️ نتایج واکاوی")
    metrics = st.columns(4)
    metrics[0].metric("اشخاص", sum(d["type"] == "PER" for _, d in graph.nodes(data=True)))
    metrics[1].metric("مکان‌ها", sum(d["type"] == "LOC" for _, d in graph.nodes(data=True)))
    metrics[2].metric("ارتباطات", graph.number_of_edges())
    metrics[3].metric("چهره کلیدی", nodes_df.iloc[0]["نام"])

    pieces, cursor = [], 0
    for item in entities:
        color = LABEL_COLORS[item["type"]]
        pieces.append(html.escape(text[cursor:item["start"]]))
        pieces.append(f'<span class="entity-tag" style="color:{color};border-color:{color}" '
                      f'title="{html.escape(item["entity"])}">{html.escape(text[item["start"]:item["end"]])}'
                      f' <sup>{LABEL_NAMES_FA[item["type"]]}</sup></span>')
        cursor = item["end"]
    pieces.append(html.escape(text[cursor:]))

    tab_graph, tab_text, tab_nodes, tab_edges = st.tabs(
        ["🕸️ گراف روابط", "📜 متن", "👥 موجودیت‌ها", "🔗 روابط و شواهد"])

    with tab_graph:
        st.caption("گره‌ها را بکشید؛ روی گره یا خط کلیک کنید تا شواهد دیده شود. "
                   "نوع رابطه بر اساس کلیدواژه‌های جمله حدس زده می‌شود.")
        render_frame(graph_html(graph), 660)
    with tab_text:
        st.html(f'<div class="result-panel">{"".join(pieces)}</div>')
    with tab_nodes:
        st.dataframe(nodes_df, hide_index=True, use_container_width=True)
        st.download_button("دانلود موجودیت‌ها (CSV)", nodes_df.to_csv(index=False).encode("utf-8-sig"),
                           "entities.csv", "text/csv")
    with tab_edges:
        edges_df = edge_table(graph)
        if edges_df.empty:
            st.info("دو موجودیت در یک جمله کنار هم نیامده‌اند.")
        else:
            st.dataframe(edges_df, hide_index=True, use_container_width=True)
            st.download_button("دانلود روابط (CSV)", edges_df.to_csv(index=False).encode("utf-8-sig"),
                               "relations.csv", "text/csv")
