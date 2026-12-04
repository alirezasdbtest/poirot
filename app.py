import os
import re
import json
import html
import time
import base64
import threading
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import networkx as nx

import onnxruntime as ort
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Poirot | Persian NER",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent


def find_audio_file():
    for folder in (BASE_DIR / "assets", BASE_DIR):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() == ".mp3":
                    return path
    return None


AUDIO_PATH = find_audio_file()

HF_REPO_ID = os.getenv("HF_REPO_ID", "alireza380/poirot-persian-ner")
HF_REVISION = os.getenv("HF_REVISION", "main")
MODEL_FILENAME = "model_int8.onnx"

MAX_LENGTH = 512
CHUNK_TOKEN_LIMIT = 440
CHUNK_OVERLAP = 32
MAX_CHARS = 20000

CPU_THREADS = min(os.cpu_count() or 2, 4)

LABEL_COLORS = {
    "PER": "#3976C6",
    "LOC": "#26966D",
}

LABEL_NAMES_FA = {
    "PER": "شخص",
    "LOC": "مکان",
}

# نگاشت جهت یکسان‌سازی اسامی مترادف (Alias Resolution)
ALIAS_MAP = {
    "هرکول پوارو": "هرکول پوآرو",
    "پوارو": "هرکول پوآرو",
    "آقای پوارو": "هرکول پوآرو",
    "اقای پوارو": "هرکول پوآرو",
    "پوآرو": "هرکول پوآرو",
    "آقای پوآرو": "هرکول پوآرو",
    "اقای پوآرو": "هرکول پوآرو",
    "موسیو پوآرو": "هرکول پوآرو",
    "موسیو پوارو": "هرکول پوآرو",
    "کاپیتان هستینگز": "هستینگز",
    "ارتر هستینگز": "هستینگز",
    "آرتور هستینگز": "هستینگز",
}


# ============================================================
# 2. CUSTOM CSS & LOADER HTML
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

    :root {
        --cream: #FFFDF5;
        --gold: #C49A45;
        --navy: #25334A;
        --text: #303746;
    }

    html, body, [class*="css"] {
        font-family: 'Vazirmatn', Tahoma, sans-serif !important;
    }

    .stApp {
        background: radial-gradient(circle at 8% 8%, #F7EACB 0, transparent 27%),
                    radial-gradient(circle at 92% 18%, #F8EFD9 0, transparent 25%),
                    linear-gradient(135deg, #FFFDF7, #FFF9EC 55%, #FFFDF7);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #FFF9EB; }

    .hero {
        position: relative;
        padding: 22px 24px 24px;
        margin-bottom: 22px;
        border: 1px solid #E8D9B9;
        border-radius: 24px;
        background: linear-gradient(110deg, rgba(255,255,255,.92), rgba(255,249,232,.88));
        box-shadow: 0 10px 35px rgba(104, 79, 32, .07);
        text-align: center;
    }

    .hero-title {
        color: #26354D;
        font-size: clamp(2rem, 5vw, 3.2rem);
        font-weight: 800;
        margin: 0;
    }

    .ascii-portrait {
        font-family: 'Courier New', Courier, monospace !important;
        font-size: 10px;
        line-height: 1.0;
        color: #9A835B;
        white-space: pre;
        display: inline-block;
    }

    .stTextArea textarea {
        direction: rtl !important;
        text-align: right !important;
        font-size: 16px !important;
        background: #FFFEFA !important;
        border: 1px solid #E4D9C5 !important;
        border-radius: 14px !important;
    }

    .stButton > button {
        border: 1px solid #C59A48 !important;
        background: linear-gradient(135deg, #F5D991, #E7C273) !important;
        color: #283449 !important;
        border-radius: 13px !important;
        font-weight: 700 !important;
        min-height: 44px;
    }

    .result-panel {
        background: rgba(255,255,255,.85);
        border: 1px solid #E9DFC9;
        border-radius: 18px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .result-text {
        direction: rtl;
        text-align: right;
        font-size: 17px;
        line-height: 2.6;
        color: #303746;
        white-space: pre-wrap;
    }

    .entity-tag {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 8px;
        font-weight: 700;
        margin: 1px 2px;
        border: 1px solid;
    }

    /* FULLSCREEN LOADER */
    .poirot-loader-overlay {
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(255, 253, 245, 0.96);
        backdrop-filter: blur(6px);
        z-index: 999999;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
    }

    .poirot-loader-title {
        color: #C49A45;
        font-size: 2rem;
        font-weight: 800;
        margin-top: 15px;
        animation: pulse 1.5s infinite;
    }

    @keyframes pulse {
        0% { opacity: 0.5; }
        50% { opacity: 1; }
        100% { opacity: 0.5; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. HEADER
# ============================================================

def render_header():
    ascii_art = """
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
    ascii_art = "\n".join(line for line in ascii_art.splitlines() if line.strip())
    return f"""<div class="hero"><pre class="ascii-portrait">{ascii_art}</pre><h1 class="hero-title">Poirot NER</h1><div>پرونده‌ای برای کشف نام‌ها و مکان‌ها</div></div>"""


st.html(render_header())


# ============================================================
# 4. MUSIC PLAYER (Default Off)
# ============================================================

MUSIC_COMPONENT_TEMPLATE = """
<script>
(function () {
    const P = window.parent;
    const D = P.document;

    const AUDIO_ID = "poirot-bgm";
    const BTN_ID = "poirot-music-btn";

    if (D.getElementById(AUDIO_ID) && D.getElementById(BTN_ID)) return;

    const B64 = "__AUDIO_B64__";
    const bin = atob(B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const url = P.URL.createObjectURL(new P.Blob([bytes], { type: "audio/mpeg" }));

    const audio = D.createElement("audio");
    audio.id = AUDIO_ID;
    audio.src = url;
    audio.loop = true;
    audio.preload = "auto";
    audio.volume = 0.5;
    D.body.appendChild(audio);

    const btn = D.createElement("button");
    btn.id = BTN_ID;
    btn.type = "button";
    btn.style.cssText = "position:fixed;top:14px;left:14px;width:44px;height:44px;border-radius:50%;border:1px solid #C59A48;background:#F5D991;cursor:pointer;z-index:99999;";
    btn.innerHTML = "🎵";
    D.body.appendChild(btn);

    btn.addEventListener("click", function () {
        if (audio.paused) {
            audio.play();
            btn.style.background = "#E7C273";
        } else {
            audio.pause();
            btn.style.background = "#F5D991";
        }
    });
})();
</script>
"""


@st.cache_resource(show_spinner=False)
def load_audio_base64():
    return base64.b64encode(AUDIO_PATH.read_bytes()).decode("ascii")


def render_music_button():
    if AUDIO_PATH and AUDIO_PATH.exists():
        try:
            component_html = MUSIC_COMPONENT_TEMPLATE.replace("__AUDIO_B64__", load_audio_base64())
            components.html(component_html, height=0)
        except Exception:
            pass


render_music_button()


# ============================================================
# 5. MODEL LOADING & INFERENCE HELPERS
# ============================================================

def clean_persian_text(text):
    text = re.sub(r'[\u200c\u200d]', ' ', text)
    return text


def normalize_label(label):
    label = str(label).upper()
    if label.endswith("-PER"): return "PER"
    if label.endswith("-LOC"): return "LOC"
    return "O"


def canonicalize_name(name, entity_type):
    if entity_type == "PER":
        cleaned = name.strip()
        return ALIAS_MAP.get(cleaned, cleaned)
    return name.strip()


def sentence_spans(text):
    spans = []
    start = 0
    for match in re.finditer(r"[.!?؟؛\n]+", text):
        end = match.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def split_long_span(text, start, end, tokenizer):
    segment = text[start:end]
    encoded = tokenizer(segment, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offsets = encoded["offset_mapping"]
    if len(offsets) <= CHUNK_TOKEN_LIMIT:
        return [(start, end)]

    chunks = []
    step = CHUNK_TOKEN_LIMIT - CHUNK_OVERLAP
    token_start = 0
    token_count = len(offsets)

    while token_start < token_count:
        token_end = min(token_start + CHUNK_TOKEN_LIMIT, token_count)
        char_start = offsets[token_start][0]
        char_end = offsets[token_end - 1][1]
        chunks.append((start + char_start, start + char_end))
        if token_end >= token_count:
            break
        token_start += step
    return chunks


def prepare_onnx_inputs(encoded, input_names):
    onnx_inputs = {}
    for name in input_names:
        if name in encoded:
            value = encoded[name]
        elif name == "token_type_ids":
            value = np.zeros_like(encoded["input_ids"])
        else:
            raise ValueError(f"ورودی مورد نیاز مدل یافت نشد: {name}")
        onnx_inputs[name] = np.asarray(value, dtype=np.int64)
    return onnx_inputs


@st.cache_resource(show_spinner=False)
def load_model():
    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        revision=HF_REVISION,
        token=os.getenv("HF_TOKEN"),
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", MODEL_FILENAME, "vocab.txt"],
    )
    model_dir = Path(local_dir)
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    id2label = {int(k): v for k, v in config["id2label"].items()}
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True, local_files_only=True)

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    session = ort.InferenceSession(str(model_dir / MODEL_FILENAME), sess_options=options, providers=["CPUExecutionProvider"])

    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
    return tokenizer, session, id2label, input_names, output_names, config


def decode_chunk(text, absolute_start, tokenizer, session, id2label, input_names, output_names):
    encoded = tokenizer(text, return_tensors="np", return_offsets_mapping=True, truncation=True, max_length=MAX_LENGTH)
    offsets = encoded["offset_mapping"][0].tolist()
    model_inputs = {k: v for k, v in encoded.items() if k != "offset_mapping"}
    onnx_inputs = prepare_onnx_inputs(model_inputs, input_names)

    outputs = session.run(output_names, onnx_inputs)
    logits = outputs[0][0]
    predictions = np.argmax(logits, axis=-1).tolist()

    found = []
    current = None

    def close_current():
        nonlocal current
        if current is None:
            return
        raw_text = text[current["start"]:current["end"]].strip()
        if raw_text:
            canonical_name = canonicalize_name(raw_text, current["type"])
            found.append({
                "entity": canonical_name,
                "raw_entity": raw_text,
                "type": current["type"],
                "start": absolute_start + current["start"],
                "end": absolute_start + current["end"],
            })
        current = None

    for pred_id, (token_start, token_end) in zip(predictions, offsets):
        if token_start == token_end: continue
        raw_label = str(id2label.get(int(pred_id), "O"))
        entity_type = normalize_label(raw_label)

        if entity_type == "O":
            close_current()
            continue

        prefix = raw_label.split("-", 1)[0].upper() if "-" in raw_label else "B"
        if prefix == "B" or current is None or current["type"] != entity_type:
            close_current()
            current = {"type": entity_type, "start": token_start, "end": token_end}
        else:
            current["end"] = token_end

    close_current()
    return found


def predict_entities(text, tokenizer, session, id2label, input_names, output_names):
    all_entities = []
    spans = sentence_spans(text)
    chunks = []
    for start, end in spans:
        chunks.extend(split_long_span(text, start, end, tokenizer))

    for start, end in chunks:
        chunk = text[start:end]
        if chunk.strip():
            chunk_entities = decode_chunk(chunk, start, tokenizer, session, id2label, input_names, output_names)
            all_entities.extend(chunk_entities)

    unique = {}
    for item in all_entities:
        key = (item["start"], item["end"], item["type"])
        unique[key] = item
    return sorted(unique.values(), key=lambda x: (x["start"], x["end"]))


# ============================================================
# 6. GRAPH & VISUALIZATION (Enhanced Relations)
# ============================================================

def build_advanced_cooccurrence_graph(text, entities):
    sentences = sentence_spans(text)
    graph = nx.Graph()

    # استخراج همه موجودیت‌ها و افزودن گره‌ها
    for ent in entities:
        graph.add_node(ent["entity"], type=ent["type"])

    # بررسی ارتباطات درون هر جمله
    for s_start, s_end in sentences:
        in_sentence = [e["entity"] for e in entities if e["start"] >= s_start and e["end"] <= s_end]
        in_sentence = list(set(in_sentence))
        
        for a, b in combinations(in_sentence, 2):
            if graph.has_edge(a, b):
                graph[a][b]["weight"] += 1
            else:
                graph.add_edge(a, b, weight=1)

    return graph


def render_graph(graph):
    if len(graph.nodes) == 0:
        st.info("هیچ ارتباطی برای رسم گراف یافت نشد.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    pos = nx.spring_layout(graph, k=0.5, seed=42)

    weights = [graph[u][v].get("weight", 1) * 2 for u, v in graph.edges()]
    node_colors = ["#3976C6" if graph.nodes[n].get("type") == "PER" else "#26966D" for n in graph.nodes()]

    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=1200, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(graph, pos, width=weights, edge_color="#C49A45", alpha=0.7, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=10, font_family="sans-serif", font_color="white", ax=ax)

    ax.axis("off")
    st.pyplot(fig)


# ============================================================
# 7. MAIN APP INTERFACE
# ============================================================

try:
    with st.spinner("در حال بارگذاری مدل..."):
        tokenizer, session, id2label, input_names, output_names, model_config = load_model()
except Exception as exc:
    st.error(f"خطا در بارگذاری مدل: {exc}")
    st.stop()


# مدیریت مقادیر ورودی جهت جلوگیری از Streamlit State Error
if "input_text" not in st.session_state:
    st.session_state["input_text"] = "هرکول پوآرو به همراه کاپیتان هستینگز به لندن سفر کرد. پوآرو در هتل کارلتون اقامت داشت."

st.markdown('<div class="section-heading">✍️ روایت خود را وارد کنید:</div>', unsafe_allow_html=True)

user_text = st.text_area(
    "متن",
    value=st.session_state["input_text"],
    height=150,
    label_visibility="collapsed",
    max_chars=MAX_CHARS,
)

col1, col2, col3 = st.columns([1.5, 1, 3])

with col1:
    analyze = st.button("🔍 بررسی پرونده جنایی", type="primary", use_container_width=True)

with col2:
    if st.button("پاک کردن", use_container_width=True):
        st.session_state["input_text"] = ""
        st.rerun()

# ============================================================
# 8. EXECUTION & DISPLAY
# ============================================================

if analyze:
    if not user_text.strip():
        st.warning("لطفاً متنی برای بررسی وارد کنید.")
    else:
        # نمایش پوآرو در حال واکاوی (Overlay Loader)
        loader_placeholder = st.empty()
        loader_placeholder.markdown(
            """
            <div class="poirot-loader-overlay">
                <div style="font-size: 60px;">🧐🔎</div>
                <div class="poirot-loader-title">پوآرو در حال واکاوی روایت است...</div>
                <p style="color: #7D7B72; margin-top: 10px;">سلول‌های خاکستری مغز در حال پردازش اطلاعات هستند</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        time.sleep(2.5)  # ایجاد وقفه کوتاه جهت نمایش کامل پنجره پردازش

        # اجرای تحلیل
        cleaned_text = clean_persian_text(user_text)
        entities = predict_entities(cleaned_text, tokenizer, session, id2label, input_names, output_names)

        # پاک کردن پوآرو پس از اتمام واکاوی
        loader_placeholder.empty()

        # نمایش نتایج
        st.markdown("### 🕵️‍♂️ نتایج واکاوی موجودیت‌ها")
        
        # ۱. متن برجسته‌شده
        pieces = []
        cursor = 0
        for item in entities:
            start, end = item["start"], item["end"]
            pieces.append(html.escape(user_text[cursor:start]))
            color = LABEL_COLORS.get(item["type"], "#C49A45")
            pieces.append(f'<span class="entity-tag" style="color:{color};border-color:{color};">{html.escape(item["entity"])}<sup>{item["type"]}</sup></span>')
            cursor = end
        pieces.append(html.escape(user_text[cursor:]))
        
        st.markdown(f'<div class="result-panel"><div class="result-text">{"".join(pieces)}</div></div>', unsafe_allow_html=True)

        # ۲. جدول اسامی و گراف روابط
        st.markdown("### 🕸️ گراف روابط و شبکه‌سازی موجودیت‌ها")
        graph = build_advanced_cooccurrence_graph(user_text, entities)
        render_graph(graph)
