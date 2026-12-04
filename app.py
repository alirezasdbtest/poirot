import os
import re
import json
import html
import time
import base64
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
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
    # اولین فایل mp3 را در پوشه assets یا کنار برنامه پیدا می‌کند
    for folder in (BASE_DIR / "assets", BASE_DIR):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() == ".mp3":
                    return path
    return None


AUDIO_PATH = find_audio_file()

HF_REPO_ID = os.getenv(
    "HF_REPO_ID",
    "alireza380/poirot-persian-ner",
)

HF_REVISION = os.getenv("HF_REVISION", "main")
MODEL_FILENAME = "model_int8.onnx"

MAX_LENGTH = 512
CHUNK_TOKEN_LIMIT = 440
CHUNK_OVERLAP = 32

CPU_THREADS = min(os.cpu_count() or 2, 4)

LABEL_COLORS = {
    "PER": "#3976C6",
    "LOC": "#26966D",
}

LABEL_NAMES_FA = {
    "PER": "شخص",
    "LOC": "مکان",
}


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

    :root {
        --cream: #FFFDF5;
        --cream2: #FFF8E8;
        --gold: #C49A45;
        --gold-light: #E7C77E;
        --navy: #25334A;
        --text: #303746;
        --muted: #7D7B72;
        --border: #E9DFC9;
        --white: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: 'Vazirmatn', Tahoma, sans-serif !important;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 8%, #F7EACB 0, transparent 27%),
            radial-gradient(circle at 92% 18%, #F8EFD9 0, transparent 25%),
            linear-gradient(135deg, #FFFDF7, #FFF9EC 55%, #FFFDF7);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #FFF9EB;
    }

    .block-container {
        max-width: 1280px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, p, label, span, div {
        font-family: 'Vazirmatn', Tahoma, sans-serif;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 22px 24px 24px;
        margin-bottom: 22px;
        border: 1px solid #E8D9B9;
        border-radius: 24px;
        background:
            linear-gradient(110deg,
                rgba(255,255,255,.92),
                rgba(255,249,232,.88));
        box-shadow: 0 10px 35px rgba(104, 79, 32, .07);
        text-align: center;
        display: flex;
        flex-direction: column;
        align-items: center;
    }

    .hero-title {
        color: #26354D;
        font-size: clamp(2rem, 5vw, 3.2rem);
        font-weight: 800;
        letter-spacing: -1px;
        margin: 0;
    }

    .hero-subtitle {
        color: #8A6B32;
        font-size: 1.05rem;
        font-weight: 500;
        margin-top: 4px;
    }

    .hero-decoration {
        position: relative;
        margin: 0 auto 10px auto;
        width: 100%;
        display: flex;
        justify-content: center;
        pointer-events: none;
    }

    /* استایل اختصاصی برای هنر اسکی */
    .ascii-portrait {
        font-family: 'Courier New', Courier, monospace !important;
        font-size: 10px;
        line-height: 1.0;
        color: #9A835B;
        background: transparent;
        border: none;
        padding: 0;
        margin: 0 auto;
        text-align: left;
        white-space: pre;
        display: inline-block;
    }

    .hero-bottom {
        width: 140px;
        height: 2px;
        background: linear-gradient(90deg, transparent, #C49A45, transparent);
        margin: 14px auto 0;
    }

    .section-heading {
        color: #29364B;
        font-size: 1.12rem;
        font-weight: 700;
        text-align: right;
        margin: 8px 0 12px;
    }

    .stTextArea textarea {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Vazirmatn', Tahoma, sans-serif !important;
        font-size: 16px !important;
        line-height: 2 !important;
        background: #FFFEFA !important;
        border: 1px solid #E4D9C5 !important;
        border-radius: 14px !important;
        color: #303746 !important;
    }

    .stTextArea textarea:focus {
        border-color: #C9A35B !important;
        box-shadow: 0 0 0 2px rgba(201,163,91,.12) !important;
    }

    .stButton > button {
        border: 1px solid #C59A48 !important;
        background: linear-gradient(135deg, #F5D991, #E7C273) !important;
        color: #283449 !important;
        border-radius: 13px !important;
        font-family: 'Vazirmatn', Tahoma, sans-serif !important;
        font-weight: 700 !important;
        min-height: 44px;
        transition: .2s ease;
    }

    .stButton > button:hover {
        border-color: #B88B38 !important;
        transform: translateY(-1px);
        box-shadow: 0 5px 15px rgba(168,127,49,.16);
    }

    .result-panel {
        background: rgba(255,255,255,.85);
        border: 1px solid #E9DFC9;
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 5px 18px rgba(90,70,30,.045);
        margin-bottom: 14px;
    }

    .result-text {
        direction: rtl;
        text-align: right;
        font-family: 'Vazirmatn', Tahoma, sans-serif;
        font-size: 17px;
        line-height: 2.6;
        color: #303746;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }

    .entity-tag {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 8px;
        font-weight: 700;
        margin: 1px 2px;
        border: 1px solid;
    }

    .metric-card {
        background: rgba(255,255,255,.86);
        border: 1px solid #E9DFC9;
        border-radius: 16px;
        padding: 14px 8px;
        text-align: center;
        box-shadow: 0 4px 14px rgba(90,70,30,.04);
    }

    .metric-label {
        color: #81765F;
        font-size: .88rem;
    }

    .metric-value {
        color: #26354D;
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 4px;
        direction: ltr;
    }

    .footer {
        color: #97876A;
        text-align: center;
        font-size: .82rem;
        padding: 22px 0 4px;
        direction: ltr;
    }

    [data-testid="stExpander"] {
        border: 1px solid #E9DFC9 !important;
        border-radius: 14px !important;
        background: rgba(255,255,255,.65) !important;
    }

    [data-testid="stDataFrame"] {
        direction: rtl;
    }
    
    /* Full screen loader */
    .full-screen-loader {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        background: rgba(255, 253, 245, 0.98);
        z-index: 9999999;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        backdrop-filter: blur(5px);
    }
    
    .full-screen-loader h1 {
        color: #C49A45;
        font-family: 'Vazirmatn', Tahoma, sans-serif;
        font-size: 2.5rem;
        direction: rtl;
        margin-bottom: 10px;
        animation: pulse 1.5s infinite;
    }
    
    .full-screen-loader p {
        color: #283449;
        font-family: 'Vazirmatn', Tahoma, sans-serif;
        font-size: 1.2rem;
        direction: rtl;
    }

    @keyframes pulse {
        0% { opacity: 0.6; }
        50% { opacity: 1; }
        100% { opacity: 0.6; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. HEADER / ASCII PORTRAIT
# ============================================================

def render_header():
    # استفاده از هنر اسکی ارسال شده توسط کاربر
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

    # حذف همه خطوط خالی (از جمله خط آخر که فقط فاصله دارد)
    ascii_art = "\n".join(line for line in ascii_art.splitlines() if line.strip())

    markup = f"""<div class="hero"><div class="hero-decoration"><pre class="ascii-portrait">{ascii_art}</pre></div><h1 class="hero-title">Poirot NER</h1><div class="hero-subtitle">پرونده‌ای برای کشف نام‌ها و مکان‌ها</div><div class="hero-bottom"></div></div>"""
    
    return markup


# st.html متن را از پردازشگر Markdown عبور نمی‌دهد
st.html(render_header())


# ============================================================
# 4. MUSIC
# ============================================================

MUSIC_COMPONENT_TEMPLATE = """
<script>
(function () {
    const P = window.parent;
    const D = P.document;

    const AUDIO_ID = "poirot-bgm";
    const BTN_ID = "poirot-music-btn";
    const STYLE_ID = "poirot-music-style";

    if (D.getElementById(AUDIO_ID) && D.getElementById(BTN_ID)) {
        return;
    }

    const B64 = "__AUDIO_B64__";

    if (!D.getElementById(STYLE_ID)) {
        const style = D.createElement("style");
        style.id = STYLE_ID;
        style.textContent = `
            #poirot-music-btn {
                position: fixed;
                top: 14px;
                left: 14px;
                width: 46px;
                height: 46px;
                border-radius: 50%;
                border: 1.5px solid #C59A48;
                background: linear-gradient(135deg, #F5D991, #E7C273);
                color: #283449;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 0;
                cursor: pointer;
                z-index: 2147483000;
                box-shadow: 0 6px 18px rgba(168,127,49,.28);
                transition: transform .2s ease, box-shadow .2s ease, opacity .2s ease;
                outline: none;
            }
            #poirot-music-btn:hover {
                transform: scale(1.07);
                box-shadow: 0 8px 22px rgba(168,127,49,.38);
            }
            #poirot-music-btn:active {
                transform: scale(.96);
            }
            #poirot-music-btn svg {
                width: 22px;
                height: 22px;
            }
            #poirot-music-btn.is-off {
                opacity: .72;
                background: linear-gradient(135deg, #F3EBD9, #E6DCC3);
            }
            #poirot-music-btn.is-on::after {
                content: "";
                position: absolute;
                inset: -2px;
                border-radius: 50%;
                border: 2px solid rgba(197,154,72,.55);
                animation: poirotPulse 2.2s ease-out infinite;
                pointer-events: none;
            }
            @keyframes poirotPulse {
                0%   { transform: scale(1);    opacity: .9; }
                100% { transform: scale(1.55); opacity: 0;  }
            }
        `;
        D.head.appendChild(style);
    }

    const bin = atob(B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
    }
    const url = P.URL.createObjectURL(new P.Blob([bytes], { type: "audio/mpeg" }));

    const audio = D.createElement("audio");
    audio.id = AUDIO_ID;
    audio.src = url;
    audio.loop = true;
    audio.preload = "auto";
    audio.volume = 0.6;
    D.body.appendChild(audio);

    const ICON_ON = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" fill="currentColor"/>
            <path d="M15.5 8.5a5 5 0 0 1 0 7"/>
            <path d="M19 5a10 10 0 0 1 0 14"/>
        </svg>`;
    const ICON_OFF = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" fill="currentColor"/>
            <line x1="22" y1="9" x2="16" y2="15"/>
            <line x1="16" y1="9" x2="22" y2="15"/>
        </svg>`;

    const btn = D.createElement("button");
    btn.id = BTN_ID;
    btn.type = "button";
    D.body.appendChild(btn);

    function refresh() {
        if (audio.paused) {
            btn.innerHTML = ICON_OFF;
            btn.className = "is-off";
            btn.title = "پخش موسیقی";
            btn.setAttribute("aria-label", "پخش موسیقی");
        } else {
            btn.innerHTML = ICON_ON;
            btn.className = "is-on";
            btn.title = "قطع موسیقی";
            btn.setAttribute("aria-label", "قطع موسیقی");
        }
    }

    audio.addEventListener("play", refresh);
    audio.addEventListener("pause", refresh);
    refresh();

    let userPaused = false;

    btn.addEventListener("click", function () {
        if (!audio.paused) {
            userPaused = true;
            audio.pause();
        } else {
            userPaused = false;
            audio.play().catch(function () {});
        }
    });

    function tryPlay() {
        return audio.play();
    }

    tryPlay().catch(function () {
        const events = ["pointerdown", "keydown", "touchstart"];

        function unlock(ev) {
            if (btn.contains(ev.target)) {
                return;
            }
            if (userPaused) {
                return;
            }
            tryPlay().then(function () {
                events.forEach(function (name) {
                    D.removeEventListener(name, unlock, true);
                });
            }).catch(function () {});
        }

        events.forEach(function (name) {
            D.addEventListener(name, unlock, true);
        });
    });
})();
</script>
"""


def show_html(markup, height):
    # st.components.v1.html در نسخه‌های جدید منسوخ شده است
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        components.html(markup, height=height)


@st.cache_resource(show_spinner=False)
def load_audio_base64():
    return base64.b64encode(AUDIO_PATH.read_bytes()).decode("ascii")


def render_music_button():
    if AUDIO_PATH is None:
        st.warning(f"فایل موسیقی پیدا نشد. یک فایل mp3 در این پوشه قرار دهید: {BASE_DIR / 'assets'}")
        return

    try:
        component_html = MUSIC_COMPONENT_TEMPLATE.replace(
            "__AUDIO_B64__",
            load_audio_base64(),
        )
        show_html(component_html, 1)
    except Exception as exc:
        st.warning(f"بارگذاری موسیقی ناموفق بود: {exc}")


render_music_button()


# ============================================================
# 5. PERSIAN TEXT HELPERS
# ============================================================

def normalize_label(label):
    label = str(label).upper()
    if label.endswith("-PER"):
        return "PER"
    if label.endswith("-LOC"):
        return "LOC"
    return "O"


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
    encoded = tokenizer(
        segment,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = encoded["offset_mapping"]
    token_count = len(offsets)

    if token_count <= CHUNK_TOKEN_LIMIT:
        return [(start, end)]

    chunks = []
    step = CHUNK_TOKEN_LIMIT - CHUNK_OVERLAP
    token_start = 0

    while token_start < token_count:
        token_end = min(token_start + CHUNK_TOKEN_LIMIT, token_count)
        char_start = offsets[token_start][0]
        char_end = offsets[token_end - 1][1]

        if char_end <= char_start:
            raise RuntimeError("تقسیم متن به قطعه‌های معتبر امکان‌پذیر نیست.")

        chunks.append((start + char_start, start + char_end))

        if token_end >= token_count:
            break

        token_start += step

    return chunks


# ============================================================
# 6. MODEL DOWNLOAD AND LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        MODEL_FILENAME,
    ]
    optional_files = [
        "special_tokens_map.json",
        "vocab.txt",
    ]

    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        revision=HF_REVISION,
        token=os.getenv("HF_TOKEN") or None,
        allow_patterns=required_files + optional_files,
    )

    model_dir = Path(local_dir)
    config_path = model_dir / "config.json"
    model_path = model_dir / MODEL_FILENAME

    if not config_path.exists():
        raise FileNotFoundError("config.json در مخزن Hugging Face پیدا نشد.")
    if not model_path.exists():
        raise FileNotFoundError(f"{MODEL_FILENAME} در مخزن پیدا نشد.")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if "id2label" not in config:
        raise ValueError("id2label در config.json وجود ندارد.")

    id2label = {int(key): value for key, value in config["id2label"].items()}
    if not id2label:
        raise ValueError("فهرست برچسب‌های مدل خالی است.")

    if "num_labels" in config:
        if len(id2label) != int(config["num_labels"]):
            raise ValueError("تعداد id2label با num_labels مطابقت ندارد.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("مدل به Fast Tokenizer نیاز دارد.")

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    if "CPUExecutionProvider" not in session.get_providers():
        raise RuntimeError("اجرای ONNX روی CPU امکان‌پذیر نیست.")

    model_inputs = session.get_inputs()
    input_names = [item.name for item in model_inputs]
    output_names = [item.name for item in session.get_outputs()]

    if "input_ids" not in input_names:
        raise RuntimeError("input_ids در ورودی مدل وجود ندارد.")
    if "attention_mask" not in input_names:
        raise RuntimeError("attention_mask در ورودی مدل وجود ندارد.")
    if not output_names:
        raise RuntimeError("مدل ONNX خروجی ندارد.")

    for item in model_inputs:
        if item.type != "tensor(int64)":
            raise RuntimeError(f"نوع ورودی غیرمنتظره برای {item.name}: {item.type}")

    return tokenizer, session, id2label, input_names, output_names, config


# ============================================================
# 7. ONNX INPUT PREPARATION
# ============================================================

def prepare_onnx_inputs(encoded, input_names):
    onnx_inputs = {}
    for name in input_names:
        if name in encoded:
            value = encoded[name]
        elif name == "token_type_ids":
            value = np.zeros_like(encoded["input_ids"])
        else:
            raise ValueError(f"ورودی موردنیاز مدل موجود نیست: {name}")
        onnx_inputs[name] = np.asarray(value, dtype=np.int64)
    return onnx_inputs


# ============================================================
# 8. ENTITY DECODING
# ============================================================

def decode_chunk(text, absolute_start, tokenizer, session, id2label, input_names, output_names):
    encoded = tokenizer(
        text,
        return_tensors="np",
        return_offsets_mapping=True,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    offsets = encoded["offset_mapping"][0].tolist()
    model_inputs = {k: v for k, v in encoded.items() if k != "offset_mapping"}
    onnx_inputs = prepare_onnx_inputs(model_inputs, input_names)

    outputs = session.run(output_names, onnx_inputs)
    output_index = output_names.index("logits") if "logits" in output_names else 0
    logits = outputs[output_index]

    if logits.ndim != 3:
        raise RuntimeError(f"شکل خروجی مدل غیرمنتظره است: {logits.shape}")

    logits = logits[0]
    predictions = np.argmax(logits, axis=-1).tolist()

    if len(predictions) != len(offsets):
        raise RuntimeError("تعداد پیش‌بینی‌ها با تعداد توکن‌ها مطابقت ندارد.")

    found = []
    current = None

    def close_current():
        nonlocal current
        if current is None:
            return
        raw_text = text[current["start"]:current["end"]]
        value = raw_text.strip()
        if value:
            leading = len(raw_text) - len(raw_text.lstrip())
            trailing = len(raw_text.rstrip())
            final_start = current["start"] + leading
            final_end = current["start"] + trailing
            found.append({
                "entity": text[final_start:final_end],
                "type": current["type"],
                "start": absolute_start + final_start,
                "end": absolute_start + final_end,
            })
        current = None

    for pred_id, (token_start, token_end) in zip(predictions, offsets):
        if token_start == token_end:
            continue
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


# ============================================================
# 9. FULL TEXT INFERENCE
# ============================================================

def predict_entities(text, tokenizer, session, id2label, input_names, output_names):
    all_entities = []
    spans = sentence_spans(text)
    chunks = []

    for start, end in spans:
        chunks.extend(split_long_span(text, start, end, tokenizer))

    for start, end in chunks:
        chunk = text[start:end]
        if not chunk.strip():
            continue

        token_count = len(tokenizer(chunk, add_special_tokens=True, truncation=False)["input_ids"])
        if token_count > MAX_LENGTH:
            raise ValueError("یک بخش از متن از ظرفیت مدل بیشتر است.")

        chunk_entities = decode_chunk(chunk, start, tokenizer, session, id2label, input_names, output_names)
        all_entities.extend(chunk_entities)

    unique = {}
    for item in all_entities:
        key = (item["start"], item["end"], item["type"])
        unique[key] = item

    return sorted(unique.values(), key=lambda x: (x["start"], x["end"]))


# ============================================================
# 10. HIGHLIGHTED TEXT
# ============================================================

def render_highlighted_text(text, entities):
    def esc(value):
        return html.escape(value).replace("\n", "&#10;")

    pieces = []
    cursor = 0

    for item in entities:
        start = item["start"]
        end = item["end"]
        if start < cursor or end > len(text):
            continue

        pieces.append(esc(text[cursor:start]))
        safe_entity = esc(text[start:end])
        color = LABEL_COLORS[item["type"]]
        label_fa = LABEL_NAMES_FA[item["type"]]

        pieces.append(
            f'<span class="entity-tag" '
            f'style="color:{color};background:{color}13;'
            f'border-color:{color}55;" '
            f'title="{label_fa}">'
            f'{safe_entity}'
            f'<sup style="font-size:10px;">{item["type"]}</sup>'
            f'</span>'
        )
        cursor = end

    pieces.append(esc(text[cursor:]))
    return '<div class="result-text" dir="rtl">' + "".join(pieces) + "</div>"


# ============================================================
# 11. ENTITY TABLE
# ============================================================

def create_entity_dataframe(entities):
    columns = ["موجودیت", "نوع", "تعداد", "شکل‌ها در متن", "اولین موقعیت"]
    if not entities:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame([
        {
            "موجودیت": item["name"],
            "نوع": f'{LABEL_NAMES_FA[item["type"]]} ({item["type"]})',
            "شکل": item["entity"],
            "شروع": item["start"],
        }
        for item in entities
    ])
    grouped = df.groupby(["موجودیت", "نوع"], as_index=False).agg(
        تعداد=("شکل", "count"),
        **{
            "شکل‌ها در متن": ("شکل", lambda s: "، ".join(dict.fromkeys(s))),
            "اولین موقعیت": ("شروع", "min"),
        },
    )
    return grouped.sort_values(["نوع", "تعداد"], ascending=[True, False])


# ============================================================
# 12. NAME UNIFICATION
# ============================================================

# عنوان‌هایی که حذفشان هویت شخص را تغییر نمی‌دهد.
# «آقای» و «خانم» عمداً حذف نمی‌شوند، چون ممکن است دو نفر متفاوت یکی شوند.
NEUTRAL_TITLES = {"موسیو", "مسیو", "کاپیتان", "سربازرس", "بازرس", "دکتر", "سرگرد", "سرهنگ"}


def clean_name(name):
    name = name.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    return " ".join(name.split())


def strip_titles(name):
    words = clean_name(name).split()
    while len(words) > 1 and words[0] in NEUTRAL_TITLES:
        words = words[1:]
    return " ".join(words)


def parse_aliases(raw):
    """هر خط: نام اصلی = نام دیگر، نام دیگر"""
    aliases = {}
    for line in raw.splitlines():
        if "=" not in line:
            continue
        main, others = line.split("=", 1)
        main = clean_name(main)
        if not main:
            continue
        aliases[main] = main
        for other in re.split(r"[،,]", others):
            if clean_name(other):
                aliases[clean_name(other)] = main
    return aliases


def unify_names(entities, aliases, auto_merge=True):
    """به هر موجودیت کلید name (نام یکسان‌شده) اضافه می‌کند."""
    full_names = {
        strip_titles(e["entity"])
        for e in entities
        if e["type"] == "PER" and " " in strip_titles(e["entity"])
    }
    result = []
    for item in entities:
        surface = clean_name(item["entity"])
        name = surface
        if item["type"] == "PER" and auto_merge:
            name = strip_titles(surface)
            if " " not in name:
                matches = [
                    full for full in full_names
                    if name in (full.split()[0], full.split()[-1])
                ]
                # فقط وقتی ادغام می‌کنیم که ابهامی وجود نداشته باشد
                if len(matches) == 1:
                    name = matches[0]
        # جدول دستی همیشه اولویت دارد
        name = aliases.get(surface) or aliases.get(strip_titles(surface)) or aliases.get(name) or name
        result.append({**item, "name": name})
    return result


# ============================================================
# 13. RELATION GRAPH
# ============================================================

CLUE_WORDS = [
    "برادر", "خواهر", "همسر", "شوهر", "پدر", "مادر", "پسر", "دختر", "نامزد",
    "دوست", "دشمن", "همکار", "دستیار", "وکیل", "خدمتکار", "وارث",
    "قاتل", "مقتول", "مظنون", "شاهد",
]
COMMUNITY_COLORS = ["#3976C6", "#B4574E", "#8A63B8", "#C4862B", "#2F8F9D", "#7A7F3A", "#B0538A", "#566273"]


def find_clues(quotes):
    found = []
    for word in CLUE_WORDS:
        pattern = rf"(?<!\w){word}(?:ش|اش|\u200cاش|ی|\u200cی)?(?!\w)"
        if any(re.search(pattern, q) for q in quotes):
            found.append(word)
    return found


def build_relation_graph(text, entities, window=3, include_locations=True):
    spans = sentence_spans(text)
    per_sentence = []
    graph = nx.Graph()

    for start, end in spans:
        keys = []
        for item in entities:
            if not (start <= item["start"] < end):
                continue
            if item["type"] == "LOC" and not include_locations:
                continue
            key = (item["type"], item["name"])
            if key not in graph:
                graph.add_node(key, label=item["name"], type=item["type"], count=0)
            graph.nodes[key]["count"] += 1
            if key not in keys:
                keys.append(key)
        per_sentence.append(keys)

    # هر جفت جمله فقط یک بار بررسی می‌شود؛ فاصله بیشتر یعنی وزن کمتر
    for i in range(len(spans)):
        for j in range(i, min(i + window, len(spans))):
            pairs = set()
            for a in per_sentence[i]:
                for b in per_sentence[j]:
                    if a == b or (a[0] == "LOC" and b[0] == "LOC"):
                        continue
                    pairs.add(tuple(sorted((a, b))))
            if not pairs:
                continue
            quote = " ".join(text[s:t].strip() for s, t in spans[i:j + 1])
            for a, b in sorted(pairs):
                if not graph.has_edge(a, b):
                    graph.add_edge(a, b, weight=0.0, evidence=[])
                graph[a][b]["weight"] += 1 / (1 + j - i)
                graph[a][b]["evidence"].append((j - i, i, quote))

    for a, b, data in graph.edges(data=True):
        # نزدیک‌ترین هم‌وقوعی‌ها اول نمایش داده می‌شوند
        data["evidence"] = list(dict.fromkeys(q for _, _, q in sorted(data["evidence"])))
        data["clues"] = find_clues(data["evidence"])

    return graph


def filter_graph(graph, min_weight, max_nodes=60):
    view = graph.copy()
    view.remove_edges_from([
        (a, b) for a, b, d in graph.edges(data=True) if d["weight"] < min_weight - 1e-9
    ])
    view.remove_nodes_from(list(nx.isolates(view)))
    if view.number_of_nodes() > max_nodes:
        top = sorted(view, key=lambda n: view.degree(n, weight="weight"), reverse=True)[:max_nodes]
        view = view.subgraph(top).copy()
        view.remove_nodes_from(list(nx.isolates(view)))
    return view


GRAPH_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8">
<style>
 body{margin:0;font-family:Vazirmatn,Tahoma,sans-serif;color:#303746;background:transparent}
 .wrap{display:flex;gap:12px;flex-wrap:wrap}
 .box{background:#FFFEFA;border:1px solid #E9DFC9;border-radius:16px;box-sizing:border-box}
 .graph{flex:3 1 460px;min-width:0}
 svg{width:100%;height:600px;display:block;touch-action:none;direction:ltr}
 .panel{flex:1 1 250px;height:602px;overflow:auto;padding:14px;font-size:14px;line-height:2}
 .node{cursor:grab} .edge{cursor:pointer}
 text{font-family:Vazirmatn,Tahoma,sans-serif;font-size:14px;font-weight:700;fill:#26354D;
      paint-order:stroke;stroke:#FFFEFA;stroke-width:4px;direction:rtl;pointer-events:none}
 .dim{opacity:.12}
 .item{cursor:pointer;border-bottom:1px solid #F0E8D6;padding:4px 0}
 .quote{background:#FFF8E8;border-radius:10px;padding:6px 10px;margin:8px 0}
 .clue{display:inline-block;background:#F5D991;border-radius:8px;padding:0 8px;margin:2px}
 mark{background:#F7E3AD;border-radius:4px}
 .muted{color:#7D7B72}
</style></head><body>
<div class="wrap">
 <div class="box graph"><svg id="svg" viewBox="0 0 900 600"></svg></div>
 <div class="box panel" id="panel"></div>
</div>
<script>
const data = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("svg"), panel = document.getElementById("panel");
function make(tag, attrs, parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);parent.appendChild(e);return e;}
function add(tag, text, cls){const e=document.createElement(tag);if(text)e.textContent=text;if(cls)e.className=cls;panel.appendChild(e);return e;}
const edgeLayer=make("g",{},svg), nodeLayer=make("g",{},svg);
const maxW=Math.max(...data.edges.map(e=>e.weight));

data.edges.forEach(e=>{
  const w=1.2+6*e.weight/maxW;
  e.g=make("g",{class:"edge"},edgeLayer);
  e.line=make("line",{stroke:e.clues.length?"#C49A45":"#9AA0AC","stroke-width":w,"stroke-opacity":.7},e.g);
  e.hit=make("line",{stroke:"transparent","stroke-width":Math.max(14,w)},e.g);
  e.g.addEventListener("click",ev=>{ev.stopPropagation();showEdge(e);});
});

data.nodes.forEach((n,i)=>{
  n.g=make("g",{class:"node"},nodeLayer);
  const r=n.r;
  if(n.type==="LOC") make("rect",{x:-r,y:-r,width:2*r,height:2*r,rx:5,fill:n.color,stroke:"#fff","stroke-width":2},n.g);
  else make("circle",{r:r,fill:n.color,stroke:"#fff","stroke-width":2},n.g);
  make("text",{y:r+18,"text-anchor":"middle"},n.g).textContent=n.label;
  let moved=false, start=null;
  n.g.addEventListener("pointerdown",ev=>{start=[ev.clientX,ev.clientY];moved=false;n.g.setPointerCapture(ev.pointerId);});
  n.g.addEventListener("pointermove",ev=>{
    if(!start)return;
    if(Math.hypot(ev.clientX-start[0],ev.clientY-start[1])>4)moved=true;
    if(!moved)return;
    const p=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
    n.x=p.x;n.y=p.y;draw();
  });
  n.g.addEventListener("pointerup",()=>{start=null;});
  n.g.addEventListener("click",ev=>{ev.stopPropagation();if(!moved)showNode(i);});
});

function draw(){
  data.nodes.forEach(n=>n.g.setAttribute("transform",`translate(${n.x},${n.y})`));
  data.edges.forEach(e=>{const a=data.nodes[e.a],b=data.nodes[e.b];
    [e.line,e.hit].forEach(l=>{l.setAttribute("x1",a.x);l.setAttribute("y1",a.y);l.setAttribute("x2",b.x);l.setAttribute("y2",b.y);});});
}
function focusOn(nodes, edges){
  data.nodes.forEach((n,i)=>n.g.classList.toggle("dim",!nodes.has(i)));
  data.edges.forEach(e=>e.g.classList.toggle("dim",!edges.has(e)));
}
function reset(){
  data.nodes.forEach(n=>n.g.classList.remove("dim"));data.edges.forEach(e=>e.g.classList.remove("dim"));
  panel.replaceChildren();
  add("b","راهنما");
  add("div","روی یک گره بزنید تا ارتباط‌هایش را ببینید.");
  add("div","روی یک خط بزنید تا جمله‌های شاهد را ببینید.");
  add("div","دایره: شخص، مربع: مکان. خط ضخیم‌تر: هم‌وقوعی قوی‌تر.");
  add("div","خط طلایی: در جمله‌های شاهد، واژه‌ای مانند «برادر» یا «مظنون» آمده است.");
}
function highlight(parent, text, names){
  const safe=names.map(s=>s.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")).sort((a,b)=>b.length-a.length);
  text.split(new RegExp("("+safe.join("|")+")")).forEach((part,i)=>{
    const el=document.createElement(i%2?"mark":"span");el.textContent=part;parent.appendChild(el);});
}
function showEdge(e){
  const a=data.nodes[e.a],b=data.nodes[e.b];
  focusOn(new Set([e.a,e.b]),new Set([e]));
  panel.replaceChildren();
  add("b",a.label+" ↔ "+b.label);
  add("div","وزن ارتباط: "+e.weight.toFixed(2),"muted");
  if(e.clues.length){const d=add("div","واژه‌های سرنخ: ");e.clues.forEach(c=>{const s=document.createElement("span");s.className="clue";s.textContent=c;d.appendChild(s);});
    add("div","این واژه‌ها لزوماً رابطه همین دو نفر را نشان نمی‌دهند.","muted");}
  e.evidence.forEach(q=>highlight(add("div","","quote"),q,a.forms.concat(b.forms)));
}
function showNode(i){
  const links=data.edges.filter(e=>e.a===i||e.b===i).sort((x,y)=>y.weight-x.weight);
  focusOn(new Set([i,...links.flatMap(e=>[e.a,e.b])]),new Set(links));
  panel.replaceChildren();
  add("b",data.nodes[i].label);
  add("div","تعداد اشاره: "+data.nodes[i].count,"muted");
  links.forEach(e=>{const o=data.nodes[e.a===i?e.b:e.a];
    add("div",o.label+" — وزن "+e.weight.toFixed(2)+(e.clues.length?" ("+e.clues.join("، ")+")":""),"item")
      .addEventListener("click",()=>showEdge(e));});
}
svg.addEventListener("click",reset);
draw();reset();
</script></body></html>"""


def render_graph_html(graph, entities):
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    pos = nx.spring_layout(graph, seed=42, k=2.2 / max(len(nodes), 1) ** 0.5, iterations=200, weight=None)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]

    def scale(v, values, low, high):
        span = max(values) - min(values)
        return (low + high) / 2 if span == 0 else low + (v - min(values)) / span * (high - low)

    # رنگ اشخاص بر اساس گروه‌هایی که بیشتر با هم دیده می‌شوند
    people = graph.subgraph([n for n in nodes if n[0] == "PER"])
    colors = {}
    if people.number_of_edges():
        groups = nx.community.louvain_communities(people, weight="weight", seed=42)
    else:
        groups = [set(people.nodes())]
    for number, group in enumerate(sorted(groups, key=lambda g: (-len(g), sorted(g)))):
        for node in group:
            colors[node] = COMMUNITY_COLORS[number % len(COMMUNITY_COLORS)]

    forms = {}
    for item in entities:
        forms.setdefault((item["type"], item["name"]), set()).add(item["entity"])

    max_count = max(graph.nodes[n]["count"] for n in nodes)
    payload = {
        "nodes": [
            {
                "label": graph.nodes[n]["label"],
                "type": n[0],
                "count": graph.nodes[n]["count"],
                "forms": sorted(forms.get(n, {n[1]})),
                "r": 11 + 15 * (graph.nodes[n]["count"] / max_count) ** 0.5,
                "color": LABEL_COLORS["LOC"] if n[0] == "LOC" else colors[n],
                "x": scale(pos[n][0], xs, 90, 810),
                "y": scale(pos[n][1], ys, 60, 530),
            }
            for n in nodes
        ],
        "edges": [
            {
                "a": index[a],
                "b": index[b],
                "weight": d["weight"],
                "clues": d["clues"],
                "evidence": d["evidence"][:8],
            }
            for a, b, d in graph.edges(data=True)
        ],
    }
    # جلوگیری از بسته شدن تگ script توسط متن کاربر
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return GRAPH_TEMPLATE.replace("__DATA__", encoded)


# ============================================================
# 14. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("### 🔎 Poirot NER")
    st.caption("سامانه تشخیص موجودیت‌های نامدار فارسی")
    st.divider()
    st.markdown(
        """
        **برچسب‌ها**
        - 🔵 PER: اشخاص
        - 🟢 LOC: مکان‌ها

        **مدل:** ParsBERT
        **اجرا:** ONNX INT8 · CPU
        """
    )
    st.divider()
    st.caption("یک ابزار پژوهشی برای تحلیل متن داستان‌ها")


# ============================================================
# 15. LOAD MODEL
# ============================================================

try:
    with st.spinner("در حال آماده‌سازی موتور تشخیص پوآرو..."):
        (
            tokenizer,
            session,
            id2label,
            input_names,
            output_names,
            model_config,
        ) = load_model()

except Exception as exc:
    st.error(f"بارگذاری مدل ناموفق بود: {exc}")
    st.info("دسترسی Hugging Face و فایل model_int8.onnx را بررسی کنید.")
    st.stop()


# ============================================================
# 16. INPUT AREA
# ============================================================

st.markdown(
    '<div class="section-heading">✍️ روایت خود را وارد کنید!</div>',
    unsafe_allow_html=True,
)

example = (
    "هرکول پوآرو به همراه کاپیتان هستینگز به لندن سفر کرد. "
    "آن‌ها در هتل کارلتون اقامت داشتند."
)

st.session_state.setdefault("input_text", example)


def clear_input():
    # تغییر مقدار ویجت فقط داخل callback مجاز است
    st.session_state.pop("analysis_result", None)
    st.session_state["input_text"] = ""


user_text = st.text_area(
    "متن",
    height=150,
    label_visibility="collapsed",
    placeholder="روایت خود را اینجا بنویسید...",
    key="input_text",
)

col1, col2, col3 = st.columns([1.5, 1, 3])

with col1:
    analyze = st.button(
        "🔍 بررسی پرونده جنایی",
        type="primary",
        use_container_width=True,
    )

with col2:
    st.button(
        "پاک کردن",
        on_click=clear_input,
        use_container_width=True,
    )

with col3:
    st.caption("نام اشخاص و مکان‌ها به‌صورت خودکار شناسایی می‌شوند.")

# ============================================================
# 17. ANALYSIS
# ============================================================

if analyze:
    if not user_text.strip():
        st.warning("ابتدا متن موردنظر را وارد کنید.")
        st.session_state.pop("analysis_result", None)
    else:
        try:
            # ایجاد یک جایگاه خالی برای صفحه انتظار تمام‌صفحه
            loader_placeholder = st.empty()
            
            # صفحه انتظار فقط تا پایان تحلیل نمایش داده می‌شود
            loader_placeholder.markdown(
                """
                <div class="full-screen-loader">
                    <h1>🕵️‍♂️ موسیو پوآرو در حال بررسی است!</h1>
                    <p>لطفاً صبور باشید، در حال بررسی سرنخ‌ها هستیم...</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # شروع تحلیل
            start_time = time.perf_counter()
            entities = predict_entities(
                user_text,
                tokenizer,
                session,
                id2label,
                input_names,
                output_names,
            )
            inference_time = time.perf_counter() - start_time
            loader_placeholder.empty()

            st.session_state["analysis_result"] = {
                "text": user_text,
                "entities": entities,
                "inference_time": inference_time,
            }

        except Exception as exc:
            loader_placeholder.empty()
            st.session_state.pop("analysis_result", None)
            st.error("در زمان تحلیل متن خطایی رخ داد.")
            st.exception(exc)


# ============================================================
# 18. DISPLAY RESULTS
# ============================================================

result = st.session_state.get("analysis_result")

if result and result["text"] == user_text:
    entities = result["entities"]
    inference_time = result["inference_time"]

    persons = [x for x in entities if x["type"] == "PER"]
    locations = [x for x in entities if x["type"] == "LOC"]

    st.divider()

    # Metrics
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">اشخاص شناسایی‌شده</div>
                <div class="metric-value">{len(persons)}</div>
            </div>
            """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">مکان‌های شناسایی‌شده</div>
                <div class="metric-value">{len(locations)}</div>
            </div>
            """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">زمان تحلیل</div>
                <div class="metric-value">{inference_time:.3f} s</div>
            </div>
            """, unsafe_allow_html=True)

    # Highlighted text
    st.markdown('<div class="section-heading">✦ متن تحلیل‌شده</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="result-panel">' + render_highlighted_text(user_text, entities) + '</div>',
        unsafe_allow_html=True,
    )

    # Name unification settings
    with st.expander("یکسان‌سازی نام‌ها"):
        auto_merge = st.checkbox("ادغام خودکار نام‌های بدون ابهام", value=True)
        alias_text = st.text_area(
            "ادغام دستی (هر خط: نام اصلی = نام دیگر، نام دیگر)",
            placeholder="هرکول پوآرو = پوآرو، موسیو پوآرو",
            key="alias_text",
        )
    named = unify_names(entities, parse_aliases(alias_text), auto_merge)

    # Entity table
    st.markdown('<div class="section-heading">☷ فهرست موجودیت‌ها</div>', unsafe_allow_html=True)
    if named:
        grouped = create_entity_dataframe(named)
        st.dataframe(grouped, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ دانلود نتایج CSV",
            data=grouped.to_csv(index=False).encode("utf-8-sig"),
            file_name="poirot_ner_entities.csv",
            mime="text/csv",
        )
    else:
        st.info("در این متن موجودیتی شناسایی نشد.")

    # Relation graph
    st.markdown('<div class="section-heading">🕸 گراف ارتباط‌ها</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        window = st.slider("پنجره هم‌وقوعی (تعداد جمله)", 1, 5, 2)
    with c2:
        include_locations = st.checkbox("نمایش مکان‌ها", value=True)

    graph = build_relation_graph(user_text, named, window, include_locations)

    if graph.number_of_edges() == 0:
        st.info("برای ساخت گراف، دست‌کم دو موجودیت نزدیک به هم لازم است.")
    else:
        top_weight = max(d["weight"] for _, _, d in graph.edges(data=True))
        min_weight = st.slider(
            "حداقل وزن ارتباط (برای حذف خط‌های ضعیف)",
            0.0, float(np.ceil(top_weight)), 0.0, 0.1,
        )
        view = filter_graph(graph, min_weight)

        if view.number_of_edges() == 0:
            st.info("با این حداقل وزن ارتباطی باقی نمی‌ماند.")
        else:
            show_html(render_graph_html(view, named), 620)

            edges_df = pd.DataFrame([
                {
                    "از": a[1],
                    "به": b[1],
                    "وزن": round(d["weight"], 2),
                    "واژه‌های سرنخ": "، ".join(d["clues"]),
                    "اولین شاهد": d["evidence"][0],
                }
                for a, b, d in view.edges(data=True)
            ]).sort_values("وزن", ascending=False)

            with st.expander("جدول ارتباط‌ها"):
                st.dataframe(edges_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇ دانلود ارتباط‌ها CSV",
                    data=edges_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="poirot_relations.csv",
                    mime="text/csv",
                )

    # Frequency chart
    if named:
        with st.expander("نمودار فراوانی", expanded=False):
            counts = Counter((x["name"], x["type"]) for x in named)
            chart_df = pd.DataFrame([
                {"موجودیت": name, "تعداد": count, "نوع": LABEL_NAMES_FA[kind]}
                for (name, kind), count in counts.most_common(20)
            ])
            st.bar_chart(chart_df, x="موجودیت", y="تعداد", color="نوع")


# ============================================================
# 19. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        POIROT NER &nbsp; • &nbsp; ParsBERT
        &nbsp; • &nbsp; ONNX INT8
    </div>
    """,
    unsafe_allow_html=True,
)
