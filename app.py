import os
import re
import json
import html
import time
import tempfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
import gradio as gr

import onnxruntime as ort
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

HF_REPO_ID = os.getenv("HF_REPO_ID", "alireza380/poirot-persian-ner")
HF_REVISION = os.getenv("HF_REVISION", "main")
MODEL_FILENAME = "model_int8.onnx"

MAX_LENGTH = 512
CHUNK_TOKEN_LIMIT = 440
CHUNK_OVERLAP = 32
CPU_THREADS = min(os.cpu_count() or 2, 4)

LABEL_COLORS = {"PER": "#3976C6", "LOC": "#26966D"}
LABEL_NAMES_FA = {"PER": "شخص", "LOC": "مکان"}


def find_audio_file():
    for folder in (BASE_DIR / "assets", BASE_DIR):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() == ".mp3":
                    return path
    return None


AUDIO_PATH = find_audio_file()
ASCII_PATH = BASE_DIR / "assets" / "ascii_art.txt"


# ============================================================
# 2. MODEL LOADING (یک بار هنگام شروع برنامه)
# ============================================================

def load_model():
    required = ["config.json", "tokenizer.json", "tokenizer_config.json", MODEL_FILENAME]
    optional = ["special_tokens_map.json", "vocab.txt"]

    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        revision=HF_REVISION,
        token=os.getenv("HF_TOKEN") or None,
        allow_patterns=required + optional,
    )
    model_dir = Path(local_dir)

    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)
    if "id2label" not in config:
        raise ValueError("id2label در config.json وجود ندارد.")
    id2label = {int(k): v for k, v in config["id2label"].items()}

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise RuntimeError("مدل به Fast Tokenizer نیاز دارد.")

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(model_dir / MODEL_FILENAME),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
    if "input_ids" not in input_names or "attention_mask" not in input_names:
        raise RuntimeError("ورودی‌های مدل ONNX غیرمنتظره است.")
    return tokenizer, session, id2label, input_names, output_names


MODEL_ARGS = load_model()


# ============================================================
# 3. PERSIAN TEXT HELPERS
# ============================================================

def normalize_label(label):
    label = str(label).upper()
    if label.endswith("-PER"):
        return "PER"
    if label.endswith("-LOC"):
        return "LOC"
    return "O"


def sentence_spans(text):
    spans, start = [], 0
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
# 4. INFERENCE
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


def decode_chunk(text, absolute_start, tokenizer, session, id2label, input_names, output_names):
    encoded = tokenizer(
        text, return_tensors="np", return_offsets_mapping=True,
        truncation=True, max_length=MAX_LENGTH, padding=False,
    )
    offsets = encoded["offset_mapping"][0].tolist()
    model_inputs = {k: v for k, v in encoded.items() if k != "offset_mapping"}
    outputs = session.run(output_names, prepare_onnx_inputs(model_inputs, input_names))
    logits = outputs[output_names.index("logits") if "logits" in output_names else 0]
    if logits.ndim != 3:
        raise RuntimeError(f"شکل خروجی مدل غیرمنتظره است: {logits.shape}")
    predictions = np.argmax(logits[0], axis=-1).tolist()
    if len(predictions) != len(offsets):
        raise RuntimeError("تعداد پیش‌بینی‌ها با تعداد توکن‌ها مطابقت ندارد.")

    found, current = [], None

    def close_current():
        nonlocal current
        if current is None:
            return
        raw = text[current["start"]:current["end"]]
        if raw.strip():
            s = current["start"] + len(raw) - len(raw.lstrip())
            e = current["start"] + len(raw.rstrip())
            found.append({
                "entity": text[s:e], "type": current["type"],
                "start": absolute_start + s, "end": absolute_start + e,
            })
        current = None

    for pred_id, (ts, te) in zip(predictions, offsets):
        if ts == te:
            continue
        raw_label = str(id2label.get(int(pred_id), "O"))
        etype = normalize_label(raw_label)
        if etype == "O":
            close_current()
            continue
        prefix = raw_label.split("-", 1)[0].upper() if "-" in raw_label else "B"
        if prefix == "B" or current is None or current["type"] != etype:
            close_current()
            current = {"type": etype, "start": ts, "end": te}
        else:
            current["end"] = te
    close_current()
    return found


def predict_entities(text):
    tokenizer = MODEL_ARGS[0]
    chunks = []
    for start, end in sentence_spans(text):
        chunks.extend(split_long_span(text, start, end, tokenizer))

    all_entities = []
    for start, end in chunks:
        chunk = text[start:end]
        if chunk.strip():
            all_entities.extend(decode_chunk(chunk, start, *MODEL_ARGS))

    unique = {(e["start"], e["end"], e["type"]): e for e in all_entities}
    return sorted(unique.values(), key=lambda x: (x["start"], x["end"]))


# ============================================================
# 5. HIGHLIGHT / TABLES
# ============================================================

def render_highlighted_text(text, entities):
    def esc(v):
        return html.escape(v).replace("\n", "<br>")

    pieces, cursor = [], 0
    for item in entities:
        start, end = item["start"], item["end"]
        if start < cursor or end > len(text):
            continue
        pieces.append(esc(text[cursor:start]))
        color = LABEL_COLORS[item["type"]]
        pieces.append(
            f'<span class="entity-tag" style="color:{color};background:{color}13;'
            f'border-color:{color}55;" title="{LABEL_NAMES_FA[item["type"]]}">'
            f'{esc(text[start:end])}<sup style="font-size:10px;">{item["type"]}</sup></span>'
        )
        cursor = end
    pieces.append(esc(text[cursor:]))
    return '<div class="result-panel"><div class="result-text" dir="rtl">' + "".join(pieces) + "</div></div>"


ENT_COLUMNS = ["موجودیت", "نوع", "تعداد", "شکل‌ها در متن", "اولین موقعیت"]


def create_entity_dataframe(entities):
    if not entities:
        return pd.DataFrame(columns=ENT_COLUMNS)
    df = pd.DataFrame([
        {"موجودیت": i["name"], "نوع": f'{LABEL_NAMES_FA[i["type"]]} ({i["type"]})',
         "شکل": i["entity"], "شروع": i["start"]}
        for i in entities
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
# 6. NAME UNIFICATION
# ============================================================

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
    full_names = {
        strip_titles(e["entity"]) for e in entities
        if e["type"] == "PER" and " " in strip_titles(e["entity"])
    }
    result = []
    for item in entities:
        surface = clean_name(item["entity"])
        name = surface
        if item["type"] == "PER" and auto_merge:
            name = strip_titles(surface)
            if " " not in name:
                matches = [f for f in full_names if name in (f.split()[0], f.split()[-1])]
                if len(matches) == 1:
                    name = matches[0]
        name = aliases.get(surface) or aliases.get(strip_titles(surface)) or aliases.get(name) or name
        result.append({**item, "name": name})
    return result


# ============================================================
# 7. RELATION GRAPH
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
        data["evidence"] = list(dict.fromkeys(q for _, _, q in sorted(data["evidence"])))
        data["clues"] = find_clues(data["evidence"])
    return graph


def filter_graph(graph, min_weight, max_nodes=60):
    view = graph.copy()
    view.remove_edges_from([(a, b) for a, b, d in graph.edges(data=True) if d["weight"] < min_weight - 1e-9])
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
            {"a": index[a], "b": index[b], "weight": d["weight"],
             "clues": d["clues"], "evidence": d["evidence"][:8]}
            for a, b, d in graph.edges(data=True)
        ],
    }
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return GRAPH_TEMPLATE.replace("__DATA__", encoded)


def graph_iframe(doc):
    # گراف تعاملی داخل یک iframe با srcdoc نمایش داده می‌شود
    return (
        f'<iframe srcdoc="{html.escape(doc, quote=True)}" '
        'style="width:100%;height:640px;border:0;border-radius:16px;"></iframe>'
    )


# ============================================================
# 8. UI LOGIC
# ============================================================

EMPTY_REL = pd.DataFrame(columns=["از", "به", "وزن", "واژه‌های سرنخ", "اولین شاهد"])
EMPTY_CHART = pd.DataFrame({"entity": [], "count": [], "type": []})
EMPTY_OUT = ("", "", pd.DataFrame(columns=ENT_COLUMNS), None, "", EMPTY_REL, None, EMPTY_CHART)


def info_box(msg):
    return f'<div class="result-panel" dir="rtl">{msg}</div>'


def to_csv_file(df, name):
    path = Path(tempfile.mkdtemp()) / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def analyze(text):
    if not text or not text.strip():
        gr.Warning("ابتدا متن موردنظر را وارد کنید.")
        return None
    start = time.perf_counter()
    try:
        entities = predict_entities(text)
    except Exception as exc:
        raise gr.Error(f"در زمان تحلیل متن خطایی رخ داد: {exc}")
    return {"text": text, "entities": entities, "time": time.perf_counter() - start}


def metric(label, value):
    return (f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>')


def render_all(state, auto_merge, alias_text, window, include_loc, min_weight):
    if not state:
        return EMPTY_OUT

    text, entities = state["text"], state["entities"]
    persons = sum(1 for e in entities if e["type"] == "PER")
    locations = sum(1 for e in entities if e["type"] == "LOC")

    metrics = (
        '<div class="metrics">'
        + metric("اشخاص شناسایی‌شده", persons)
        + metric("مکان‌های شناسایی‌شده", locations)
        + metric("زمان تحلیل", f'{state["time"]:.3f} s')
        + "</div>"
    )
    highlighted = render_highlighted_text(text, entities)

    named = unify_names(entities, parse_aliases(alias_text or ""), auto_merge)
    ent_df = create_entity_dataframe(named)
    ent_file = to_csv_file(ent_df, "poirot_ner_entities.csv") if named else None

    graph_html, rel_df, rel_file = info_box("برای ساخت گراف، دست‌کم دو موجودیت نزدیک به هم لازم است."), EMPTY_REL, None
    graph = build_relation_graph(text, named, int(window), include_loc)
    if graph.number_of_edges():
        view = filter_graph(graph, min_weight)
        if view.number_of_edges() == 0:
            graph_html = info_box("با این حداقل وزن ارتباطی باقی نمی‌ماند.")
        else:
            graph_html = graph_iframe(render_graph_html(view, named))
            rel_df = pd.DataFrame([
                {"از": a[1], "به": b[1], "وزن": round(d["weight"], 2),
                 "واژه‌های سرنخ": "، ".join(d["clues"]), "اولین شاهد": d["evidence"][0]}
                for a, b, d in view.edges(data=True)
            ]).sort_values("وزن", ascending=False)
            rel_file = to_csv_file(rel_df, "poirot_relations.csv")

    chart_df = EMPTY_CHART
    if named:
        counts = Counter((x["name"], x["type"]) for x in named)
        chart_df = pd.DataFrame([
            {"entity": n, "count": c, "type": LABEL_NAMES_FA[k]}
            for (n, k), c in counts.most_common(20)
        ])

    return metrics, highlighted, ent_df, ent_file, graph_html, rel_df, rel_file, chart_df


def clear_all():
    return "", None


# ============================================================
# 9. STYLE
# ============================================================

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;
  background: linear-gradient(135deg, #FFFDF7, #FFF9EC 55%, #FFFDF7);}
.hero {padding: 22px 24px 24px; margin-bottom: 18px; border: 1px solid #E8D9B9; border-radius: 24px;
  background: linear-gradient(110deg, rgba(255,255,255,.92), rgba(255,249,232,.88));
  box-shadow: 0 10px 35px rgba(104,79,32,.07); text-align: center;
  display: flex; flex-direction: column; align-items: center;}
.hero-title {color: #26354D; font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; margin: 0;}
.hero-subtitle {color: #8A6B32; font-size: 1.05rem; font-weight: 500; margin-top: 4px;}
.hero-bottom {width: 140px; height: 2px; margin: 14px auto 0;
  background: linear-gradient(90deg, transparent, #C49A45, transparent);}
.ascii-portrait {font-family: 'Courier New', monospace !important; font-size: 10px; line-height: 1;
  color: #9A835B; background: transparent; border: none; padding: 0; margin: 0 auto 10px;
  text-align: left; white-space: pre; display: inline-block;}
.section-heading {color: #29364B; font-size: 1.12rem; font-weight: 700; text-align: right; margin: 8px 0;}
#input-text textarea {direction: rtl; text-align: right; font-size: 16px; line-height: 2;
  background: #FFFEFA; border: 1px solid #E4D9C5; border-radius: 14px;}
#analyze-btn {border: 1px solid #C59A48 !important; color: #283449 !important; font-weight: 700 !important;
  background: linear-gradient(135deg, #F5D991, #E7C273) !important; border-radius: 13px !important;}
.result-panel {background: rgba(255,255,255,.85); border: 1px solid #E9DFC9; border-radius: 18px;
  padding: 18px; box-shadow: 0 5px 18px rgba(90,70,30,.045);}
.result-text {direction: rtl; text-align: right; font-size: 17px; line-height: 2.6; color: #303746;
  overflow-wrap: anywhere;}
.entity-tag {display: inline-block; padding: 2px 7px; border-radius: 8px; font-weight: 700;
  margin: 1px 2px; border: 1px solid;}
.metrics {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;}
.metric-card {background: rgba(255,255,255,.86); border: 1px solid #E9DFC9; border-radius: 16px;
  padding: 14px 8px; text-align: center;}
.metric-label {color: #81765F; font-size: .88rem;}
.metric-value {color: #26354D; font-size: 1.65rem; font-weight: 800; margin-top: 4px; direction: ltr;}
.footer {color: #97876A; text-align: center; font-size: .82rem; padding: 22px 0 4px;}
table, th, td {direction: rtl; text-align: right !important;}
"""


def hero_html():
    art = ""
    if ASCII_PATH.exists():
        lines = [ln for ln in ASCII_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        art = f'<pre class="ascii-portrait">{html.escape(chr(10).join(lines))}</pre>'
    return (
        f'<div class="hero">{art}<h1 class="hero-title">Poirot NER</h1>'
        '<div class="hero-subtitle">پرونده‌ای برای کشف نام‌ها و مکان‌ها</div>'
        '<div class="hero-bottom"></div></div>'
    )


def heading(text):
    return gr.HTML(f'<div class="section-heading">{text}</div>')


# ============================================================
# 10. APP
# ============================================================

EXAMPLE = (
    "هرکول پوآرو به همراه کاپیتان هستینگز به لندن سفر کرد. "
    "آن‌ها در هتل کارلتون اقامت داشتند."
)

theme = gr.themes.Soft(font=[gr.themes.GoogleFont("Vazirmatn"), "Tahoma", "sans-serif"])

with gr.Blocks(css=CSS, theme=theme, title="Poirot | Persian NER") as demo:
    state = gr.State(None)

    gr.HTML(hero_html())
    if AUDIO_PATH:
        gr.Audio(value=str(AUDIO_PATH), label="🎵 موسیقی پوآرو", loop=True,
                 interactive=False, show_download_button=False)

    heading("✍️ روایت خود را وارد کنید!")
    text_in = gr.Textbox(value=EXAMPLE, lines=6, show_label=False, rtl=True, elem_id="input-text",
                         placeholder="روایت خود را اینجا بنویسید...")
    with gr.Row():
        analyze_btn = gr.Button("🔍 بررسی پرونده جنایی", variant="primary", elem_id="analyze-btn", scale=2)
        clear_btn = gr.Button("پاک کردن", scale=1)
        gr.HTML('<div style="padding-top:10px;color:#7D7B72;text-align:right">'
                'نام اشخاص و مکان‌ها به‌صورت خودکار شناسایی می‌شوند.</div>')

    metrics_out = gr.HTML()
    heading("✦ متن تحلیل‌شده")
    text_out = gr.HTML()

    with gr.Accordion("یکسان‌سازی نام‌ها", open=False):
        auto_merge = gr.Checkbox(label="ادغام خودکار نام‌های بدون ابهام", value=True)
        alias_in = gr.Textbox(label="ادغام دستی (هر خط: نام اصلی = نام دیگر، نام دیگر)",
                              placeholder="هرکول پوآرو = پوآرو، موسیو پوآرو", lines=3, rtl=True)

    heading("☷ فهرست موجودیت‌ها")
    ent_table = gr.Dataframe(interactive=False, wrap=True)
    ent_file = gr.File(label="⬇ دانلود نتایج CSV", interactive=False)

    heading("🕸 گراف ارتباط‌ها")
    with gr.Row():
        window = gr.Slider(1, 5, value=2, step=1, label="پنجره هم‌وقوعی (تعداد جمله)")
        include_loc = gr.Checkbox(label="نمایش مکان‌ها", value=True)
        min_w = gr.Slider(0, 5, value=0, step=0.1, label="حداقل وزن ارتباط")
    graph_out = gr.HTML()
    with gr.Accordion("جدول ارتباط‌ها", open=False):
        rel_table = gr.Dataframe(interactive=False, wrap=True)
        rel_file = gr.File(label="⬇ دانلود ارتباط‌ها CSV", interactive=False)

    with gr.Accordion("نمودار فراوانی", open=False):
        chart = gr.BarPlot(x="entity", y="count", color="type", x_title="موجودیت",
                           y_title="تعداد", height=380)

    with gr.Accordion("ℹ️ درباره", open=False):
        gr.Markdown("**برچسب‌ها:** 🔵 PER اشخاص · 🟢 LOC مکان‌ها  \n"
                    "**مدل:** ParsBERT · **اجرا:** ONNX INT8 روی CPU")
    gr.HTML('<div class="footer">POIROT NER &nbsp;•&nbsp; ParsBERT &nbsp;•&nbsp; ONNX INT8</div>')

    controls = [state, auto_merge, alias_in, window, include_loc, min_w]
    outputs = [metrics_out, text_out, ent_table, ent_file, graph_out, rel_table, rel_file, chart]

    analyze_btn.click(analyze, text_in, state).then(render_all, controls, outputs)
    clear_btn.click(clear_all, None, [text_in, state]).then(render_all, controls, outputs)

    # تغییر تنظیمات فقط نمایش را دوباره می‌سازد و مدل را اجرا نمی‌کند
    gr.on(
        triggers=[auto_merge.change, alias_in.blur, window.release, include_loc.change, min_w.release],
        fn=render_all, inputs=controls, outputs=outputs,
    )

if __name__ == "__main__":
    demo.launch()
