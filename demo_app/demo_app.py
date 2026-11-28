import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(
    page_title="Restaurant Image Search",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="collapsed",
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("CLIP", "Manual", "VLM")


def normalize_path(value: str) -> str:
    path = str(value).replace("\\", "/").strip()
    while path.startswith("../"):
        path = path[3:]
    return path.removeprefix("./").lstrip("/")


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.maximum(norm, 1e-12)


@st.cache_resource(show_spinner=False)
def load_search_engine():
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
        use_safetensors=False,
    )
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        local_files_only=True,
    )
    text_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

    manual_meta = pd.read_csv(ROOT / "embeddings/manual/manual_paths.csv")
    vlm_meta = pd.read_csv(ROOT / "embeddings/vlm/vlm_paths.csv")
    clip_meta = pd.read_csv(ROOT / "embeddings/clip/image_paths.csv")

    assets = {
        "CLIP": {
            "embeddings": np.load(ROOT / "embeddings/clip/image_embeddings.npy"),
            "paths": [normalize_path(p) for p in clip_meta["image_path"]],
            "captions": {},
        },
        "Manual": {
            "embeddings": np.load(ROOT / "embeddings/manual/manual_embeddings.npy"),
            "paths": [normalize_path(p) for p in manual_meta["image_path"]],
            "captions": dict(zip(
                manual_meta["image_path"].map(normalize_path),
                manual_meta["caption"].fillna(""),
            )),
        },
        "VLM": {
            "embeddings": np.load(ROOT / "embeddings/vlm/vlm_embeddings.npy"),
            "paths": [normalize_path(p) for p in vlm_meta["image_path"]],
            "captions": dict(zip(
                vlm_meta["image_path"].map(normalize_path),
                vlm_meta["caption"].fillna(""),
            )),
        },
    }
    for method, asset in assets.items():
        if len(asset["paths"]) != len(asset["embeddings"]):
            raise ValueError(f"{method} paths and embeddings do not match.")
    return clip_model, clip_processor, text_model, assets


def search(query: str, top_k: int):
    clip_model, clip_processor, text_model, assets = load_search_engine()
    clip_inputs = clip_processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        clip_features = clip_model.get_text_features(**clip_inputs)
        if not isinstance(clip_features, torch.Tensor):
            clip_features = clip_features.pooler_output

    text_query = l2_normalize(text_model.encode([query], convert_to_numpy=True))
    query_vectors = {
        "CLIP": l2_normalize(clip_features.detach().cpu().numpy()),
        "Manual": text_query,
        "VLM": text_query,
    }
    output = {}
    for method in METHODS:
        asset = assets[method]
        scores = (l2_normalize(asset["embeddings"]) @ query_vectors[method].T).reshape(-1)
        order = np.argsort(scores)[::-1][:top_k]
        output[method] = [
            {
                "rank": rank,
                "score": float(scores[index]),
                "path": asset["paths"][index],
                "caption": asset["captions"].get(asset["paths"][index], ""),
            }
            for rank, index in enumerate(order, start=1)
        ]
    return output

def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


if "theme" not in st.session_state:
    st.session_state.theme = "light"

is_dark = st.session_state.theme == "dark"
background = "#09090b" if is_dark else "#fafafa"
card = "#0c0c0f" if is_dark else "#ffffff"
border = "#27272a" if is_dark else "#e4e4e7"
text = "#fafafa" if is_dark else "#18181b"
muted = "#a1a1aa" if is_dark else "#71717a"

st.markdown(
    f"""
    <style>
    :root {{ --bg:{background}; --card:{card}; --border:{border}; --text:{text}; --muted:{muted}; }}
    header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], .stDeployButton {{ display:none !important; }}
    html, body, [data-testid="stAppViewContainer"], .main, .block-container {{
        background:var(--bg) !important; color:var(--text) !important;
        font-family:'DM Sans', sans-serif !important;
    }}
    .block-container {{ max-width:1320px; padding:2rem 2rem 4rem !important; }}
    h1, h2, h3, p, label {{ color:var(--text) !important; }}
    .subtitle {{ color:var(--muted); margin-top:-0.6rem; margin-bottom:1.4rem; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background:var(--card); border-color:var(--border) !important;
        border-radius:12px; box-shadow:0 1px 3px rgba(0,0,0,.05);
        transition:transform .16s ease, box-shadow .16s ease;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
        transform:translateY(-2px); box-shadow:0 8px 22px rgba(0,0,0,.08);
    }}
    button[data-baseweb="tab"] {{ color:var(--muted) !important; }}
    button[data-baseweb="tab"][aria-selected="true"] {{ color:#2563eb !important; }}
    [data-testid="stMetric"] {{
        background:var(--card); border:1px solid var(--border); border-radius:10px; padding:1rem;
    }}
    @media (max-width:760px) {{ .block-container {{ padding:1rem !important; }} }}
    </style>
    """,
    unsafe_allow_html=True,
)

header_left, header_right = st.columns([7, 1])
with header_left:
    st.title("Restaurant Image Search")
    st.markdown(
        '<div class="subtitle">Compare CLIP, manual-caption and VLM-caption retrieval in real time.</div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("Light" if is_dark else "Dark", on_click=toggle_theme, use_container_width=True)

metric_cols = st.columns(4)
metric_cols[0].metric("Images", "103")
metric_cols[1].metric("Methods", "3")
metric_cols[2].metric("Best Top-1", "80%", "Manual")
metric_cols[3].metric("Best MRR", "0.8362", "Manual")

st.write("")
with st.form("search_form"):
    search_col, topk_col, button_col = st.columns([6, 1, 1])
    with search_col:
        query = st.text_input(
            "Search description",
            value=st.session_state.get("last_query", "idli with sambar"),
            placeholder="Try: modern restaurant interior",
        )
    with topk_col:
        top_k = st.selectbox("Top results", [3, 5, 10], index=1)
    with button_col:
        st.write("")
        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

st.caption("Try: Dindigul mutton biryani | tableside live grilling | bright well-lit dining area")

if submitted:
    if not query.strip():
        st.warning("Enter a search description.")
    else:
        try:
            with st.spinner("Loading models and searching images..."):
                st.session_state.results = search(query.strip(), top_k)
                st.session_state.last_query = query.strip()
        except Exception as exc:
            st.error(f"Search could not run: {exc}")

def show_result_card(method: str, result: dict):
    image_path = ROOT / result["path"]
    with st.container(border=True):
        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning("Image file missing")
        restaurant = image_path.parent.name.replace("_", " ")
        st.markdown(f"**#{result['rank']} - {restaurant}**")
        st.caption(f"Similarity: {result['score']:.4f}")
        if method != "CLIP":
            st.write(result["caption"])


def show_method(method: str, results: list, columns: int = 3):
    descriptions = {
        "CLIP": "Direct text-to-image comparison using 512-dimensional CLIP embeddings.",
        "Manual": "Query-to-curated-caption comparison using 384-dimensional MiniLM embeddings.",
        "VLM": "Query-to-AI-caption comparison using 384-dimensional MiniLM embeddings.",
    }
    st.subheader(method)
    st.caption(descriptions[method])
    grid = st.columns(columns)
    for index, result in enumerate(results):
        with grid[index % columns]:
            show_result_card(method, result)


if "results" not in st.session_state:
    st.info("Enter a description and select Search to compare the three retrieval methods.")
else:
    results = st.session_state.results
    compare_tab, clip_tab, manual_tab, vlm_tab = st.tabs(["Compare", "CLIP", "Manual", "VLM"])

    with compare_tab:
        compare_columns = st.columns(3)
        for method, column in zip(METHODS, compare_columns):
            with column:
                st.subheader(method)
                for result in results[method]:
                    show_result_card(method, result)

    with clip_tab:
        show_method("CLIP", results["CLIP"])
    with manual_tab:
        show_method("Manual", results["Manual"])
    with vlm_tab:
        show_method("VLM", results["VLM"])

st.divider()
st.caption("All searches run locally using cached models and saved project embeddings.")
