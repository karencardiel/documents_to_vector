"""Functional Streamlit interface for U3T01 (talks to the FastAPI backend only)."""
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_BASE_URL", "http://localhost:8001")
PRODUCTION_MODELS = {
    "own_simcse": "U2T02 SimCSE — own model (768-d)",
    "multilingual_minilm": "Multilingual MiniLM — symmetric (384-d)",
    "e5_correct": "Multilingual E5 base — asymmetric, passage:/query: (768-d)",
}

st.set_page_config(page_title="Barkdex", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');

    :root {
        --ink: #060409;
        --violet-deep: #51375B;
        --violet: #5A3598;
        --violet-hover: #472A7A;
        --lilac: #AE9ABB;
        --moss: #768340;
        --soft: #F6F3F8;
        --line: #ECE7F0;
        --muted: #7A6F84;
    }

    .stApp { background: #FFFFFF; color: var(--ink); }
    html, body, .stApp, input, textarea, select, label {
        font-family: 'Montserrat', sans-serif !important;
    }
    [data-testid="stIconMaterial"], .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
    }
    [data-testid="stHeader"] { background: transparent; }
    .stDeployButton, [data-testid="stToolbar"] { display: none; }

    .block-container { max-width: 1100px; padding-top: 3rem; padding-bottom: 4rem; }

    /* Titulos */
    h1, h2, h3, h4 {
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    h1 { color: var(--ink) !important; font-size: 2.1rem !important; }
    h2, h3 { color: var(--violet-deep) !important; font-size: 1.2rem !important; }
    [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 28px; background: transparent; padding: 0;
        border-bottom: 1px solid var(--line);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important; padding: 10px 2px;
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 500; color: var(--muted);
    }
    .stTabs [aria-selected="true"] { color: var(--violet) !important; font-weight: 600; }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--violet) !important; height: 2px; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* Botones: con borde, relleno solo al pasar el mouse */
    .stButton > button,
    [data-testid="stPopover"] > button,
    [data-testid="stFormSubmitButton"] > button {
        background: #FFFFFF;
        border: 1px solid var(--lilac);
        border-radius: 8px;
        padding: 0.4rem 1rem;
        min-height: 0;
        transition: all 0.15s ease;
    }
    .stButton > button p,
    [data-testid="stPopover"] > button p,
    [data-testid="stFormSubmitButton"] > button p {
        color: var(--violet) !important;
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 500; font-size: 0.85rem; margin: 0;
        white-space: nowrap !important;
        word-break: normal !important;
        overflow-wrap: normal !important;
    }
    .stButton > button:hover,
    [data-testid="stPopover"] > button:hover {
        background: var(--violet); border-color: var(--violet);
    }
    .stButton > button:hover p,
    [data-testid="stPopover"] > button:hover p { color: #FFFFFF !important; }
    .stButton > button:disabled { background: var(--soft); border-color: var(--line); }
    .stButton > button:disabled p { color: #B5A9BE !important; }

    /* Columna de acciones: ancho minimo y sin saltos de linea */
    [data-testid="stColumn"]:has([data-testid="stHorizontalBlock"]) {
        min-width: 270px !important;
    }
    [data-testid="stColumn"] [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important; gap: 0.4rem !important;
    }

    /* Tabla: sin ovalos ni cajas alrededor de cada celda */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: none !important; background: transparent !important;
        box-shadow: none !important; border-radius: 0 !important;
    }

    /* Inputs */
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"] {
        background-color: #FFFFFF !important;
        border-color: var(--line) !important; border-radius: 8px !important;
    }
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"]:focus-within,
    [data-baseweb="textarea"]:focus-within {
        border-color: var(--violet) !important;
        box-shadow: 0 0 0 3px rgba(90, 53, 152, 0.10) !important;
    }

    /* Zona de carga */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--soft); border: 1.5px dashed var(--lilac); border-radius: 12px;
    }

    /* Metricas */
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--line);
        border-radius: 14px; padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important; font-size: 0.75rem;
        text-transform: uppercase; letter-spacing: 0.06em;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Montserrat', sans-serif !important;
        color: var(--violet-deep); font-weight: 600;
    }

    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    [data-testid="stAlert"] { border-radius: 10px; border: 1px solid var(--line); }
    hr { border-color: var(--line) !important; }

    /* limpieza v3 */
    .stButton > button p,
    [data-testid="stPopover"] > button p { white-space: nowrap !important; }

    /* sin flechas en los popovers */
    [data-testid="stPopover"] > button [data-testid="stIconMaterial"] { display: none; }

    /* zona de carga sobria */
    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
    }
    [data-testid="stFileUploaderDropzone"] svg { display: none; }

    /* chunks como texto simple, sin cajita verde */
    [data-testid="stMarkdownContainer"] code {
        background: transparent !important;
        color: var(--violet-deep) !important;
        padding: 0 !important;
        font-family: 'Montserrat', sans-serif !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }

    /* celdas centradas en vertical */
    [data-testid="stHorizontalBlock"] { align-items: center !important; }

    /* todo en montserrat */
    .stApp, .stApp p, .stApp span, .stApp div, .stApp label, .stApp li,
    .stApp a, .stApp button, .stApp input, .stApp textarea, .stApp select,
    .stApp code, .stApp th, .stApp td {
        font-family: 'Montserrat', sans-serif !important;
    }
    .stApp [data-testid="stIconMaterial"],
    .stApp .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
    }

    /* tabla v4 */
    [data-testid="stPopover"] button svg,
    [data-testid="stPopover"] button [data-testid="stIconMaterial"],
    [data-testid="stPopover"] button span[class*="material"] {
        display: none !important;
    }
    [data-testid="stPopover"] button,
    [data-testid="stPopover"] button div,
    [data-testid="stPopover"] button p {
        white-space: nowrap !important;
        word-break: keep-all !important;
        overflow-wrap: normal !important;
    }
    [data-testid="stHorizontalBlock"] p,
    [data-testid="stHorizontalBlock"] button p {
        font-size: 0.82rem !important;
        white-space: nowrap !important;
        word-break: keep-all !important;
    }
    [data-testid="stHorizontalBlock"] button { padding: 0.3rem 0.7rem !important; }

    /* subtitulo */
    .subtitle {
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 400;
        font-size: 1.05rem;
        line-height: 1.6;
        color: var(--lilac) !important;
        margin: -0.4rem 0 2rem 0;
    }

    /* v5 */
    .stack {
        display: flex; flex-wrap: wrap; gap: 8px;
        margin: -0.2rem 0 2rem 0;
    }
    .stack span {
        font-family: 'Montserrat', sans-serif !important;
        font-size: 0.72rem; font-weight: 500;
        letter-spacing: 0.04em;
        color: var(--violet-deep);
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 4px 12px;
        background: #FFFFFF;
    }

    /* corregir texto montado: las celdas vuelven a su comportamiento normal */
    [data-testid="stHorizontalBlock"] p {
        white-space: normal !important;
        word-break: normal !important;
    }
    [data-testid="stHorizontalBlock"] button p {
        white-space: nowrap !important;
    }
    /* nombre del documento en una sola linea con puntos suspensivos */
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
        min-width: 0 !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child p {
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        max-width: 100%;
    }

    /* v6 verde musgo */
    .stack span {
        color: #768340 !important;
        border: 1px solid rgba(118, 131, 64, 0.35) !important;
        background: rgba(118, 131, 64, 0.07) !important;
    }

    /* barra de progreso */
    [data-testid="stProgress"] [role="progressbar"] > div,
    [data-testid="stProgress"] div[data-baseweb="progress-bar"] > div > div {
        background-color: #768340 !important;
    }

    /* numero de chunks */
    [data-testid="stMarkdownContainer"] code {
        color: #768340 !important;
        font-weight: 600 !important;
    }

    /* v7 verde */
    .bar {
        height: 6px; width: 100%;
        background: var(--soft);
        border-radius: 999px; overflow: hidden;
    }
    .bar > div {
        height: 100%;
        background: #768340;
        border-radius: 999px;
    }
    .stApp [data-testid="stMarkdownContainer"] code {
        color: #768340 !important;
        background: transparent !important;
        font-weight: 600 !important;
    }

    /* v9 centrado total */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"] [data-testid="stMarkdownContainer"],
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"] [data-testid="stMarkdownContainer"] p {
        text-align: center !important;
        justify-content: center !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"] [data-testid="stVerticalBlock"] {
        align-items: center !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] {
        justify-content: center !important;
    }

    /* v13 acciones separadas */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] {
        gap: 0.9rem !important;
        column-gap: 0.9rem !important;
        justify-content: center !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stColumn"] {
        min-width: 0 !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) button {
        width: 100% !important;
        margin: 0 4px !important;
    }

    /* v14 flecha en chunks */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stPopover"] button {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stPopover"] button::after {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        margin: -3px 0 0 10px;
        border-right: 1.5px solid #5A3598;
        border-bottom: 1.5px solid #5A3598;
        transform: rotate(45deg);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stPopover"] button:hover::after {
        border-color: #FFFFFF;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(6)):not(:has(> [data-testid="stColumn"]:nth-child(7))) > [data-testid="stColumn"]:nth-child(6) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stPopover"] button[aria-expanded="true"]::after {
        transform: rotate(225deg);
        margin-top: 3px;
    }

    /* v15 slider verde */
    [data-testid="stSlider"] div[role="slider"] {
        background-color: #768340 !important;
        border-color: #768340 !important;
        box-shadow: none !important;
    }
    [data-testid="stSlider"] div[role="slider"]:focus {
        box-shadow: 0 0 0 4px rgba(118, 131, 64, 0.18) !important;
    }
    [data-testid="stSliderThumbValue"],
    [data-testid="stSliderThumbValue"] * {
        color: #768340 !important;
    }
    [data-testid="stTickBarMin"],
    [data-testid="stTickBarMax"] {
        background: transparent !important;
    }

    /* v16 metricas */
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        font-size: 1.35rem !important;
        font-weight: 600 !important;
        color: #768340 !important;
        line-height: 1.3 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.68rem !important;
        letter-spacing: 0.05em !important;
    }
    [data-testid="stMetric"] {
        padding: 14px 16px !important;
    }

    /* v17 metricas centradas */
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        font-size: 1.6rem !important;
    }
    [data-testid="stMetric"] {
        text-align: center !important;
    }
    [data-testid="stMetric"] > div,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] {
        display: flex !important;
        justify-content: center !important;
        text-align: center !important;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Barkdex — From Documents to Vector Search")
st.markdown('<div class="stack"><span>Async ingestion</span><span>FastAPI</span><span>Celery</span><span>Redis</span><span>Three embedders</span><span>PostgreSQL / pgvector</span><span>RAG agent</span></div>', unsafe_allow_html=True)
def api(method, path, **kwargs):
    r = requests.request(method, API + path, timeout=600, **kwargs)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json() if r.content else None


def refresh():
    """Re-run just the documents panel (fragment); fall back to a full rerun outside a fragment rerun."""
    try:
        st.rerun(scope="fragment")
    except st.errors.StreamlitAPIException:
        st.rerun()


tab_docs, tab_search, tab_agent, tab_store = st.tabs(["Documents", "Semantic search", "RAG agent", "Storage"])

# ---------------------------------------------------------------- Documents
with tab_docs:
    st.subheader("1. Push documents into the pipeline")
    files = st.file_uploader("PDF, TXT, PNG or JPG", type=["pdf", "txt", "png", "jpg", "jpeg"], accept_multiple_files=True)
    if st.button("Submit documents", disabled=not files):
        for f in files:
            try:
                data = api("POST", "/upload", files={"file": (f.name, f.getvalue(), f.type or "application/octet-stream")})
                st.success(f"Queued {f.name} (job {data['id']})")
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")

    st.subheader("2. Documents and where they are on the road")
    auto = st.toggle("Auto-refresh every 3 s", value=True)
    fragment = st.fragment(run_every=3) if auto else st.fragment

    @fragment
    def documents_panel():
        top = st.columns([1, 2.4, 6], gap='small')
        if top[0].button("Refresh"):
            refresh()
        if top[1].button("Retry failed/pending indexing"):
            try:
                q = api("POST", "/api/u3/documents/reindex-pending")
                st.success(f"Queued {q['queued_count']} document(s)")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
        try:
            docs = api("GET", "/api/u3/documents")
        except Exception as e:  # noqa: BLE001
            st.warning(f"API not ready: {e}")
            return
        if not docs:
            st.info("No documents yet.")
            return
        header = st.columns([3.6, 1.2, 1.6, 0.9, 0.8, 4.6], gap='small')
        for col, name in zip(header, ["Document", "Stage", "Progress", "Chunks", "Active", "Actions"]):
            col.markdown(f"**{name}**")
        for d in docs:
            c = st.columns([3.6, 1.2, 1.6, 0.9, 0.8, 4.6], gap='small')
            c[0].write(d["filename"])
            c[1].markdown(f'<span style="color:#768340;font-weight:600">{d["pipeline_stage"]}</span>', unsafe_allow_html=True)
            c[2].markdown(f"""<div style="width:110px;height:6px;margin:0 auto;background:#F6F3F8;border-radius:999px;overflow:hidden"><div style="width:{max(0, min(100, int(float(d['progress']) * 100)))}%;height:100%;background:#5A3598;border-radius:999px"></div></div>""", unsafe_allow_html=True)
            c[3].write(d["chunk_count"])
            c[4].write("✅" if d["active"] else "⏸️")
            a1, a2, a3 = c[5].columns([1.5, 1.1, 1.3], gap='small')
            if d["active"]:
                if a1.button("Deactivate", key=f"off{d['id']}"):
                    api("POST", f"/api/u3/documents/{d['id']}/deactivate")
                    refresh()
            else:
                if a1.button("Reactivate", key=f"on{d['id']}"):
                    api("POST", f"/api/u3/documents/{d['id']}/reactivate")
                    refresh()
            with a2.popover("Delete"):
                st.write("Removes the file, its chunks and all its embeddings.")
                if st.button("Confirm delete", key=f"del{d['id']}", type="primary"):
                    api("DELETE", f"/api/u3/documents/{d['id']}")
                    refresh()
            with a3.popover("Chunks"):
                try:
                    chunks = api("GET", f"/api/u3/documents/{d['id']}/chunks", params={"limit": 30})["chunks"]
                    st.dataframe(pd.DataFrame(chunks)[["position", "chunk_id", "chunk_text"]], use_container_width=True)
                except Exception as e:  # noqa: BLE001
                    st.write(str(e))
            err = d.get("extraction_error") or d.get("error_message")
            if err:
                st.caption(f"⚠️ {d['filename']}: {err}")

    documents_panel()

# ------------------------------------------------------------------- Search
with tab_search:
    st.subheader("Search by meaning (active documents only)")
    model = st.selectbox("Model that answers the query", list(PRODUCTION_MODELS), format_func=PRODUCTION_MODELS.get)
    query = st.text_input("Your query")
    k = st.slider("Top results", 1, 20, 5)
    if st.button("Search", disabled=not query):
        try:
            results = api("POST", "/api/u3/search", json={"query": query, "model_key": model, "top_k": k})["results"]
            if not results:
                st.info("No matching chunks (is any document active and fully indexed?).")
            for hit in results:
                with st.container(border=True):
                    st.markdown(f"**#{hit['rank']} · {hit['filename']}** · chunk {hit['position']} · similarity **{hit['similarity']:.4f}**")
                    st.write(hit["chunk_text"])
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

# -------------------------------------------------------------------- Agent
with tab_agent:
    st.subheader("RAG agent (LLM + search tool)")
    try:
        cfg = api("GET", "/api/u3/agent/config")
    except Exception as e:  # noqa: BLE001
        cfg = None
        st.warning(f"API not ready: {e}")
    if cfg:
        if not cfg["configured"]:
            st.info("The agent is disabled: put LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL) in your local .env and restart the api service.")
        st.markdown(f"""<div class="stack"><span>Model {cfg['model']}</span><span>temperature {cfg['temperature']}</span><span>max tool calls {cfg['max_tool_calls']}</span><span>results per search {cfg['top_k']}</span></div>""", unsafe_allow_html=True)
        with st.expander("System prompt"):
            st.code(cfg["system_prompt"])
    a_model = st.selectbox("Retrieval model used by the tool", list(PRODUCTION_MODELS), index=2, format_func=PRODUCTION_MODELS.get, key="agent_model")
    question = st.text_area("Ask a question about your documents")
    if st.button("Ask the agent", disabled=not question or not (cfg and cfg["configured"])):
        try:
            with st.spinner("The agent is searching and reasoning…"):
                res = api("POST", "/api/u3/agent", json={"question": question, "model_key": a_model})
            st.markdown(res["answer"])
            bad = res["citations"]["invalid"]
            if bad:
                st.warning("Citations that do not match any retrieved chunk: " + ", ".join(f"{b['filename']} #{b['chunk']}" for b in bad))
            st.caption(f"Tool calls: {res['tool_calls']}")
            with st.expander("Tool-call trace"):
                st.json(res["trace"])
            with st.expander("Retrieved sources"):
                for s in res["sources"]:
                    st.markdown(f"**{s['filename']}** · chunk {s['chunk']} · {s['similarity']:.4f}")
                    st.write(s["text"])
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

# ------------------------------------------------------------------ Storage
with tab_store:
    st.subheader("What the vector store holds")
    if st.button("Refresh storage stats"):
        pass
    try:
        s = api("GET", "/api/u3/analytics/storage")
        m = st.columns(5)
        m[0].metric("Documents", s["documents"])
        m[1].metric("Chunks", s["chunks"])
        m[2].metric("Vectors", s["vectors"])
        m[3].metric("Embedding table", s["embedding_table_size"])
        m[4].metric("Embedding indexes", s["embedding_index_size"])
        st.dataframe(pd.DataFrame(s["per_model"]), use_container_width=True)
    except Exception as e:  # noqa: BLE001
        st.warning(f"API not ready: {e}")
