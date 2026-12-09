"""Streamlit chat UI for BNS-Bench RAG.

Run:  streamlit run app.py
"""

from __future__ import annotations

import logging

import httpx
import ollama
import streamlit as st

from src import config
from src.generate import get_llm
from src.index import OllamaUnavailableError
from src.pipeline import MODES, ask
from src.retrieve import IndexNotBuiltError, cached_vectorstore

logger = logging.getLogger(__name__)

TITLE = "BNS-Bench RAG - BNS/BNSS/BSA Legal Information Assistant"
DISCLAIMER = ("Answers come only from the text of the Bharatiya Nyaya Sanhita, Bharatiya Nagarik "
              "Suraksha Sanhita and Bharatiya Sakshya Adhiniyam. This is legal information, not legal advice.")
OLLAMA_DOWN_MSG = "Cannot reach the local Ollama server. Start Ollama with: ollama serve"
DENSE_MODES = {"dense", "hybrid", "full"}  # modes that need the Chroma index
MODE_HELP = ("full = old-code mapping + date rule + hybrid · dense = embeddings · bm25 = keywords · "
             "hybrid = both fused (RRF) · no_rag = the model alone, no sources (baseline B0)")
DEFAULT_MODE = "full"


@st.cache_resource(show_spinner="Loading the language model...")
def load_llm():
    """Create the chat model once per server process."""
    return get_llm()


@st.cache_resource(show_spinner="Opening the vector index...")
def load_vectorstore():
    """Open the Chroma index once per server process (not cached if it is empty)."""
    return cached_vectorstore()


def init_state() -> None:
    """Create the chat history on first load."""
    st.session_state.setdefault("messages", [])


def sidebar() -> tuple[str, int]:
    """Draw the sidebar; return (mode, top_k)."""
    with st.sidebar:
        st.header("Settings")
        modes = list(MODES)
        mode = st.selectbox("Retrieval mode", modes,
                            index=modes.index(DEFAULT_MODE) if DEFAULT_MODE in modes else 0, help=MODE_HELP)
        top_k = st.slider("Chunks to retrieve (top_k)", 3, 10, config.TOP_K,
                          help=f"The model reads the best {config.MAX_SOURCES}; all are listed under Sources.")
        st.caption(f"LLM: `{config.LLM_MODEL}`")
        st.caption(f"Embeddings: `{config.EMBED_MODEL}`")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    return mode, top_k


def render_sources(retrieved: list[dict]) -> None:
    """List each retrieved chunk with its metadata and full text."""
    if not retrieved:
        return
    with st.expander("Sources"):
        for r in retrieved:
            pages = f"p.{r['page_start']}" if r["page_start"] == r["page_end"] else f"pp.{r['page_start']}-{r['page_end']}"
            debug = ""
            if "dense_rank" in r or "bm25_rank" in r:
                debug = f" · dense rank {r.get('dense_rank') or '-'} · BM25 rank {r.get('bm25_rank') or '-'}"
            if r.get("boosted"):
                debug += " · exact-section match"
            if r.get("mapped"):
                debug += " · mapped from old code"
            st.markdown(f"**{r['act']} Section {r['section_no']} - {r['title']}**  \n"
                        f"{pages} · score {r['score']:.3f}{debug} · `{r['chunk_id']}`")
            st.text(r["text"])
            st.divider()


def render_answer(result: dict) -> None:
    """Show an answer with citation badges, latency and the sources expander."""
    st.markdown(result["answer"])
    if result.get("abstained"):
        st.badge("Abstained", color="gray")
    elif result["citations"]:
        cols = st.columns(len(result["citations"]) + 1)
        for col, cite in zip(cols, result["citations"]):
            with col:
                st.badge(cite["citation"], color="blue")
    meta = f"{result['latency_ms']} ms · mode: {result['mode']}"
    if result.get("confidence") is not None:
        meta += f" · confidence {result['confidence']:.3f} (threshold {config.ABSTAIN_THRESHOLD})"
    st.caption(meta)
    render_sources(result["retrieved"])


def render_history() -> None:
    """Replay the chat so far."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            elif "result" in msg:
                render_answer(msg["result"])
            else:
                st.error(msg["content"])


def run_question(question: str, mode: str, top_k: int) -> tuple[dict | None, str]:
    """Call the pipeline; return (result, "") or (None, friendly error message)."""
    try:
        load_llm()
        if mode in DENSE_MODES:
            load_vectorstore()
        return ask(question, mode=mode, top_k=top_k), ""
    except (httpx.ConnectError, OllamaUnavailableError) as err:
        logger.warning("Ollama unavailable: %s", err)
        return None, OLLAMA_DOWN_MSG
    except IndexNotBuiltError as err:
        return None, f"The search index is not built yet. {err}"
    except ollama.ResponseError as err:
        return None, f"Ollama returned an error: {err.error}. Check the model is pulled with `ollama list`."
    except Exception as err:  # keep the chat usable whatever goes wrong
        logger.exception("pipeline failed")
        return None, f"Something went wrong: {err}"


def main() -> None:
    """Render the page and handle one chat turn."""
    st.set_page_config(page_title="BNS-Bench RAG", page_icon="⚖️")
    st.title(TITLE)
    st.caption(DISCLAIMER)
    init_state()
    mode, top_k = sidebar()
    render_history()

    question = st.chat_input("Ask about BNS, BNSS or BSA...")
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the statutes..."):
            result, error = run_question(question, mode, top_k)
        if result:
            render_answer(result)
            st.session_state.messages.append({"role": "assistant", "result": result})
        else:
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error})


if __name__ == "__main__":
    main()
