"""End-to-end question answering for BNS-Bench RAG.

ask(question, mode) runs one retrieval mode plus generation and returns a
uniform result dict. Each mode is a function registered in MODES; adding
"bm25", "hybrid" or "full" later means writing one function and registering
it, with no change to ask()'s signature.

Modes implemented:
- "dense":  Chroma dense retrieval -> grounded answer.
- "bm25":   BM25 keyword retrieval -> grounded answer.
- "hybrid": dense + BM25 fused with RRF, exact-section boost, optional
            reranker -> grounded answer.
- "full":   router first: old IPC/CrPC/IEA references are mapped and those
            new sections go first in the context (with "IPC 420 corresponds
            to BNS 318(4)." in the prompt), hybrid fills the rest; offences
            before the cutoff get the old-law note. If confidence (1.0 for a
            mapped section, else the top reranker score or top dense cosine
            similarity) is below config.ABSTAIN_THRESHOLD, the LLM is skipped
            and config.ABSTAIN_REPLY is returned with abstained=True.
- "no_rag": the LLM alone, no sources (baseline B0).

Run:  python -m src.pipeline
"""

from __future__ import annotations

import logging
import sys
import time
import urllib.error
from typing import Callable

import httpx
import ollama
from langchain_core.documents import Document

from src import config
from src.generate import abstain_result, answer, answer_without_sources, strip_header
from src.index import OllamaUnavailableError
from src.retrieve import (IndexNotBuiltError, bm25_search, dense_search, fetch_chunks, hybrid_search,
                          missing_explicit_sections, section_chunk_ids, tagged)
from src.router import mapping_notes, route

logger = logging.getLogger(__name__)

# A mode takes (question, top_k) and returns (generation result, retrieved list).
ModeFn = Callable[[str, int], tuple[dict, list[dict]]]
# A search takes (query, k=...) and returns [(Document, score)], best first.
SearchFn = Callable[..., list[tuple[Document, float]]]
MODES: dict[str, ModeFn] = {}


def register_mode(name: str) -> Callable[[ModeFn], ModeFn]:
    """Decorator that adds a mode function to MODES under `name`."""
    def wrap(fn: ModeFn) -> ModeFn:
        MODES[name] = fn
        return fn
    return wrap


DEBUG_KEYS: tuple[str, ...] = ("dense_rank", "bm25_rank", "boosted", "rerank_score", "mapped")
MAPPED_SCORE = 1.0  # mapped sections are placed first, ahead of any retrieval score


def retrieved_entry(doc: Document, score: float) -> dict:
    """Describe one retrieved chunk: id, score, citation fields, text and any debug ranks."""
    m = doc.metadata
    entry = {"chunk_id": m["chunk_id"], "score": round(score, 4), "act": m["act"],
             "section_no": m["section_no"], "title": m["title"], "page_start": m["page_start"],
             "page_end": m["page_end"], "text": strip_header(doc.page_content)}
    entry.update({k: m[k] for k in DEBUG_KEYS if k in m})
    return entry


def retrieve_and_answer(search: SearchFn, question: str, top_k: int) -> tuple[dict, list[dict]]:
    """Run one search function, then answer from its best chunks."""
    hits = search(question, k=top_k)
    return answer(question, [d for d, _ in hits]), [retrieved_entry(d, s) for d, s in hits]


@register_mode("dense")
def run_dense(question: str, top_k: int) -> tuple[dict, list[dict]]:
    """Dense retrieval (Chroma, bge-m3), then a grounded answer."""
    return retrieve_and_answer(dense_search, question, top_k)


@register_mode("bm25")
def run_bm25(question: str, top_k: int) -> tuple[dict, list[dict]]:
    """BM25 keyword retrieval, then a grounded answer."""
    return retrieve_and_answer(bm25_search, question, top_k)


@register_mode("hybrid")
def run_hybrid(question: str, top_k: int) -> tuple[dict, list[dict]]:
    """Dense + BM25 fused with RRF (+ exact-section boost, optional rerank), then an answer."""
    return retrieve_and_answer(hybrid_search, question, top_k)


def mapped_chunks(plan: dict) -> list[Document]:
    """Chunks of the new sections that the query's old references map to, fetched by chunk_id."""
    ids = [cid for row in plan["mapped_sections"]
           for cid in section_chunk_ids(row["new_act"], row["new_section"])]
    return [tagged(d, mapped=True) for d in fetch_chunks(list(dict.fromkeys(ids)))]


def with_old_law_note(result: dict, plan: dict) -> dict:
    """Prepend the old-law note when the offence predates the cutoff (never to an abstention)."""
    if plan["applicable_code"] == "old" and not result.get("abstained"):
        result = {**result, "answer": f"{config.OLD_LAW_NOTE}\n\n{result['answer']}"}
    return result


def confidence_of(plan: dict, dense_hits: list[tuple[Document, float]],
                  fused: list[tuple[Document, float]]) -> tuple[float, str]:
    """Return (confidence, what it is based on) for the full mode.

    1.0 if the router mapped an old section; else the top reranker score if the
    reranker ran; else the top dense cosine similarity (1 - cosine distance).
    """
    if plan["mapped_sections"]:
        return 1.0, "mapped"
    rerank_scores = [d.metadata["rerank_score"] for d, _ in fused if "rerank_score" in d.metadata]
    if rerank_scores:
        return max(rerank_scores), "reranker"
    return (dense_hits[0][1] if dense_hits else 0.0), "dense"


def retrieve_full(question: str, top_k: int) -> tuple[dict, list[tuple[Document, float]], float, str]:
    """Retrieval half of full mode: (route plan, ordered hits, confidence, confidence source)."""
    plan = route(question)
    first = [(d, MAPPED_SCORE) for d in mapped_chunks(plan)]
    first_ids = {d.metadata["chunk_id"] for d, _ in first}
    dense_hits = dense_search(question, k=config.HYBRID_POOL)
    fused = hybrid_search(question, k=top_k, dense_hits=dense_hits)
    fill = [(d, s) for d, s in fused if d.metadata["chunk_id"] not in first_ids]
    hits = (first + fill)[:max(top_k, len(first))]
    confidence, source = confidence_of(plan, dense_hits, fused)
    return plan, hits, confidence, source


@register_mode("full")
def run_full(question: str, top_k: int) -> tuple[dict, list[dict]]:
    """Route, retrieve, abstain if confidence is low, else answer and apply the temporal rule."""
    plan = route(question)
    if missing_explicit_sections(question) and not plan["mapped_sections"]:
        result = abstain_result([])
        result.update(route=plan, confidence=0.0, confidence_source="unknown_section")
        return result, []
    plan, hits, confidence, source = retrieve_full(question, top_k)
    retrieved = [retrieved_entry(d, s) for d, s in hits]
    if confidence < config.ABSTAIN_THRESHOLD:
        logger.info("abstaining before the LLM: %s confidence %.3f < %.3f",
                    source, confidence, config.ABSTAIN_THRESHOLD)
        result = abstain_result([d.metadata["chunk_id"] for d, _ in hits[:config.MAX_SOURCES]])
    else:
        result = answer(question, [d for d, _ in hits], notes=mapping_notes(plan),
                        old_sections={sec for _, sec in plan["old_refs"]})
        result = with_old_law_note(result, plan)
    result.update(route=plan, confidence=round(confidence, 4), confidence_source=source)
    return result, retrieved


@register_mode("no_rag")
def run_no_rag(question: str, top_k: int) -> tuple[dict, list[dict]]:
    """Baseline B0: the LLM answers from its own memory, nothing retrieved."""
    return answer_without_sources(question), []


def ask(question: str, mode: str = "dense", top_k: int = config.TOP_K) -> dict:
    """Answer `question` with the given mode.

    Returns {question, answer, citations, retrieved, latency_ms, mode,
    abstained, confidence, route}, where retrieved lists the top_k chunks as
    {chunk_id, score, act, section_no, title, page_start, page_end, text}
    (empty for no_rag), the LLM sees only the best config.MAX_SOURCES of them,
    and confidence and route are set in full mode only (else None).
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {sorted(MODES)}")
    if not isinstance(question, str) or not question.strip():
        return {"question": question if isinstance(question, str) else "",
                "answer": config.EMPTY_QUERY_REPLY, "citations": [], "retrieved": [],
                "latency_ms": 0, "mode": mode, "abstained": True, "raw_answer": "",
                "confidence": 0.0 if mode == "full" else None, "route": None}
    start = time.perf_counter()
    try:
        result, retrieved = MODES[mode](question, top_k)
    except (httpx.ConnectError, httpx.TimeoutException, ConnectionError, TimeoutError,
            urllib.error.URLError, ollama.ResponseError, OllamaUnavailableError) as err:
        logger.warning("Ollama unreachable/error in mode %s: %s", mode, err)
        msg = str(err) if isinstance(err, OllamaUnavailableError) else f"{config.OLLAMA_UNREACHABLE_REPLY} ({err})"
        return {"question": question, "answer": msg, "citations": [], "retrieved": [],
                "latency_ms": round((time.perf_counter() - start) * 1000), "mode": mode,
                "abstained": True, "raw_answer": msg, "confidence": 0.0 if mode == "full" else None,
                "route": None, "error": str(err)}
    latency_ms = round((time.perf_counter() - start) * 1000)
    return {"question": question, "answer": result["answer"], "citations": result["citations"],
            "retrieved": retrieved, "latency_ms": latency_ms, "mode": mode,
            "abstained": bool(result.get("abstained", False)),
            "raw_answer": result.get("raw_answer", result["answer"]),
            "confidence": result.get("confidence"), "route": result.get("route")}


def table_row(question: str, mode: str) -> str:
    """Run one question and format it as a compact table row (errors shown inline)."""
    try:
        r = ask(question, mode)
        top = r["retrieved"][0]["chunk_id"] if r["retrieved"] else "-"
        text = " ".join(r["answer"].split())[:80]
        latency = f"{r['latency_ms']} ms"
    except IndexNotBuiltError as err:
        top, text, latency = "-", f"ERROR: {err}"[:80], "-"
    return f"{question[:44]:<44} | {mode:<6} | {top:<10} | {text:<80} | {latency}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    questions = [
        "Punishment for murder?",
        "What is the punishment for cheating?",
        "Where can a Zero FIR be filed?",
        "Is an electronic record admissible as evidence?",
        "What is the punishment for theft?",
    ]
    rows = [f"{'question':<44} | {'mode':<6} | {'top chunk':<10} | {'answer (first 80 chars)':<80} | latency",
            "-" * 170]
    for q in questions:
        for m in ("dense", "no_rag"):
            rows.append(table_row(q, m))
    print("\n".join(rows))  # the table is this self-test's output
    try:
        ask("x", mode="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mode should raise ValueError")
