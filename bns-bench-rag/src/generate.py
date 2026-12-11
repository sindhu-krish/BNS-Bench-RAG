"""Grounded answer generation for BNS-Bench RAG.

The LLM only writes the answer text. Citations are built here in code from
the source chunks' metadata, never by the model, so a citation can only point
at a section that was actually retrieved. If the answer names section numbers
and none of them is among the sources (e.g. the model recalls "Section 302"
from the old IPC), the answer is treated as ungrounded and replaced by the
abstain message.

Run:  python -m src.generate
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src import config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a legal information assistant for India's BNS, BNSS and BSA. "
    "Answer ONLY using the numbered sources below. If the sources do not contain "
    f"the answer, reply exactly: {config.ABSTAIN_MESSAGE}. Mention the section "
    "number you used. Do not give legal advice. Answer in under 120 words."
)


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    """Return the chat model configured in config.py (created once per process)."""
    return ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_URL,
                      temperature=config.TEMPERATURE, num_ctx=config.NUM_CTX,
                      num_predict=config.MAX_ANSWER_TOKENS)


def strip_header(text: str) -> str:
    """Drop the "[BNS Section 103 - ... | Chapter VI]" line that index.py prepends."""
    return text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text


def truncate_words(text: str, max_words: int) -> str:
    """Cut `text` to at most `max_words` words, marking the cut with '...'."""
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " ..."


def source_label(doc: Document) -> str:
    """Return "BNS Section 103 - Punishment for murder" for a chunk."""
    m = doc.metadata
    return f"{m['act']} Section {m['section_no']} - {m['title']}"


def format_sources(chunks: list[Document]) -> str:
    """Number the chunks [1], [2], ... with an even share of the word budget each."""
    budget = config.MAX_SOURCE_WORDS // max(len(chunks), 1)
    return "\n\n".join(
        f"[{i}] {source_label(doc)}: {truncate_words(strip_header(doc.page_content), budget)}"
        for i, doc in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[Document], notes: list[str] | None = None) -> list:
    """Return the system + user messages; `notes` (e.g. section mappings) go before the sources."""
    note_block = "\n".join(notes) + "\n\n" if notes else ""
    q = truncate_words(question, config.MAX_QUESTION_WORDS)
    user = f"{note_block}Sources:\n{format_sources(chunks)}\n\nQuestion: {q}"
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)]


def is_abstention(text: str) -> bool:
    """True if the model said the sources do not contain the answer."""
    return config.ABSTAIN_MESSAGE.lower() in text.lower()


def mentions_section(text: str, section_no: str) -> bool:
    """True if `section_no` (e.g. '103', '64A') appears as a whole number in `text`."""
    return re.search(rf"(?<![\d(]){re.escape(section_no)}(?![\dA-Za-z)])", text, re.IGNORECASE) is not None


SECTION_MENTION_RE = re.compile(r"\b(?:sections?|sec\.?|s\.)\s*(\d{1,3}[A-Z]?)\b", re.IGNORECASE)


def mentioned_sections(text: str) -> list[str]:
    """Section numbers the answer names explicitly ("Section 103", "Sec. 64A")."""
    return [m.upper() for m in SECTION_MENTION_RE.findall(text)]


def unsupported_sections(text: str, chunks: list[Document], also_known: set[str] | None = None) -> list[str]:
    """Sections named in the answer that are not among the sources (or in `also_known`)."""
    known = {d.metadata["section_no"].upper() for d in chunks} | {s.upper() for s in also_known or set()}
    return sorted({s for s in mentioned_sections(text) if s not in known})


def format_citation(meta: dict) -> str:
    """Return "[BNS Sec 103, p.47]"."""
    return f"[{meta['act']} Sec {meta['section_no']}, p.{meta['page_start']}]"


def build_citations(answer_text: str, chunks: list[Document]) -> list[dict]:
    """Cite every source whose section number the answer mentions, else the top-1 source."""
    cited = [d for d in chunks if mentions_section(answer_text, d.metadata["section_no"])] or chunks[:1]
    citations: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for doc in cited:
        m = doc.metadata
        key = (m["act"], m["section_no"])
        if key in seen:  # two parts of one split section -> one citation
            continue
        seen.add(key)
        citations.append({"act": m["act"], "section_no": m["section_no"], "title": m["title"],
                          "page_start": m["page_start"], "citation": format_citation(m)})
    return citations


def abstain_result(used: list[str], raw_answer: str = "") -> dict:
    """The fixed reply when the sources do not answer the question.

    raw_answer keeps whatever the LLM said ("" if it was never called), for evaluation.
    """
    return {"answer": config.ABSTAIN_REPLY, "citations": [], "used_chunks": used, "abstained": True,
            "raw_answer": raw_answer}


def answer(question: str, chunks: list[Document], notes: list[str] | None = None,
           old_sections: set[str] | None = None) -> dict:
    """Answer `question` from the top chunks; returns {answer, citations, used_chunks}.

    notes:        extra prompt lines, e.g. "IPC 420 corresponds to BNS 318(4)."
    old_sections: old-code section numbers from the question ("420"); the answer
                  may name these without being treated as ungrounded.
    """
    sources = chunks[:config.MAX_SOURCES]
    used = [d.metadata["chunk_id"] for d in sources]
    if not sources:
        return abstain_result(used)
    messages = build_messages(question, sources, notes)
    prompt_words = sum(len(m.content.split()) for m in messages)
    start = time.perf_counter()
    reply = get_llm().invoke(messages).content.strip()
    logger.info("prompt: %d words; generation: %.2f s", prompt_words, time.perf_counter() - start)
    if not reply or is_abstention(reply):
        return abstain_result(used, reply)
    named = mentioned_sections(reply)
    unsupported = unsupported_sections(reply, sources, old_sections)
    if named and len(unsupported) == len(set(named)):
        # The answer rests only on sections we never gave it: not grounded.
        logger.warning("answer names only sections not in the sources %s; abstaining. Reply was: %r",
                       unsupported, reply)
        return abstain_result(used, reply)
    if unsupported:
        logger.warning("answer also names sections not in the sources: %s", unsupported)
    citations = build_citations(reply, sources)
    cite_line = "Sources: " + " ".join(c["citation"] for c in citations)
    return {"answer": f"{reply}\n\n{cite_line}\n\n{config.ANSWER_FOOTER}",
            "citations": citations, "used_chunks": used, "abstained": False, "raw_answer": reply}


NO_RAG_SYSTEM_PROMPT = (
    "You are a legal information assistant for India's BNS, BNSS and BSA. "
    "Mention the section number you rely on. Do not give legal advice. "
    "Answer in under 120 words."
)


def answer_without_sources(question: str) -> dict:
    """B0 baseline: ask the LLM with no retrieved sources and no citations."""
    q = truncate_words(question, config.MAX_QUESTION_WORDS)
    messages = [SystemMessage(content=NO_RAG_SYSTEM_PROMPT), HumanMessage(content=q)]
    start = time.perf_counter()
    reply = get_llm().invoke(messages).content.strip()
    logger.info("no_rag generation: %.2f s", time.perf_counter() - start)
    return {"answer": reply, "citations": [], "used_chunks": [], "abstained": is_abstention(reply),
            "raw_answer": reply}


def top_chunks_for_selftest(question: str, k: int = config.MAX_SOURCES) -> list[Document]:
    """Top-k chunks from Chroma; falls back to BM25 if the Chroma index is empty."""
    from src.index import bm25_search, build_chunks, collection_count, get_vectorstore, load_bm25

    store = get_vectorstore()
    if collection_count(store) > 0:
        return store.similarity_search(question, k=k)
    logger.warning("Chroma collection is empty (is %s pulled and the index built?); "
                   "using BM25 for this self-test", config.EMBED_MODEL)
    model, ids = load_bm25()
    by_id = {c.metadata["chunk_id"]: c for c in build_chunks()}
    return [by_id[cid] for cid, _ in bm25_search(model, ids, question, k=k)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    q = "What is the punishment for murder?"
    top = top_chunks_for_selftest(q)
    logger.info("retrieved: %s", [d.metadata["chunk_id"] for d in top])
    result = answer(q, top)
    logger.info("\nQ: %s\n\n%s\n\n%s", q, result["answer"],
                json.dumps({k: v for k, v in result.items() if k != "answer"}, ensure_ascii=False, indent=2))
    # Offline checks of the citation logic (no LLM call).
    fake = [Document(page_content="x", metadata={"chunk_id": "BNS-103", "act": "BNS", "section_no": "103",
                                                  "title": "Punishment for murder", "page_start": 47})]
    assert build_citations("Under Section 103, death or life.", fake)[0]["citation"] == "[BNS Sec 103, p.47]"
    assert unsupported_sections("Under Section 302 IPC ...", fake) == ["302"]
    assert unsupported_sections("Section 103 (1) applies", fake) == []
    assert not mentions_section("sub-section (1) applies", "1")
    logger.info("generate self-test OK")
