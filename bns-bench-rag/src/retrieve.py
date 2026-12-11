"""Retrieval for BNS-Bench RAG.

All searches return a list of (Document, score), best first.

- dense_search:  Chroma, score = cosine similarity (1 - distance).
- bm25_search:   BM25Okapi over the same chunks, score = BM25 score.
- hybrid_search: dense and BM25 to depth `pool`, fused with Reciprocal Rank
  Fusion (score = sum of 1 / (RRF_K + rank)); each result's metadata carries
  dense_rank and bm25_rank (None if absent from that list). Then:
    * exact-section boost: a query naming "BNS 103" or "section 173 BNSS"
      puts that section's chunk(s) first (metadata boosted=True);
    * optional cross-encoder rerank (config.USE_RERANKER), which falls back to
      plain hybrid with a warning if the model cannot load.

Scores from different searches are on different scales; compare ranks, not
scores, across modes.

Run:  python -m src.retrieve
"""

from __future__ import annotations

import logging
import re
import sys
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src import config
from src.index import bm25_search as bm25_ids_search
from src.index import build_chunks, collection_count, get_vectorstore, load_bm25

logger = logging.getLogger(__name__)

BOOST_SCORE = 1.0  # above any RRF score (max 2 / (RRF_K + 1)), so boosted chunks sort first

# "BNS 103", "BNSS section 173", "BSA s. 63"  /  "section 173 BNSS", "sec. 63 of the BSA"
_SEC = r"(?:sections?|sec\.?|s\.)"
ACT_FIRST_RE = re.compile(rf"\b(BNSS|BNS|BSA)\s*(?:{_SEC}\s*)?(\d{{1,3}}[A-Z]?)\b", re.IGNORECASE)
SECTION_FIRST_RE = re.compile(rf"\b{_SEC}\s*(\d{{1,3}}[A-Z]?)\s*(?:of\s+)?(?:the\s+)?(BNSS|BNS|BSA)\b", re.IGNORECASE)


class IndexNotBuiltError(RuntimeError):
    """Raised when a search needs an index that has not been built yet."""


# --- Cached resources ----------------------------------------------------------

@lru_cache(maxsize=1)
def cached_vectorstore() -> Chroma:
    """Open the persisted Chroma collection once per process."""
    store = get_vectorstore()
    if collection_count(store) == 0:
        cached_vectorstore.cache_clear()  # don't cache an empty store; retry next call
        raise IndexNotBuiltError(
            f"Chroma collection '{config.CHROMA_COLLECTION}' is empty. "
            f"Run `ollama pull {config.EMBED_MODEL}` and `python -m src.index`.")
    return store


@lru_cache(maxsize=1)
def cached_bm25() -> tuple[BM25Okapi, list[str]]:
    """Load the BM25 model and its chunk_ids once per process."""
    if not config.BM25_PATH.exists():
        raise IndexNotBuiltError(f"{config.BM25_PATH.name} is missing. Run `python -m src.index --bm25-only`.")
    return load_bm25()


@lru_cache(maxsize=1)
def chunks_by_id() -> dict[str, Document]:
    """All chunks keyed by chunk_id, built once per process."""
    return {c.metadata["chunk_id"]: c for c in build_chunks()}


@lru_cache(maxsize=1)
def load_reranker():
    """Load the cross-encoder once; return None (and warn) if it cannot load."""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(config.RERANKER_MODEL)
    except Exception as err:  # no internet, no disk, too little RAM, ...
        logger.warning("Reranker %s unavailable (%s); using plain hybrid ranking",
                       config.RERANKER_MODEL, err)
        return None


# --- Single-method searches ----------------------------------------------------------

def dense_search(query: str, k: int = config.TOP_K) -> list[tuple[Document, float]]:
    """Return the top-k (chunk, cosine similarity) pairs for `query`, best first."""
    trimmed = " ".join(query.split()[:config.MAX_QUERY_WORDS])
    if not trimmed:
        return []
    hits = cached_vectorstore().similarity_search_with_score(trimmed, k=k)
    return [(doc, 1.0 - float(distance)) for doc, distance in hits]


def bm25_search(query: str, k: int = config.TOP_K) -> list[tuple[Document, float]]:
    """Return the top-k (chunk, BM25 score) pairs for `query`, best first."""
    model, ids = cached_bm25()
    lookup = chunks_by_id()
    return [(lookup[cid], score) for cid, score in bm25_ids_search(model, ids, query, k=k)]


def fetch_chunks(chunk_ids: list[str]) -> list[Document]:
    """Fetch chunks from Chroma by id (no embedding), in the order given; unknown ids are skipped."""
    if not chunk_ids:
        return []
    got = cached_vectorstore().get(ids=chunk_ids, include=["documents", "metadatas"])
    by_id = {cid: Document(page_content=text, metadata=meta)
             for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"])}
    return [by_id[cid] for cid in chunk_ids if cid in by_id]


# --- Hybrid ---------------------------------------------------------------------

def rrf_fuse(ranked_lists: dict[str, list[str]], rrf_k: int = config.RRF_K) -> list[tuple[str, float, dict]]:
    """Fuse ranked chunk_id lists with RRF; return (chunk_id, score, {list: rank}) best first."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in ranked_lists.items():
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            ranks.setdefault(cid, {})[name] = rank
    order = sorted(scores, key=lambda c: scores[c], reverse=True)
    return [(cid, scores[cid], ranks[cid]) for cid in order]


def explicit_sections(query: str) -> list[tuple[str, str]]:
    """Return new-code references in the query as (act, section_no), e.g. [("BNSS", "173")]."""
    refs = [(a.upper(), s.upper()) for a, s in ACT_FIRST_RE.findall(query)]
    refs += [(a.upper(), s.upper()) for s, a in SECTION_FIRST_RE.findall(query)]
    return list(dict.fromkeys(refs))  # dedupe, keep order


def section_chunk_ids(act: str, section_no: str) -> list[str]:
    """chunk_ids of one section: ["BNS-103"] or ["BNS-2-p1", "BNS-2-p2"]; [] if unknown."""
    base = f"{act}-{section_no}"
    return [cid for cid in chunks_by_id() if cid == base or cid.startswith(base + "-p")]


def missing_explicit_sections(query: str) -> bool:
    """True when `query` names new-code section(s) and none of them exist in the statutes."""
    explicit = explicit_sections(query)
    return bool(explicit) and not any(section_chunk_ids(act, sec) for act, sec in explicit)


def tagged(doc: Document, **extra) -> Document:
    """Copy of `doc` with extra metadata (the cached chunk is never mutated)."""
    return Document(page_content=doc.page_content, metadata={**doc.metadata, **extra})


def apply_section_boost(query: str, results: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
    """Move chunks of any section the query names explicitly to the front."""
    boost_ids = [cid for act, sec in explicit_sections(query) for cid in section_chunk_ids(act, sec)]
    if not boost_ids:
        return results
    by_id = {d.metadata["chunk_id"]: d for d, _ in results}
    front = [(tagged(by_id.get(cid, chunks_by_id()[cid]), boosted=True), BOOST_SCORE) for cid in boost_ids]
    rest = [(d, s) for d, s in results if d.metadata["chunk_id"] not in boost_ids]
    logger.info("exact-section boost: %s", boost_ids)
    return front + rest


def rerank(query: str, results: list[tuple[Document, float]], k: int) -> list[tuple[Document, float]] | None:
    """Rerank with the cross-encoder; None if it is unavailable."""
    model = load_reranker()
    if model is None or not results:
        return None
    scores = model.predict([(query, d.page_content) for d, _ in results])
    order = sorted(zip(results, scores), key=lambda x: float(x[1]), reverse=True)
    return [(tagged(d, rerank_score=float(s)), float(s)) for (d, _), s in order[:k]]


def hybrid_search(query: str, k: int = config.TOP_K, pool: int = config.HYBRID_POOL,
                  use_reranker: bool | None = None,
                  dense_hits: list[tuple[Document, float]] | None = None) -> list[tuple[Document, float]]:
    """Dense + BM25 fused with RRF, exact-section boost, optional rerank; top k, best first.

    Pass `dense_hits` (from dense_search(query, k=pool)) to reuse an embedding
    call the caller already made.
    """
    dense_hits = dense_hits if dense_hits is not None else dense_search(query, k=pool)
    dense_ids = [d.metadata["chunk_id"] for d, _ in dense_hits]
    bm25_ids = [d.metadata["chunk_id"] for d, _ in bm25_search(query, k=pool)]
    lookup = chunks_by_id()
    fused = [(tagged(lookup[cid], dense_rank=r.get("dense"), bm25_rank=r.get("bm25")), score)
             for cid, score, r in rrf_fuse({"dense": dense_ids, "bm25": bm25_ids})]
    if config.USE_RERANKER if use_reranker is None else use_reranker:
        reranked = rerank(query, fused[:pool], k)
        if reranked is not None:
            fused = reranked
    return apply_section_boost(query, fused)[:k]


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Offline checks (no index needed)
    assert explicit_sections("What does BNS 103 say?") == [("BNS", "103")]
    assert explicit_sections("explain section 173 BNSS") == [("BNSS", "173")]
    assert explicit_sections("Sec. 63 of the BSA and BNSS s. 35") == [("BNSS", "35"), ("BSA", "63")]
    assert explicit_sections("IPC 302 murder") == []
    fused = rrf_fuse({"dense": ["a", "b", "c"], "bm25": ["c", "a"]})
    assert [c for c, _, _ in fused] == ["a", "c", "b"] and fused[0][2] == {"dense": 1, "bm25": 2}

    searches = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search}
    width = 40
    for q in ("498A cruelty by husband", "Zero FIR", "punishment for murder", "section 173 BNSS"):
        print(f"\nQ: {q}")
        print("  ".join(f"{name:<{width}}" for name in searches))
        columns = {}
        for name, fn in searches.items():
            try:
                columns[name] = [d.metadata["chunk_id"] + (
                    f" (d{d.metadata.get('dense_rank') or '-'}/b{d.metadata.get('bm25_rank') or '-'})"
                    if name == "hybrid" else "") + (" *boost" if d.metadata.get("boosted") else "")
                    for d, _ in fn(q, k=5)]
            except IndexNotBuiltError:
                columns[name] = ["(dense index not built)"]
        for i in range(5):
            print("  ".join(f"{(col[i] if i < len(col) else ''):<{width}}" for col in columns.values()))
    print("\nretrieve self-test done (hybrid shows dense/BM25 ranks as d<rank>/b<rank>)")
