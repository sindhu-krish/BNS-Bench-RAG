"""Tests for the chunk, BM25 and Chroma indexes.

Build the indexes first:  python -m src.index
Run:                      pytest tests/test_index.py -v
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src import config
from src.index import (bm25_search, build_chunks, check_metadata_types, collection_count,
                       get_vectorstore, load_bm25, section_to_documents, split_section_text,
                       tokenize)


@pytest.fixture(scope="module")
def chunks() -> list[Document]:
    """All chunks, built from sections.json."""
    return build_chunks()


@pytest.fixture(scope="module")
def store():
    """The persisted Chroma collection; fails clearly if it was never built."""
    vs = get_vectorstore()
    if collection_count(vs) == 0:
        pytest.fail(f"Chroma collection '{config.CHROMA_COLLECTION}' is empty. "
                    f"Pull the model (`ollama pull {config.EMBED_MODEL}`) and run "
                    "`python -m src.index`.", pytrace=False)
    return vs


def test_chunk_metadata_complete(chunks: list[Document]) -> None:
    """Every chunk has non-empty act, section_no and title."""
    bad = [c.metadata.get("chunk_id") for c in chunks
           if not all(str(c.metadata.get(k, "")).strip() for k in ("act", "section_no", "title"))]
    assert not bad, f"chunks with empty act/section_no/title: {bad[:10]}"


def test_chunk_metadata_types(chunks: list[Document]) -> None:
    """Every chunk metadata field has a Chroma-compatible scalar value."""
    assert check_metadata_types(chunks) == []


def test_no_duplicate_chunk_ids(chunks: list[Document]) -> None:
    """Every generated chunk_id is unique across the entire corpus."""
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_long_section_splits_at_subsections() -> None:
    """Sections longer than MAX_CHUNK_WORDS split into numbered parts at '(1)'/'(2)' boundaries."""
    long_p1 = "(1) " + " ".join(["murder"] * 900)
    long_p2 = "(2) " + " ".join(["punishment"] * 900)
    parts = split_section_text(f"{long_p1}\n{long_p2}")
    assert len(parts) == 2
    docs = section_to_documents(
        {"act": "BNS", "section_no": "999", "title": "Long test", "chapter": "Chapter I",
         "page_start": 1, "page_end": 2, "text": f"{long_p1}\n{long_p2}"},
        old_equivalent="IPC 999",
    )
    assert [d.metadata["chunk_id"] for d in docs] == ["BNS-999-p1", "BNS-999-p2"]
    assert [d.metadata["part"] for d in docs] == [1, 2]
    assert "Part 1 of 2" in docs[0].page_content and "Part 2 of 2" in docs[1].page_content


def test_bm25_drops_unmatched_query() -> None:
    """A query with zero overlapping statute terms returns an empty list."""
    model, ids = load_bm25()
    assert bm25_search(model, ids, "xyzzyplughnonexistenttoken", k=5) == []


def test_tokenize_keeps_section_letters() -> None:
    """Section numbers with letters stay single tokens."""
    assert tokenize("IPC 498A and BNS 64A, s.304-B") == ["ipc", "498a", "and", "bns", "64a", "s", "304", "b"]


def test_bm25_finds_cheating() -> None:
    """BM25 search for 'section 318 cheating' has BNS-318 in the top 3."""
    if not config.BM25_PATH.exists():
        pytest.fail("bm25.pkl missing; run `python -m src.index --bm25-only`.", pytrace=False)
    model, ids = load_bm25()
    top = [cid for cid, _ in bm25_search(model, ids, "section 318 cheating", k=3)]
    assert "BNS-318" in top, top


def test_bm25_matches_chunks(chunks: list[Document]) -> None:
    """The saved BM25 corpus covers exactly the current chunks (rebuild if this fails)."""
    _, ids = load_bm25()
    assert ids == [c.metadata["chunk_id"] for c in chunks]


def test_chroma_count_equals_chunks(store, chunks: list[Document]) -> None:
    """Chroma holds exactly one vector per chunk."""
    assert collection_count(store) == len(chunks)


def test_dense_finds_murder(store) -> None:
    """Dense search for 'punishment for murder' has BNS-103 in the top 3."""
    top = [d.metadata["chunk_id"] for d, _ in store.similarity_search_with_score("punishment for murder", k=3)]
    assert "BNS-103" in top, top


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
