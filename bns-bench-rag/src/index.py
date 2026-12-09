"""Chunking and vector indexing for BNS-Bench RAG.

Chunking: one statute section = one chunk. Sections longer than
config.MAX_CHUNK_WORDS are split at sub-section boundaries "(1)", "(2)", ...
and each part keeps the section's metadata plus `part`. Every chunk's text
starts with a header line such as
"[BNS Section 103 - Punishment for murder | Chapter VI]" so the embedding
carries the act, section and chapter.

Indexing: chunks are embedded with Ollama (config.EMBED_MODEL) into a
persistent Chroma collection, using chunk_id as the document id. A normal run
only embeds chunks whose id is not stored yet; --rebuild drops the collection
and re-embeds everything (use it after changing the parser or chunking).

BM25: the same chunks, tokenised (see tokenize()), are saved to
config.BM25_PATH; load_bm25() rebuilds the BM25Okapi model from that file.

Run:  python -m src.index [--rebuild | --bm25-only]
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import ollama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src import config

logger = logging.getLogger(__name__)

# A new numbered sub-section at the start of a line: "(1)", "(12)".
SUBSECTION_RE = re.compile(r"\n(?=\(\d+\)\s)")
PARAGRAPH_RE = re.compile(r"\n")


def load_sections(path: Path = config.SECTIONS_JSON) -> list[dict]:
    """Load the parsed section records written by src.ingest."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_old_equivalents(db_path: Path = config.MAPPING_DB) -> dict[tuple[str, str], str]:
    """Return {(new_act, new_section): "IPC 302; IPC 300"} from mapping.db, or {} if absent."""
    if not db_path.exists():
        logger.warning("%s not found; old_equivalent will be empty", db_path)
        return {}
    found: dict[tuple[str, str], list[str]] = defaultdict(list)
    with sqlite3.connect(db_path) as conn:
        for old_act, old_sec, new_act, new_sec in conn.execute(
                "SELECT old_act, old_section, new_act, new_section FROM section_map"):
            ref = f"{old_act} {old_sec}"
            if ref not in found[(new_act, new_sec)]:
                found[(new_act, new_sec)].append(ref)
    return {key: "; ".join(refs) for key, refs in found.items()}


def word_count(text: str) -> int:
    """Number of whitespace-separated words in `text`."""
    return len(text.split())


def pack_pieces(pieces: list[str], max_words: int) -> list[str]:
    """Greedily join consecutive pieces into groups of at most `max_words` words."""
    groups: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and word_count("\n".join(current + [piece])) > max_words:
            groups.append("\n".join(current))
            current = []
        current.append(piece)
    if current:
        groups.append("\n".join(current))
    return groups


def split_section_text(text: str, max_words: int = config.MAX_CHUNK_WORDS) -> list[str]:
    """Split a long section at sub-section boundaries; short sections stay whole.

    Falls back to paragraph boundaries when a section has no "(1)", "(2)" markers.
    """
    if word_count(text) <= max_words:
        return [text]
    pieces = [p.strip() for p in SUBSECTION_RE.split(text) if p.strip()]
    if len(pieces) == 1:
        pieces = [p.strip() for p in PARAGRAPH_RE.split(text) if p.strip()]
    return pack_pieces(pieces, max_words)


def chunk_header(section: dict, part: int, total: int) -> str:
    """Build the context line prepended to a chunk's text."""
    header = f"[{section['act']} Section {section['section_no']} - {section['title']} | {section['chapter']}"
    if total > 1:
        header += f" | Part {part} of {total}"
    return header + "]"


def chunk_id(section: dict, part: int, total: int) -> str:
    """Return "BNS-103", or "BNS-2-p2" for the second part of a split section."""
    base = f"{section['act']}-{section['section_no']}"
    return base if total == 1 else f"{base}-p{part}"


def section_to_documents(section: dict, old_equivalent: str) -> list[Document]:
    """Turn one section record into one or more chunk Documents."""
    parts = split_section_text(section["text"])
    docs: list[Document] = []
    for part, body in enumerate(parts, start=1):
        metadata: dict[str, str | int | float] = {
            "chunk_id": chunk_id(section, part, len(parts)),
            "act": section["act"],
            "section_no": section["section_no"],
            "title": section["title"],
            "chapter": section["chapter"],
            "page_start": int(section["page_start"]),
            "page_end": int(section["page_end"]),
            "old_equivalent": old_equivalent,
            "part": part,
        }
        text = f"{chunk_header(section, part, len(parts))}\n{body}"
        docs.append(Document(page_content=text, metadata=metadata))
    return docs


def build_chunks(sections_path: Path = config.SECTIONS_JSON,
                 db_path: Path = config.MAPPING_DB) -> list[Document]:
    """Build every chunk Document from sections.json (+ mapping.db if present)."""
    old_map = load_old_equivalents(db_path)
    chunks: list[Document] = []
    for section in load_sections(sections_path):
        key = (section["act"], section["section_no"])
        chunks.extend(section_to_documents(section, old_map.get(key, "")))
    logger.info("built %d chunks", len(chunks))
    return chunks


def check_metadata_types(chunks: list[Document]) -> list[str]:
    """Return chunk_ids whose metadata has values ChromaDB would reject."""
    return [c.metadata.get("chunk_id", "?") for c in chunks
            if any(not isinstance(v, (str, int, float)) or v is None for v in c.metadata.values())]


def log_chunk_stats(chunks: list[Document]) -> None:
    """Log chunk count and word-length stats, and check ids and metadata types."""
    lengths = [word_count(d.page_content) for d in chunks]
    split = sorted({d.metadata["chunk_id"].rsplit("-p", 1)[0] for d in chunks if d.metadata["part"] > 1})
    logger.info("chunks: %d (avg %.1f words, max %d; split sections: %s)",
                len(chunks), sum(lengths) / len(lengths), max(lengths), split or "none")
    ids = [d.metadata["chunk_id"] for d in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk_id"
    assert not check_metadata_types(chunks), "metadata has non-scalar values"


# --- BM25 keyword index ----------------------------------------------------------

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumerics; "498A" and "64A" stay one token."""
    return TOKEN_RE.findall(text.lower())


def build_bm25(chunks: list[Document] | None = None, path: Path = config.BM25_PATH) -> BM25Okapi:
    """Tokenise the chunks, save corpus + chunk_ids to `path`, and return the BM25 model."""
    chunks = chunks if chunks is not None else build_chunks()
    corpus = [tokenize(c.page_content) for c in chunks]
    ids = [c.metadata["chunk_id"] for c in chunks]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump({"chunk_ids": ids, "corpus": corpus}, fh)
    logger.info("BM25: saved %d tokenised chunks to %s", len(ids), path)
    return BM25Okapi(corpus)


def load_bm25(path: Path = config.BM25_PATH) -> tuple[BM25Okapi, list[str]]:
    """Load the saved corpus and return (BM25 model, chunk_ids in corpus order)."""
    with path.open("rb") as fh:
        data = pickle.load(fh)
    return BM25Okapi(data["corpus"]), data["chunk_ids"]


def bm25_search(bm25: BM25Okapi, chunk_ids: list[str], query: str, k: int = config.TOP_K) -> list[tuple[str, float]]:
    """Return the top-k (chunk_id, BM25 score) pairs for a query, best first.

    Chunks scoring 0 share no query term and are dropped, so a query whose
    words never occur in the statutes returns [] instead of arbitrary chunks.
    """
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(chunk_ids[i], float(scores[i])) for i in top if scores[i] > 0]


# --- Vector index ---------------------------------------------------------------

class OllamaUnavailableError(RuntimeError):
    """Raised when the Ollama server or the embedding model cannot be reached."""


def get_embeddings() -> OllamaEmbeddings:
    """Return the Ollama embedding client configured in config.py."""
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL,
                            client_kwargs={"timeout": config.OLLAMA_TIMEOUT})


def get_vectorstore() -> Chroma:
    """Open the persisted Chroma collection (created empty if absent); never embeds anything."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata=config.CHROMA_METADATA,
    )


def collection_count(store: Chroma) -> int:
    """Number of chunks stored in the collection."""
    return store._collection.count()


def existing_ids(store: Chroma, ids: list[str]) -> set[str]:
    """Return which of `ids` are already stored in the collection."""
    return set(store.get(ids=ids, include=[])["ids"]) if ids else set()


def add_batch(store: Chroma, batch: list[Document]) -> None:
    """Embed and upsert one batch, retrying once if Ollama times out."""
    ids = [d.metadata["chunk_id"] for d in batch]
    for attempt in (1, 2):
        try:
            store.add_documents(batch, ids=ids)
            return
        except httpx.TimeoutException:
            if attempt == 2:
                raise
            logger.warning("Ollama timed out on batch starting %s; retrying once", ids[0])
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Cannot reach Ollama at {config.OLLAMA_URL}. Start it with `ollama serve`.") from exc
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise OllamaUnavailableError(
                    f"Embedding model '{config.EMBED_MODEL}' is not pulled. "
                    f"Run `ollama pull {config.EMBED_MODEL}`.") from exc
            raise


def batches(items: list[Document], size: int) -> list[list[Document]]:
    """Split `items` into consecutive lists of at most `size`."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def build_index(rebuild: bool = False, batch_size: int = config.EMBED_BATCH_SIZE) -> Chroma:
    """Embed all chunks into Chroma. Skips chunk_ids already stored unless `rebuild`."""
    store = get_vectorstore()
    if rebuild:
        logger.info("--rebuild: deleting collection %s", config.CHROMA_COLLECTION)
        store.delete_collection()
        store = get_vectorstore()
    chunks = build_chunks()
    log_chunk_stats(chunks)
    stored = existing_ids(store, [c.metadata["chunk_id"] for c in chunks])
    todo = [c for c in chunks if c.metadata["chunk_id"] not in stored]
    logger.info("%d chunks already indexed, %d to embed", len(stored), len(todo))
    for batch in tqdm(batches(todo, batch_size), desc="embedding", unit="batch"):
        add_batch(store, batch)
    logger.info("collection %s now holds %d chunks", config.CHROMA_COLLECTION, collection_count(store))
    return store


def show_search(store: Chroma, query: str, k: int = 3) -> None:
    """Log the top-k chunk_ids and cosine distances (lower = closer) for a query."""
    logger.info("\nQ: %s", query)
    for doc, score in store.similarity_search_with_score(query, k=k):
        logger.info("  %-12s distance=%.4f  %s", doc.metadata["chunk_id"], score, doc.metadata["title"][:60])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags."""
    parser = argparse.ArgumentParser(description="Build the BNS-Bench RAG vector index.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rebuild", action="store_true",
                       help="delete the Chroma collection and re-embed every chunk")
    group.add_argument("--bm25-only", action="store_true",
                       help="rebuild only the BM25 index (no Ollama needed)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request drowns tqdm
    args = parse_args()
    build_bm25()  # always rebuilt: it takes about a second
    model, bm25_ids = load_bm25()
    for q in ("section 318 cheating", "IPC 498A cruelty", "anticipatory bail"):
        logger.info("BM25 %-24r -> %s", q, [f"{cid} ({s:.1f})" for cid, s in bm25_search(model, bm25_ids, q, k=3)])
    if args.bm25_only:
        sys.exit(0)
    try:
        vs = build_index(rebuild=args.rebuild)
    except OllamaUnavailableError as err:
        logger.error("%s", err)
        sys.exit(1)
    logger.info("count: %d", collection_count(vs))
    reloaded = get_vectorstore()  # loads from disk, no re-embedding
    assert collection_count(reloaded) == collection_count(vs)
    for q in ("punishment for murder",
              "cheating and dishonestly inducing delivery of property",
              "how to register an FIR"):
        show_search(reloaded, q)
    logger.info("index self-test OK")
