"""Central configuration for BNS-Bench RAG.

Every path, model name and threshold used by the project lives here.
Other modules must import from this file instead of hard-coding values.
"""

from __future__ import annotations

import logging
from pathlib import Path

# --- Paths -----------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHROMA_DIR: Path = DATA_DIR / "chroma"
SECTIONS_JSON: Path = PROCESSED_DIR / "sections.json"
MAPPING_CSV: Path = PROCESSED_DIR / "mapping.csv"  # hand-curated source of truth
MAPPING_DB: Path = PROCESSED_DIR / "mapping.db"    # built from MAPPING_CSV
BM25_PATH: Path = PROCESSED_DIR / "bm25.pkl"       # tokenised corpus + chunk_ids
STYLE_CSS: Path = BASE_DIR / "assets" / "style.css"  # Streamlit UI stylesheet (app.py)
ACT_FILES: dict[str, str] = {"BNS": "BNS.pdf", "BNSS": "BNSS.pdf", "BSA": "BSA.pdf"}

# --- Evaluation paths -------------------------------------------------------
EVAL_DIR: Path = BASE_DIR / "eval"
GOLD_CSV: Path = EVAL_DIR / "gold_set.csv"
EVAL_RESULTS_DIR: Path = EVAL_DIR / "results"
SUMMARY_CSV: Path = EVAL_RESULTS_DIR / "summary.csv"
STATS_CSV: Path = EVAL_RESULTS_DIR / "stats.csv"
FAITH_CSV: Path = EVAL_RESULTS_DIR / "faithfulness.csv"
HUMAN_CSV: Path = EVAL_DIR / "human_check.csv"
THRESHOLD_CSV: Path = EVAL_RESULTS_DIR / "threshold_tuning.csv"
CITATION_PNG: Path = EVAL_RESULTS_DIR / "citation_accuracy_by_mode.png"
CATEGORY_PNG: Path = EVAL_RESULTS_DIR / "full_hit5_by_category.png"
CONFIG_PY: Path = Path(__file__).resolve()

# --- Models (served by Ollama) ----------------------------------------------
LLM_MODEL: str = "qwen2.5:1.5b-instruct-q4_K_M"
EMBED_MODEL: str = "bge-m3"
# Faithfulness judge. Only the generator model passed the calibration check
# (python -m eval.faithfulness --check) among locally installed models, so it
# judges its own answers (self-evaluation bias). Prefer a larger model, e.g.
# "qwen2.5:3b" after `ollama pull qwen2.5:3b`, once it passes --check.
JUDGE_MODEL: str = "qwen2.5:1.5b-instruct-q4_K_M"
OLLAMA_URL: str = "http://localhost:11434"
OLLAMA_TIMEOUT: float = 120.0  # seconds per Ollama request

# --- Vector store ------------------------------------------------------------
CHROMA_COLLECTION: str = "bns_bench_rag"
CHROMA_METADATA: dict[str, str] = {"hnsw:space": "cosine"}
EMBED_BATCH_SIZE: int = 32

# --- Retrieval / generation ---------------------------------------------------
MAX_CHUNK_WORDS: int = 1500  # longer sections are split at sub-section boundaries
MAX_QUERY_WORDS: int = 500   # cap retrieval query length to avoid embedding overflow
MAX_QUESTION_WORDS: int = 300  # cap question words in LLM prompt to stay within NUM_CTX
TOP_K: int = 5
HYBRID_POOL: int = 20            # depth of each list fused by hybrid search
RRF_K: int = 60                  # Reciprocal Rank Fusion constant: 1 / (RRF_K + rank)
USE_RERANKER: bool = False       # cross-encoder rerank of the fused pool
RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
TEMPERATURE: float = 0.0
ABSTAIN_THRESHOLD: float = 0.35  # placeholder until eval/tune_threshold.py is run
ABSTAIN_MESSAGE: str = "Not found in BNS/BNSS/BSA"  # the phrase the LLM is told to output
ABSTAIN_REPLY: str = (f"{ABSTAIN_MESSAGE}. This assistant only answers questions about "
                      "India's new criminal laws.")  # what the user sees on any abstention
EMPTY_QUERY_REPLY: str = "Please enter a question about BNS, BNSS, or BSA."
OLLAMA_UNREACHABLE_REPLY: str = (
    f"Cannot reach the local Ollama server at {OLLAMA_URL}. "
    "Start it with `ollama serve` and try again."
)

# --- Generation prompt ----------------------------------------------------------
NUM_CTX: int = 4096              # Ollama context window for the LLM
MAX_ANSWER_TOKENS: int = 512     # hard stop if the LLM loops; the prompt asks for under 120 words
MAX_SOURCES: int = 3             # chunks shown to the LLM
MAX_SOURCE_WORDS: int = 2500     # total words across all sources in the prompt
ANSWER_FOOTER: str = "This is legal information, not legal advice."
OLD_LAW_NOTE: str = ("Note: offences committed before 1 July 2024 are tried under the old law "
                     "(IPC/CrPC/Evidence Act). The new section is shown for reference.")

# --- Legal rules ---------------------------------------------------------------
CUTOFF_DATE: str = "2024-07-01"  # offences before this date fall under IPC/CrPC/IEA

logger = logging.getLogger(__name__)


def ensure_dirs() -> None:
    """Create the data directories if they do not exist yet."""
    for directory in (RAW_DIR, PROCESSED_DIR, CHROMA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ensure_dirs()
    for name in ("BASE_DIR", "RAW_DIR", "PROCESSED_DIR", "CHROMA_DIR",
                 "SECTIONS_JSON", "MAPPING_DB", "LLM_MODEL", "EMBED_MODEL",
                 "OLLAMA_URL", "TOP_K", "TEMPERATURE", "ABSTAIN_THRESHOLD",
                 "CUTOFF_DATE"):
        logger.info("%-18s = %s", name, globals()[name])
    assert RAW_DIR.is_dir() and PROCESSED_DIR.is_dir() and CHROMA_DIR.is_dir()
    logger.info("config OK")
