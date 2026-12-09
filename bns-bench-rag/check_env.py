"""Check that every project dependency imports, and log its version."""

from __future__ import annotations

import importlib
import logging
import sys
from importlib.metadata import PackageNotFoundError, version

logger = logging.getLogger("check_env")

# (distribution name for version lookup, import name)
PACKAGES: list[tuple[str, str]] = [
    ("langchain", "langchain"),
    ("langchain-ollama", "langchain_ollama"),
    ("langchain-chroma", "langchain_chroma"),
    ("chromadb", "chromadb"),
    ("rank-bm25", "rank_bm25"),
    ("pymupdf", "pymupdf"),
    ("streamlit", "streamlit"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("ragas", "ragas"),
    ("sentence-transformers", "sentence_transformers"),
    ("pytest", "pytest"),
    ("tqdm", "tqdm"),
    ("matplotlib", "matplotlib"),
    ("scipy", "scipy"),
    ("psutil", "psutil"),
    ("pytest-cov", "pytest_cov"),
]


def check_package(dist_name: str, import_name: str) -> bool:
    """Import one package and log its installed version. Return True on success."""
    try:
        importlib.import_module(import_name)
        ver = version(dist_name)
    except (ImportError, PackageNotFoundError) as exc:
        logger.error("%-22s FAILED: %s", dist_name, exc)
        return False
    logger.info("%-22s %s", dist_name, ver)
    return True


def main() -> int:
    """Check all packages; return 0 if all import, 1 otherwise."""
    logger.info("Python %s", sys.version.split()[0])
    results = [check_package(d, i) for d, i in PACKAGES]
    if all(results):
        logger.info("OK")
        return 0
    logger.error("%d package(s) failed to import", results.count(False))
    return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
