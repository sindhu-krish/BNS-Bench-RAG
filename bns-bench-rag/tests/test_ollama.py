"""Smoke tests for the local Ollama server and the project's two models.

Run with:  pytest tests/test_ollama.py -v
"""

from __future__ import annotations

import logging
import urllib.error
import urllib.request

import pytest

from src import config

logger = logging.getLogger(__name__)

BGE_M3_DIM = 1024
SERVER_DOWN_MSG = (
    f"Ollama server is not reachable at {config.OLLAMA_URL}. "
    "Start it with `ollama serve` (or open the Ollama app) and re-run the tests."
)


def ollama_is_up(url: str = config.OLLAMA_URL, timeout: float = 3.0) -> bool:
    """Return True if the Ollama HTTP server answers at `url`."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def installed_models(url: str = config.OLLAMA_URL) -> list[str]:
    """Return the model names Ollama has pulled locally."""
    import json

    with urllib.request.urlopen(f"{url}/api/tags", timeout=5) as resp:
        data = json.load(resp)
    return [m["name"] for m in data.get("models", [])]


def require_model(name: str) -> None:
    """Fail with a pull hint if `name` is not installed in Ollama."""
    models = installed_models()
    base = name if ":" in name else f"{name}:latest"
    if name not in models and base not in models:
        pytest.fail(f"Model '{name}' is not pulled. Run `ollama pull {name}`. Installed: {models}")


@pytest.fixture(scope="module", autouse=True)
def ollama_server() -> None:
    """Fail every test in this module with a clear message if Ollama is down."""
    if not ollama_is_up():
        pytest.fail(SERVER_DOWN_MSG, pytrace=False)


@pytest.mark.slow
def test_llm_replies() -> None:
    """The chat model returns a non-empty reply at temperature 0."""
    from langchain_ollama import ChatOllama

    require_model(config.LLM_MODEL)
    llm = ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_URL,
                     temperature=config.TEMPERATURE)
    reply = llm.invoke("Reply with the single word OK").content
    logger.info("LLM reply: %r", reply)
    assert isinstance(reply, str) and reply.strip(), "LLM returned an empty reply"


def test_embeddings_shape() -> None:
    """bge-m3 returns two equal-length, non-zero 1024-d vectors."""
    from langchain_ollama import OllamaEmbeddings

    require_model(config.EMBED_MODEL)
    emb = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    vectors = emb.embed_documents([
        "Murder is punishable under Section 103 of the Bharatiya Nyaya Sanhita.",
        "The Bharatiya Sakshya Adhiniyam governs the admissibility of evidence.",
    ])
    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1]) == BGE_M3_DIM
    for vec in vectors:
        assert any(abs(x) > 0 for x in vec), "embedding vector is all zeros"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
