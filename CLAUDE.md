# BNS-Bench RAG

Final-year project: a citation-grounded question-answering system over India's
new criminal laws, which replaced the colonial-era codes on **1 July 2024**:

| New law | Short | Replaced |
|---|---|---|
| Bharatiya Nyaya Sanhita, 2023 | BNS | Indian Penal Code, 1860 (IPC) |
| Bharatiya Nagarik Suraksha Sanhita, 2023 | BNSS | Code of Criminal Procedure, 1973 (CrPC) |
| Bharatiya Sakshya Adhiniyam, 2023 | BSA | Indian Evidence Act, 1872 (IEA) |

The code lives in `bns-bench-rag/`.

## Goal and answer rules

1. **Answer only from the official statute text.** No outside legal knowledge,
   no case law, no guessing. If it isn't in the retrieved chunks, it isn't in
   the answer.
2. **Cite every answer** in the form `[Act Sec N, p.X]`, e.g. `[BNS Sec 103, p.31]`.
   The page is the page of the official PDF the chunk came from.
3. **Map old to new.** Questions that name IPC / CrPC / IEA sections are
   translated to the corresponding BNS / BNSS / BSA sections (`src/mapping.py`),
   and the answer states both, e.g. "IPC 302 is now BNS 103".
4. **Temporal rule.** Offences committed **before 1 July 2024** are governed by
   the old codes (IPC / CrPC / IEA); on or after that date, by BNS / BNSS / BSA.
   When a question gives a date, apply this rule and say which regime applies.
5. **Refuse when unsure.** If retrieval confidence is below
   `config.ABSTAIN_THRESHOLD`, or the LLM says the sources don't answer, reply
   exactly `config.ABSTAIN_REPLY`: "Not found in BNS/BNSS/BSA. This assistant
   only answers questions about India's new criminal laws." (no citations, no
   footer, `abstained=True`). The threshold is tuned with `eval/tune_threshold.py`.

## Stack

- Python 3.11
- Ollama: local LLM for generation, `bge-m3` for embeddings
- LangChain for orchestration
- ChromaDB, local persistent store in `data/chroma/`
- `rank_bm25` for lexical retrieval (hybrid with dense retrieval)
- PyMuPDF (`fitz`) for PDF parsing with page numbers
- Streamlit for the UI (`app.py`)
- pandas for evaluation and tables
- SQLite for the old-to-new section mapping and logs

## Layout (`bns-bench-rag/`)

- `data/raw/` official statute PDFs; `data/processed/` parsed chunks;
  `data/chroma/` vector store (git-ignored)
- `src/config.py` all paths, model names, thresholds
- `src/ingest.py` PDF to section-aware chunks with act/section/page metadata
- `src/index.py` build Chroma + BM25 indexes
- `src/retrieve.py` hybrid retrieval and confidence scoring
- `src/generate.py` grounded prompt + citation formatting
- `src/router.py` detect act, old-code references, dates (temporal rule)
- `src/mapping.py` IPC/CrPC/IEA to BNS/BNSS/BSA section mapping
- `src/pipeline.py` end-to-end question to cited answer
- `eval/gold_set.csv` gold Q&A set; `eval/run_eval.py` runs it; results go to `eval/results/`
- `app.py` Streamlit front end

## Coding rules

- Small, single-purpose functions, each with a docstring.
- Type hints on every function signature.
- Use `logging`, never `print` (except inside self-tests if unavoidable).
- Every path, model name and threshold comes from `src/config.py`. No hard-coded
  paths or model strings in other modules.
- Every module ends with a runnable `if __name__ == "__main__":` self-test, so
  `python -m src.<module>` exercises it on its own.
