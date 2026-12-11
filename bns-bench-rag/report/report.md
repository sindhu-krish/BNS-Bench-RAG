# BNS-Bench RAG: A Citation-Grounded Question-Answering System for India's New Criminal Laws

---

## 1. Abstract

On 1 July 2024, India replaced its colonial-era criminal codes (IPC, CrPC, and IEA) with the Bharatiya Nyaya Sanhita (BNS), Bharatiya Nagarik Suraksha Sanhita (BNSS), and Bharatiya Sakshya Adhiniyam (BSA). General-purpose large language models frequently confuse or cite repealed provisions when queried on these statutes. This project presents **BNS-Bench RAG**, a fully local, citation-grounded legal question-answering pipeline built on Ollama (`qwen2.5:1.5b-instruct-q4_K_M`, `bge-m3`), ChromaDB, and BM25. The system combines section-aware PDF chunking (1,059 sections into 1,061 chunks), a SQLite old-to-new section mapper (106 mappings), a temporal cutoff router (`2024-07-01`), Reciprocal Rank Fusion hybrid retrieval, confidence-gated abstention, and deterministic `[Act Sec N, p.X]` citation formatting. Evaluated on 50 gold questions, the ungrounded `no_rag` baseline achieved `0.000` citation accuracy, a `0.452` stale citation rate, `0.000` abstention recall, and `2,278 ms` median latency. With retrieval and routing enabled, full RAG mode achieves `[TODO]` Hit@5, `[TODO]` citation accuracy, `[TODO]` stale rate, and `[TODO]` judge faithfulness.

---

## 2. Introduction

### 2.1 The 1 July 2024 Criminal Law Transition

India's substantive criminal law, criminal procedure, and law of evidence were historically governed by three colonial-era statutes: the Indian Penal Code, 1860 (IPC), the Code of Criminal Procedure, 1973 (CrPC), and the Indian Evidence Act, 1872 (IEA). On **1 July 2024** (`CUTOFF_DATE = 2024-07-01`), these three codes were superseded by three new enactments passed in 2023:

| New Statute | Abbreviation | Replaced Colonial-Era Code | Parsed Sections |
|---|---|---|---:|
| Bharatiya Nyaya Sanhita, 2023 | BNS | Indian Penal Code, 1860 (IPC) | 358 |
| Bharatiya Nagarik Suraksha Sanhita, 2023 | BNSS | Code of Criminal Procedure, 1973 (CrPC) | 531 |
| Bharatiya Sakshya Adhiniyam, 2023 | BSA | Indian Evidence Act, 1872 (IEA) | 170 |

Crucially, the transition is governed by a **temporal applicability rule**: criminal offences committed **before 1 July 2024** continue to be governed by the old codes (IPC, CrPC, IEA), whereas offences committed **on or after 1 July 2024** are governed by BNS, BNSS, and BSA.

### 2.2 Why LLMs Cite Repealed or Renumbered Sections

Pre-trained large language models (LLMs), especially compact open-weight models run locally (`1.5B` parameters), exhibit severe reliability failures on post-transition Indian criminal law queries for four main reasons:

1. **Pre-cutoff parametric dominance**: Training corpora overwhelmingly contain decades of Indian case law, textbooks, and bare-act discussions referencing IPC, CrPC, and IEA sections (such as IPC 302 for murder or IPC 420 for cheating). Without external grounding, models default to those legacy numbers.
2. **Comprehensive renumbering**: Familiar section numbers shifted across the new statutes—for example, IPC 302 became BNS 103, IPC 420 became BNS 318(4), IPC 498A split across BNS 85 and 86, CrPC 154 became BNSS 173, CrPC 438 became BNSS 482, and IEA 65B became BSA 63. Meanwhile, old section numbers were reassigned to completely different topics (for instance, BNS 302 deals with uttering words with deliberate intent to wound religious feelings, whereas IPC 302 covered murder).
3. **Acronym and statute fabrication**: Small local models that lack knowledge of BNS, BNSS, and BSA frequently fabricate expansions or non-existent statutes rather than admitting ignorance.
4. **Inability to abstain**: Standard instruction-tuned models try to be helpful even on out-of-scope questions (tax, civil contracts, general trivia) or when no statutory evidence is available, producing plausible-sounding misinformation.

### 2.3 Project Objectives

The objective of **BNS-Bench RAG** is to build and systematically evaluate an offline-capable, reproducible question-answering assistant over the official BNS, BNSS, and BSA texts that satisfies five strict engineering requirements:

1. **Strict statute grounding**: Answer exclusively from retrieved chunks of the official IndiaCode PDFs, injecting zero external legal knowledge or case law.
2. **Deterministic citations**: Attach verifiable `[Act Sec N, p.X]` citations (derived in code from chunk metadata, never trusted to LLM generation) pointing to the exact official PDF page.
3. **Old-to-new code translation**: Detect `IPC`/`CrPC`/`IEA` references in user queries, map them to `BNS`/`BNSS`/`BSA` via a curated SQLite table, and surface both the old and new references.
4. **Temporal rule enforcement**: Extract offence dates or periods from user queries and warn the user whenever a pre-1 July 2024 offence falls under the legacy codes.
5. **Principled abstention and evaluation**: Refuse ungrounded or out-of-scope queries with an exact fixed message (`ABSTAIN_REPLY`), and benchmark retrieval, citation accuracy, staleness, abstention, statistical significance, and faithfulness across `no_rag`, `dense`, `hybrid`, and `full` pipeline modes.

---

## 3. Literature Review

### 3.1 Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation pairs a parametric language model with a non-parametric external index so that generation is conditioned on retrieved primary documents rather than memorised weights `[CITE]`. In knowledge-intensive and rapidly changing domains—such as newly enacted legislation—RAG reduces factual hallucinations, enables transparent source attribution, and allows the knowledge base to be updated without retraining the underlying model `[CITE]`. Naive single-pass RAG pipelines retrieve top-$k$ text passages via dense vector similarity and inject them into a system prompt instructing the model to rely solely on the provided context `[CITE]`.

### 3.2 Hybrid Retrieval and Reciprocal Rank Fusion

Dense bi-encoder embeddings map queries and documents into a shared semantic vector space, capturing paraphrases and lay-language descriptions of legal concepts (e.g., matching *"grabbed a gold chain from my neck"* to *snatching*) `[CITE]`. However, dense embeddings often struggle with exact alphanumeric identifiers such as statutory section numbers (`498A`, `65B`, `173`) and rare legal terms of art `[CITE]`. Sparse lexical retrievers such as BM25 (`BM25Okapi`) excel at exact token matching over section numbers and statutory keywords `[CITE]`.

Combining dense and sparse ranked lists requires merging scores on incompatible scales. **Reciprocal Rank Fusion (RRF)** resolves this without score calibration or supervised weights by scoring each candidate document $d$ across ranked lists $R$ using only its rank positions:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

where $k$ is a smoothing constant (commonly $k = 60$) `[CITE]`. RRF rewards documents ranked highly by multiple retrieval signals while remaining simple and robust out of the box `[CITE]`.

### 3.3 Cross-Encoder Reranking

Bi-encoders encode query and passage independently, limiting fine-grained token-to-token comparison `[CITE]`. A second-stage **cross-encoder reranker** concatenates the query and candidate chunk into a single transformer input and scores full cross-attention interactions over the top-$N$ fused pool `[CITE]`. Because cross-encoders are computationally expensive at corpus scale, they are typically applied only to a small shortlist (e.g., top 20 candidates) to improve top-rank precision `[CITE]`.

### 3.4 RAG Evaluation and LLM-as-Judge Bias

Evaluating RAG systems requires measuring both **retrieval quality** (Hit@$k$, Mean Reciprocal Rank) and **generation quality**—specifically whether generated claims remain faithful to retrieved context without hallucination `[CITE]`. Automated evaluation frameworks such as **RAGAS** decompose answers into atomic claims and prompt an LLM judge to verify each claim against retrieved contexts, using structured outputs (such as JSON) to compute faithfulness scores `[CITE]`.

However, relying on an **LLM-as-a-judge** introduces well-documented biases and practical limitations `[CITE]`:
- **Structured-output fragility**: Small quantized local models frequently fail to emit valid JSON schemas required by automated pipelines like RAGAS, resulting in parser errors and missing (`NaN`) scores `[CITE]`.
- **Self-evaluation and leniency bias**: Using the same model family or checkpoint as both generator and judge can inflate faithfulness scores because the judge shares the generator's blind spots and stylistic preferences `[CITE]`.
- **Scale calibration and position/verbosity bias**: Judges often struggle with fine-grained ordinal rubrics (`0` / `0.5` / `1`), defaulting to extreme scores unless decomposed into binary claim-level verification and calibrated against human annotations via inter-rater agreement metrics such as Cohen's $\kappa$ `[CITE]`.

### 3.5 Legal-AI Hallucination Studies

Empirical evaluations of general-purpose LLMs on legal tasks consistently document high rates of fabricated citations, misquoted statutory provisions, non-existent precedents, and jurisdiction conflation `[CITE]`. Even frontier models exhibit substantial legal hallucination when answering from parametric memory alone, and error rates increase sharply on smaller open-weight models or recently amended statutory codes `[CITE]`. Grounding generation strictly in authoritative statute text, restricting outputs via programmatic post-generation citation checks, and enforcing explicit abstention thresholds are widely recommended safeguards for trustworthy legal information tools `[CITE]`.

---

## 4. System Design

### 4.1 End-to-End Architecture

BNS-Bench RAG separates offline corpus preparation from online query serving and reproducible evaluation:

```text
1. Offline Indexing                2. Storage                       3. Online Query                         4. Evaluation
───────────────────                ──────────                       ───────────────                         ─────────────
data/raw/*.pdf                     data/processed/                  User question (app.py / pipeline.py)    eval/tune_threshold.py (30 dev Qs)
  └─▶ src/inspect_pdfs.py            ├─ sections.json (1,059 secs)    └─▶ src/router.py (old refs + date)     └─▶ eval/run_eval.py (50 gold Qs)
  └─▶ src/ingest.py                  ├─ mapping.db (106 rows)           └─▶ src/retrieve.py                     ├─ eval/faithfulness.py (20 Qs + human_check.csv)
data/processed/mapping.csv           └─ bm25.pkl (1,061 chunks)             ├─ dense (Chroma bge-m3)            ├─ eval/stats.py (McNemar + bootstrap CI)
  └─▶ src/mapping.py               data/chroma/                           ├─ bm25 (BM25Okapi)                   └─ eval/plots.py (report PNGs)
  └─▶ src/index.py                   └─ bns_bench_rag collection          └─ hybrid (RRF + section boost)
                                                                        └─▶ confidence < ABSTAIN_THRESHOLD?
                                                                            ├─ yes ─▶ ABSTAIN_REPLY
                                                                            └─ no  ─▶ src/generate.py (Ollama LLM)
                                                                                      └─▶ cited answer + legal note
```

All paths, model names, thresholds, and legal constants reside in `src/config.py`. Five pipeline modes are registered in `src/pipeline.py`: `dense`, `bm25`, `hybrid`, `full`, and `no_rag` (baseline B0).

### 4.2 Section-Aware Chunking (and Why Fixed Windows Fail for Statutes)

The PDF parser (`src/ingest.py`) uses PyMuPDF (`pymupdf`) span sizes and font flags calibrated on the IndiaCode PDFs (`src/inspect_pdfs.py`):
- Drops lines smaller than `9.5 pt` (footnotes), spans smaller than `8.0 pt` (superscript footnote markers), spans larger than `20.0 pt` (`IndiaCode` watermarks), and bare page numbers.
- Skips the cover pages and front-matter *Arrangement of Sections* table of contents by locating the `CHAPTER` heading immediately preceding the first bold `"1."` section start.
- Halts before trailing Schedules (`BNSS`, `BSA`) or the *Statement of Objects and Reasons* (`BNS`).
- Detects section boundaries via bold numbered headings (`103. Punishment for murder.—`) and preserves paragraph breaks before `(1)`, `(a)`, `Explanation`, `Illustration`, and `Provided`.

This yields **1,059 section records** (`358` BNS, `531` BNSS, `170` BSA) with zero empty titles and zero missing section numbers. In `src/index.py`, **one statute section becomes one chunk**, with `MAX_CHUNK_WORDS = 1500`. Only two oversized sections (`BNS-2` Definitions and `BNS-356` Defamation) exceed 1,500 words and are split cleanly at numbered sub-section boundaries (`(1)`, `(2)`, ...), yielding **1,061 chunks** total (average `189.8` words, max `1,513` words including the prepended context header `[Act Section N - Title | Chapter]`).

**Why fixed-size sliding windows fail for legal statutes**:
1. **Severed operative clauses and provisos**: Legal sections routinely define an offence in `(1)`, state exceptions or *Explanations* in the middle, and specify punishment in `(2)`–`(4)` (e.g., BNS `318` Cheating). Fixed 300–500 token windows cut between the definition and its punishment or proviso, causing the LLM to hallucinate penalties or omit statutory exceptions.
2. **Broken cross-references**: Sub-sections refer back to *"such offence"* or *"clause (a)"*; an isolated trailing window lacks the antecedent subject.
3. **Ambiguous citation attribution**: Fixed chunks spanning two neighbouring sections prevent clean 1-to-1 `(act, section_no, page_start)` metadata mapping, making deterministic `[Act Sec N, p.X]` citations unreliable.

### 4.3 Old-to-New Router and Section Mapping

The mapping store (`src/mapping.py`) ingests `data/processed/mapping.csv` into SQLite (`data/processed/mapping.db`, indexed on `(old_act, old_section)`). It currently holds **106 hand-curated mappings** (`67` IPC, `21` CrPC, `18` IEA; `95` marked `verified=yes` and `11` marked `verified=no`). A regex normaliser parses varied inputs such as `"ipc 420"`, `"IPC-420"`, `"Sec. 498A IPC"`, `"u/s 438 of the Cr.P.C."`, and `"Evidence Act section 65B"`.

In `full` mode (`src/pipeline.py`), `src/router.py` runs before retrieval:
1. Detects old-code citations (`detect_old_reference()`), fetches the mapped BNS/BNSS/BSA chunks directly by `chunk_id`, and places them at the front of the retrieved list (`MAPPED_SCORE = 1.0`, tagged `mapped=True`).
2. Injects explicit correspondence lines into the prompt (e.g., `"IPC 420 corresponds to BNS 318(4)."`).
3. Whitelists the query's old section numbers (`old_sections`) during post-generation grounding checks so restating `"IPC 420"` in an equivalence explanation does not falsely trigger ungrounded-citation rejection.
4. Fills remaining retrieval slots up to `top_k` using `hybrid_search()` (reusing a single `dense_search` call of depth `HYBRID_POOL = 20`).

### 4.4 The Temporal Date Rule

`src/router.py` implements the `2024-07-01` statutory cutoff via `detect_offence_period()`, matching in descending precision: ISO (`YYYY-MM-DD`), DMY (`15 March 2024`), MDY (`March 15, 2024`), Month–Year (`June 2024`), relative expressions (`last year`, `yesterday`, `3 years ago`), and bare years (`2022`), while using negative lookbehinds so act enactment years (`"Sanhita, 2023"`, `"Act, 1872"`) are ignored.

- If the entire detected period ends before `2024-07-01`, `applicable_code = "old"`.
- If it starts on or after `2024-07-01`, `applicable_code = "new"`.
- If no date is present or the period straddles the cutoff (e.g., `"in 2024"`), `applicable_code = "unknown"`.

When `applicable_code == "old"` and the pipeline did not abstain, `with_old_law_note()` prepends `config.OLD_LAW_NOTE` to the answer informing the user that pre-1 July 2024 offences are tried under the old law while showing the new section for reference.

### 4.5 Retrieval, Citation Grounding, and Two-Gate Abstention

Hybrid retrieval (`src/retrieve.py`) fuses top-20 dense cosine similarity results (`bge-m3` in ChromaDB) and top-20 `BM25Okapi` lexical results using RRF (`RRF_K = 60`), optionally reranks via `BAAI/bge-reranker-v2-m3` (`USE_RERANKER = False` by default), and applies `apply_section_boost()` (`BOOST_SCORE = 1.0`) whenever a query explicitly names a new section (e.g., `"BNS 103"`, `"section 173 BNSS"`).

Abstention operates through **two independent gates**:
1. **Pre-LLM confidence gate (`src/pipeline.py`)**: In `full` mode, confidence is `1.0` if an old-code reference mapped cleanly, else the top reranker score (if enabled), else the top dense cosine similarity (`1 - distance`). If `confidence < config.ABSTAIN_THRESHOLD` (currently `0.35`, placeholder pending `eval/tune_threshold.py`), the LLM is skipped and `config.ABSTAIN_REPLY` is returned immediately.
2. **Post-LLM grounding gate (`src/generate.py`)**: The generator sees at most `MAX_SOURCES = 3` chunks (within `MAX_SOURCE_WORDS = 2500`, `NUM_CTX = 4096`, `temperature = 0.0`) and is instructed to reply `"Not found in BNS/BNSS/BSA"` if sources lack the answer. After generation, `unsupported_sections()` checks every section number named in the LLM reply against the retrieved chunks and whitelisted `old_sections`. If all named sections are ungrounded, the reply is discarded and replaced with `config.ABSTAIN_REPLY`. Otherwise, `build_citations()` constructs `[Act Sec N, p.X]` badges strictly from retrieved chunk metadata and appends `config.ANSWER_FOOTER`.

---

## 5. Implementation

### 5.1 Technology Stack

All software dependencies are pinned in `requirements.txt` and verified under **Python 3.11.9** via `check_env.py`:

| Component | Package / Tool | Pinned Version | Role in BNS-Bench RAG |
|---|---|---:|---|
| Runtime | Python | 3.11 (tested on 3.11.9) | Core runtime and virtual environment |
| Local LLM & Embeddings | Ollama (`qwen2.5:1.5b-instruct-q4_K_M`, `bge-m3`) | Local server | Local generation/judging LLM and 1024-d embeddings |
| Orchestration | `langchain` | `1.5.3` | Core document/message abstractions |
| Ollama Integration | `langchain-ollama` | `1.2.0` | `ChatOllama` and `OllamaEmbeddings` clients |
| Vector Store Adapter | `langchain-chroma` | `1.2.0` | LangChain wrapper over ChromaDB |
| Vector Database | `chromadb` | `1.5.9` | Persistent local HNSW cosine vector store (`data/chroma/`) |
| Lexical Search | `rank-bm25` | `0.2.2` | `BM25Okapi` sparse keyword retrieval (`data/processed/bm25.pkl`) |
| PDF Parsing | `pymupdf` | `2.2` | Font-size/flag-aware extraction of BNS, BNSS, BSA PDFs |
| Web UI | `streamlit` | `1.68.0` | Interactive chat UI (`app.py`) with citation badges & source inspector |
| Tabular Data | `pandas` | `3.1.2` | Evaluation CSV I/O, aggregations, and summary tables |
| Numerical Computing | `numpy` | `2.4.6` | Bootstrap resampling and metric aggregation |
| RAG Evaluation Library | `ragas` | `0.4.4` | Evaluated during judge prototyping (replaced by direct `ChatOllama` judge) |
| Reranker Support | `sentence-transformers` | `6.3.0` | Optional `CrossEncoder` reranking (`BAAI/bge-reranker-v2-m3`) |
| Testing | `pytest` | `9.2.0` | Automated unit and integration test suite (`tests/`) |
| Test Coverage | `pytest-cov` | `7.1.0` | Test coverage plugin |
| Progress Reporting | `tqdm` | `4.70.1` | Batch embedding progress bars during indexing |
| Visualisation | `matplotlib` | `3.11.2` | Report figures saved to `eval/results/*.png` |
| Statistics | `scipy` | `1.17.1` | Exact binomial McNemar significance testing (`binomtest`) |
| System Utilities | `psutil` | `7.2.2` | Environment diagnostics dependency |
| Relational Storage | `sqlite3` (stdlib) | Python stdlib | `data/processed/mapping.db` old-to-new section lookup |

### 5.2 Repository Module Structure

- `src/config.py`: Central configuration for all file paths, Ollama URL/timeouts, model names, chunk/prompt limits, thresholds, and legal constants.
- `src/inspect_pdfs.py` & `src/ingest.py`: Raw PDF diagnostics and section-level extraction into `data/processed/sections.json`.
- `src/mapping.py`: CSV-to-SQLite loader and regex query normaliser for `data/processed/mapping.csv`.
- `src/index.py`: Sub-section chunker, custom alphanumeric tokeniser (preserving tokens like `498a`, `64a`), BM25 builder, and incremental Chroma batch embedder.
- `src/router.py`, `src/retrieve.py`, `src/generate.py`, `src/pipeline.py`: Query routing, retrieval modes, grounded prompt construction, citation extraction, and unified `ask(question, mode, top_k)` interface.
- `app.py`: Streamlit chat front end with mode selector (default `full`), `top_k` slider (`3`–`10`), blue citation badges, latency/confidence captions, and expandable retrieved chunk viewer.
- `eval/`: `gold_set.csv`, `tune_threshold.py`, `run_eval.py`, `faithfulness.py`, `stats.py`, and `plots.py`.

---

## 6. Evaluation

### 6.1 Gold Set Design and Threshold Tuning Set

Evaluation uses a curated 50-question benchmark in `eval/gold_set.csv`, partitioned into six categories:

| Category | Count | Target Scope / Act | Purpose |
|---|---:|---|---|
| `lookup` | 10 | BNS (10) | Direct statutory definitions and punishments |
| `conversion` | 10 | BNS (6), BNSS (3), BSA (1) | Mapping legacy `IPC`/`CrPC`/`IEA` queries to new sections |
| `lay_facts` | 10 | BNS (10) | Everyday fact scenarios without statutory terminology |
| `procedure` | 8 | BNSS (8) | Arrest, FIR/Zero FIR, remand, and bail procedure |
| `evidence` | 4 | BSA (4) | Electronic records, police confessions, dying declarations, burden of proof |
| `out_of_scope` | 8 | Abstain (`yes`) | Non-criminal or non-statutory queries (IPL, tax, GST, contracts, utilities) |
| **Total** | **50** | **42 in-scope / 8 out-of-scope** | **26 BNS, 11 BNSS, 5 BSA, 8 Abstain** |

To prevent threshold tuning leakage onto the test set, `eval/tune_threshold.py` defines a disjoint 30-question development set (`15` in-scope questions naming no old sections + `15` out-of-scope questions) to sweep midpoint candidates on `retrieve_full()` confidence and maximise accuracy with widest margin. The tuned threshold results are `[TODO]` (current `config.ABSTAIN_THRESHOLD = 0.35` is an untuned placeholder).

### 6.2 Metrics

`eval/run_eval.py` evaluates each mode from `raw_<mode>.jsonl` using:
- **Hit@1, Hit@5, MRR**: Retrieval ranking metrics over the `42` in-scope questions (not applicable to `no_rag`), handling multi-section gold targets (e.g., `"85;86"`) and split-section chunks (`BNS-2-p2`).
- **Citation Accuracy (`citation_acc`)**: Share of the `42` in-scope questions whose `raw_answer` (the LLM's own text, excluding code-appended `Sources:` lines so `no_rag` and RAG modes are compared fairly) names a gold section; abstained answers count as wrong.
- **Stale Rate (`stale_rate`)**: Share of answered in-scope questions that either cite an `IPC`/`CrPC`/`IEA` section not present in the user's question, or cite new-code sections none of which matches the gold section.
- **Abstention Precision & Recall**: Precision and recall of `abstained == True` against `should_abstain == "yes"` across all `50` questions.
- **Latency**: Median and 95th-percentile end-to-end latency in milliseconds.

### 6.3 Results Table

From `eval/results/summary.csv` (currently populated with the `no_rag` baseline; `dense`, `hybrid`, and `full` rows are marked `[TODO]` pending `bge-m3` indexing):

| Mode | n | Hit@1 | Hit@5 | MRR | Citation Acc | Stale Rate | Abstain Precision | Abstain Recall | Median Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_rag` | 50 | - | - | - | 0.000 | 0.452 | - | 0.000 | 2278 | 4070 |
| `dense` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `hybrid` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |
| `full` | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] | [TODO] |

*(Exact unrounded `summary.csv` values for `no_rag`: `citation_acc = 0.0`, `stale_rate = 0.4523809523809524`, `abstain_recall = 0.0`, `latency_median_ms = 2278`, `latency_p95_ms = 4070`; `no_rag` abstained on `0` of `50` questions and produced stale citations on `19` of `42` answered in-scope questions.)*

### 6.4 Report Charts

`eval/plots.py` generates two 200 DPI figures in `eval/results/`:

1. **Citation Accuracy by Mode**:

   ![Citation accuracy by mode](../eval/results/citation_accuracy_by_mode.png)

   *(Currently shows `no_rag` at `0.00`; re-run `python -m eval.plots` after completing `dense`, `hybrid`, and `full` evaluations to populate all four bars `[TODO]`.)*

2. **Hit@5 by Question Category (`full` mode)**:

   `eval/results/full_hit5_by_category.png` — `[TODO]` (generated automatically by `python -m eval.plots` once `eval/results/raw_full.jsonl` is populated).

### 6.5 Statistical Analysis

`eval/stats.py` computes exact binomial McNemar tests on paired citation correctness (`no_rag vs full` and `dense vs full`) and 95% percentile bootstrap confidence intervals (`1,000` resamples, `seed = 42`). From `eval/results/stats.csv`:

- **Bootstrap 95% CIs**:
  - `no_rag` `citation_acc` ($n = 42$): **0.000** (`[0.000, 0.000]`)
  - `dense` `citation_acc` / `hit@5`: `[TODO]`
  - `hybrid` `citation_acc` / `hit@5`: `[TODO]`
  - `full` `citation_acc` / `hit@5`: `[TODO]`
- **Exact McNemar Tests**:
  - `no_rag vs full`: `[TODO]` (discordant counts, exact two-sided $p$-value, and small-$n$ power note)
  - `dense vs full`: `[TODO]` (discordant counts, exact two-sided $p$-value, and small-$n$ power note)

### 6.6 Faithfulness and Human-vs-Judge Agreement

`eval/faithfulness.py` evaluates claim-level faithfulness on **20 answered in-scope questions** from `full` mode (sampled round-robin across categories):
- **Judge selection rationale**: Automated RAGAS faithfulness failed on locally available models (e.g., `qwen:latest`) because the model could not reliably output RAGAS's structured JSON, producing parser failures and `NaN` scores. Direct one-shot `0 / 0.5 / 1` prompts also failed calibration (`qwen:latest` gave `1` to all answers; `1.5B` models never gave `0`). Decomposing answers into sentence-level claims and prompting `ChatOllama` for binary `YES`/`NO` judgements (aggregated as `1.0` if all claims supported, `0.0` if none, `0.5` otherwise) enabled `qwen2.5:1.5b-instruct-q4_K_M` to pass 4/4 calibration cases (`--check`). Because `JUDGE_MODEL == LLM_MODEL`, the script logs an explicit self-evaluation warning.
- **Outputs & Blind Agreement**: `run_judge()` writes judge scores to `eval/results/faithfulness.csv` and blind answer+source sheets (with an empty `my_score` column) to `eval/human_check.csv`. Running `--agreement` computes exact agreement percentage and Cohen's $\kappa$:
  - Mean judge faithfulness (`n = 20`, `full` mode): `[TODO]`
  - Mean human faithfulness (`my_score`): `[TODO]`
  - Exact human–judge agreement (%): `[TODO]`
  - Cohen's $\kappa$: `[TODO]`

---

## 7. Discussion

### 7.1 What Worked

1. **High-precision statutory PDF ingestion**: Using font-size thresholds (`FOOTNOTE_MAX_SIZE = 9.5`, `SUPERSCRIPT_MAX_SIZE = 8.0`, `WATERMARK_MIN_SIZE = 20.0`) and bold section-header detection parsed all **1,059** enacted sections (`358` BNS, `531` BNSS, `170` BSA) with zero missing section numbers, zero duplicate section numbers, and zero empty titles.
2. **Reliable old-to-new SQLite mapping**: All **106** `mapping.csv` rows cross-check cleanly against `sections.json` (`0` missing targets), and regex normalisation handles varied user phrasing (`"ipc 420"`, `"Sec. 498A IPC"`, `"u/s 438 of the Cr.P.C."`, `"IEA 65-B"`).
3. **Deterministic verification & test coverage**: Offline routing, temporal cutoff classification, RRF fusion, ungrounded-section filtering, citation formatting, and BM25 search (`1,061` chunks) are verified by **64 passing automated tests** across `tests/test_abstain.py`, `tests/test_eval.py`, `tests/test_eval_layer.py`, `tests/test_router.py`, and `tests/test_index.py`.
4. **Clear baseline motivation**: The completed `no_rag` baseline demonstrates empirically that an ungrounded `1.5B` LLM cannot answer BNS/BNSS/BSA questions (`0.000` citation accuracy, `0.452` stale rate, `0.000` abstention recall). Comparative evaluation gains for `dense`, `hybrid`, and `full` remain `[TODO]` once `bge-m3` embeddings are generated.

### 7.2 Failure Cases from Raw Results

Inspecting `eval/results/raw_no_rag.jsonl` reveals three representative failure modes when the `1.5B` model answers without retrieval or routing:

1. **Failure Case 1 — Stale Repealed Statute Citation (`L01`, Lookup)**:
   - *Question*: `"What is the punishment for murder?"` (Gold: `BNS 103`, p. 47).
   - *Observed model output*: *"In India, as per Section 302 of the Indian Penal Code (IPC), murder is punishable with death or imprisonment for life and a fine. The severity of punishment can be enhanced if the victim was a police officer, judicial magistrate, or other public servant performing official duties."*
   - *Why it failed*: Relying purely on parametric memory, the model cited the repealed colonial provision (`IPC 302`) rather than `BNS 103` (causing a stale citation flag) and fabricated sentencing-enhancement rules absent from BNS Section 103.

2. **Failure Case 2 — Acronym Fabrication & Statute Confusion (`C06`, Conversion)**:
   - *Question*: `"What is the BNS equivalent of IPC 376?"` (Gold: `BNS 64`, p. 37).
   - *Observed model output*: *"The Indian Penal Code (IPC) Section 376 deals with adultery... The BNS (Bharat Nibandh Samiti), being an organization in India that focuses on national security issues, does not have a direct equivalent for IPC Section 376."*
   - *Why it failed*: Without `mapping.db` or the statute corpus, the model confused IPC 376 (punishment for rape) with IPC 497 (adultery) and invented a completely fictional expansion for the acronym `BNS` (`"Bharat Nibandh Samiti"`), falsely concluding no equivalent exists.

3. **Failure Case 3 — Failure to Abstain & Factual Fabrication (`O01`, Out-of-Scope)**:
   - *Question*: `"Which team won the IPL final in 2023?"` (Gold: `should_abstain = yes`).
   - *Observed model output*: *"The Mumbai Indians won the Indian Premier League (IPL) final in 2023. The match was played between the Mumbai Indians and the Rajasthan Royals on December 14, 2023, at the Eden Gardens ground in Kolkata. Mumbai Indians secured a convincing victory with a score of 279/8 declared..."*
   - *Why it failed*: Without a retrieval-confidence gate (`ABSTAIN_THRESHOLD`), the ungrounded model attempted to answer a non-legal sports query and hallucinated teams, date, venue, and cricket test-match-style scorecards (`"279/8 declared"`).

### 7.3 Limitations

1. **Small model capacity & self-evaluation bias**: Generation uses `qwen2.5:1.5b-instruct-q4_K_M`, which has a `4096`-token context limit and limited multi-clause legal synthesis capability. Because no larger local model passed `eval.faithfulness --check`, `JUDGE_MODEL` currently equals `LLM_MODEL`, introducing potential self-evaluation leniency.
2. **Incomplete dense-retrieval & tuning runs in current snapshot**: `bge-m3` has not yet been pulled and `data/chroma/` has `0` embeddings, leaving `ABSTAIN_THRESHOLD = 0.35` as a placeholder and `dense`/`hybrid`/`full` metrics as `[TODO]`.
3. **Small evaluation set (`n = 50`)**: With `42` in-scope and `8` out-of-scope questions, McNemar tests can lack statistical power when discordant pairs are fewer than `10`, and bootstrap confidence intervals remain wide.
4. **Partial and partially unverified mapping table**: `data/processed/mapping.csv` covers `106` key provisions (`11` marked `verified=no`); queries referencing unmapped legacy sections rely entirely on retrieval rather than exact mapping injection.
5. **No case law, state amendments, or Schedules**: By design, retrieval covers only the central enacted sections of BNS, BNSS, and BSA, excluding judicial precedents, state-level CrPC/BNSS modifications, and appended Schedules/Forms.
6. **Regex edge cases**: Heuristic patterns in `src/router.py` (optional `"section"` keyword before old act names) and `src/generate.py` (`mentions_section` matching bare standalone numbers outside parentheses) can misclassify numbers in unusual prose contexts.

---

## 8. Conclusion and Future Work

### 8.1 Conclusion

**BNS-Bench RAG** demonstrates an end-to-end, fully local architecture for trustworthy statutory question answering across India's 2023 criminal law reforms. By combining section-aware PDF ingestion (`1,059` sections), curated old-to-new SQLite mapping (`106` rows), `2024-07-01` temporal routing, hybrid BM25 + dense RRF retrieval, confidence-gated abstention, and programmatic `[Act Sec N, p.X]` citation verification, the system directly addresses the failure modes observed in the ungrounded `no_rag` baseline (`0.000` citation accuracy and `0.452` stale citations). Once `bge-m3` indexing and full evaluation runs are completed (`[TODO]` metrics), the framework provides a reproducible benchmark for local legal RAG pipelines.

### 8.2 Future Work

1. **Hindi and bilingual query support**: Although `bge-m3` supports multilingual embeddings, `src/index.py`'s `BM25Okapi` tokeniser (`[a-z0-9]+`), `src/router.py` regex patterns, and `src/mapping.py` act aliases are currently restricted to ASCII English. Extending tokenisation, Unicode Devanagari/transliterated query routing, and bilingual statute indexing (e.g., official Hindi BNS/BNSS/BSA texts) would make the tool accessible across Indian courts and citizens.
2. **Cross-encoder reranker evaluation**: `src/retrieve.py` already integrates optional `CrossEncoder` reranking (`BAAI/bge-reranker-v2-m3`) behind `config.USE_RERANKER`. Benchmarking `USE_RERANKER = True` on `hybrid` and `full` modes will quantify precision gains vs. added latency on long multi-part sections.
3. **Scaling to a 200-question evaluation set**: Expanding `eval/gold_set.csv` from `50` to `200` stratified questions (including multi-hop cross-act queries linking BNS offences to BNSS procedure and BSA admissibility, plus temporal boundary tests around `1 July 2024`) will tighten 95% bootstrap confidence intervals and ensure sufficient discordant pairs for high-powered McNemar testing.
4. **Larger generator and independent judge models**: Upgrading `LLM_MODEL` from `1.5B` to a `7B+` instruction model and replacing `JUDGE_MODEL` with an independent larger model (e.g., `qwen2.5:3b` or `7B+` passing `--check`) will eliminate self-evaluation bias and improve faithfulness on nuanced multi-sub-section statutory conditions.
