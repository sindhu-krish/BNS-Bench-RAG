# BNS-Bench RAG — Viva Examination Q&A (20 Questions)

Short, honest answers grounded strictly in the implemented codebase (`src/`, `eval/`, `tests/`) and observed results (`eval/results/`).

---

### Q1. Why did you choose RAG instead of fine-tuning the LLM on BNS, BNSS, and BSA?
Fine-tuning a small `1.5B` model bakes statutory text into weights where exact section numbers and PDF page numbers still hallucinate, requires retraining whenever sections or mappings are updated, and offers no built-in way to prove which exact passage justified an answer. With RAG, we keep all **1,059** enacted sections verbatim in ChromaDB/BM25, attach deterministic `[Act Sec N, p.X]` citations from chunk metadata, and can update `mapping.csv` or re-ingest updated IndiaCode PDFs without retraining.

### Q2. Why did you chunk at one statute section per chunk instead of fixed 300–500 token windows?
Legal sections routinely separate the definition (`(1)`), *Explanations* / *Illustrations*, provisos, and punishments (`(2)`–`(4)`)—for example, `BNS 318` (Cheating) defines cheating in `(1)` and sets escalating penalties in `(2)`–`(4)`. Fixed sliding windows cut mid-section, severing penalties from definitions and mixing adjacent sections that blur metadata. Keeping 1 section = 1 chunk up to `MAX_CHUNK_WORDS = 1500` keeps **1,057** sections intact and only splits the **2** oversized sections (`BNS-2` and `BNS-356`) cleanly at numbered sub-section boundaries (`(1)`, `(2)`, ...), yielding **1,061** chunks (avg `189.8` words).

### Q3. How does your PDF ingestion avoid picking up the table of contents, watermarks, footnotes, and Schedules?
Using `src/inspect_pdfs.py`, we measured the IndiaCode PDF layout and encoded font-size/style rules in `src/ingest.py`: lines below `9.5 pt` (footnotes), spans below `8.0 pt` (superscript markers), and spans above `20.0 pt` (`"IndiaCode"` watermarks) are dropped. Parsing starts at the `CHAPTER` line immediately before the first bold `"1."` section start (skipping covers and the non-bold *Arrangement of Sections* TOC) and stops at `THE ... SCHEDULE` or `STATEMENT OF OBJECTS AND REASONS`, extracting all **358** BNS, **531** BNSS, and **170** BSA sections with `0` missing or duplicate numbers.

### Q4. Why use hybrid search instead of dense embeddings alone or BM25 alone?
Dense embeddings (`bge-m3`) handle lay-fact paraphrases where the user does not know legal jargon (e.g., matching `"grabbed the gold chain"` to *Snatching* in `BNS 304`), whereas `BM25Okapi` with our tokeniser (`[a-z0-9]+`) excels at exact alphanumeric section identifiers (`498a`, `64a`, `173`) and exact statutory phrases. Hybrid search gets both signals—and `apply_section_boost()` additionally promotes explicit new-law references like `"section 173 BNSS"` directly to rank 1.

### Q5. What is Reciprocal Rank Fusion (RRF), and why did you set `RRF_K = 60`?
Dense cosine similarities (`0`–`1`) and BM25 scores (unbounded positive floats) live on incompatible scales, so averaging raw scores is fragile. RRF in `src/retrieve.py` (`rrf_fuse`) ignores raw scores and sums `1 / (RRF_K + rank)` across the top-20 (`HYBRID_POOL = 20`) dense and BM25 lists. `RRF_K = 60` is the standard smoothing constant that dampens extreme rank-1 outliers while rewarding chunks that rank well in both retrievers.

### Q6. How was the abstention threshold (`ABSTAIN_THRESHOLD`) chosen?
Honest answer: in `src/config.py`, `ABSTAIN_THRESHOLD = 0.35` is currently a **placeholder**. The tuning procedure is implemented in `eval/tune_threshold.py`, which scores a **disjoint 30-question dev set** (`15` in-scope questions with no old-code shortcut + `15` out-of-scope questions) using `retrieve_full()` and selects the midpoint threshold maximising classification accuracy (breaking ties by widest margin). Once `bge-m3` is pulled and indexed, running `python -m eval.tune_threshold --write` replaces `0.35` with the tuned value without touching the 50-question gold test set.

### Q7. How do you verify citations and prevent the LLM from hallucinating section numbers?
First, the LLM is **never** trusted to write `[Act Sec N, p.X]` citations—`src/generate.py` (`build_citations()`) builds them strictly from the retrieved chunks' metadata (`act`, `section_no`, `page_start`). Second, `unsupported_sections()` extracts every `"Section N"` mentioned in the LLM's reply and compares it against the retrieved `MAX_SOURCES = 3` chunks (plus `old_sections` whitelisted by the router for conversion queries). If the model names section numbers and **all** of them are absent from the retrieved sources (e.g., recalling `"Section 302"` when given `BNS-103`), the reply is discarded and replaced with `config.ABSTAIN_REPLY`.

### Q8. What if an answer names a valid section AND a hallucinated section at the same time?
Look at `src/generate.py` lines 153–159: currently, if at least one named section is supported and another is unsupported, `generate.py` logs a warning (`"answer also names sections not in the sources"`) rather than rejecting the whole reply, and `build_citations()` only attaches metadata badges for retrieved chunks. Tightening that to reject *any* unsupported section (or stripping sentences with unsupported numbers) is a clear improvement, though we kept the softer rule because `1.5B` models sometimes reference an old section alongside the new one.

### Q9. How does the old-to-new mapping and temporal cutoff rule work together?
`src/router.py` runs two deterministic checks before retrieval:
1. `detect_old_reference()` regex-matches `IPC`/`CrPC`/`IEA` references (e.g., `"Sec. 498A IPC"`, `"IEA 65-B"`) and resolves them against `mapping.db` (`106` rows), putting mapped new-law chunks first with `confidence = 1.0`, adding a correspondence line to the prompt, and whitelisting the old section number.
2. `detect_offence_period()` extracts ISO/DMY/MDY/Month-Year dates, relative phrases (`"last year"`, `"3 years ago"`), and bare years (ignoring enactment years like `"Sanhita, 2023"`). If the period ends before `2024-07-01`, `with_old_law_note()` prepends `OLD_LAW_NOTE` to non-abstained answers; if a period straddles the cutoff (`"in 2024"`) or has no date, `applicable_code = "unknown"`.

### Q10. Why did you use a custom `ChatOllama` per-claim judge instead of RAGAS, and what are its limitations?
We tried RAGAS faithfulness (`ragas==0.4.4`) first using `qwen:latest`, and also tested one-shot `0 / 0.5 / 1` prompts. RAGAS failed because the small local model could not reliably output RAGAS's structured JSON schema (causing parser failures and `NaN`), while one-shot prompts failed calibration (`qwen:latest` gave `1` to everything and `1.5B` models never gave `0`). Our fallback in `eval/faithfulness.py` splits answers into sentences (`split_claims()`) and asks `ChatOllama` binary `YES`/`NO` per claim (`1.0` all, `0.5` partial, `0.0` none). Its main limitation is **self-evaluation bias**: only `qwen2.5:1.5b-instruct-q4_K_M` passed 4/4 calibration cases (`--check`) among locally installed models, so `JUDGE_MODEL == LLM_MODEL` until a larger model like `qwen2.5:3b` is pulled.

### Q11. Why did you use a 1.5B model (`qwen2.5:1.5b-instruct-q4_K_M`)?
It fits comfortably on consumer laptop hardware without a dedicated GPU, runs completely offline via Ollama with a `4096`-token context window, and achieved `2,278 ms` median latency (`4,070 ms` p95) on our 50-question `no_rag` baseline. Using a small model also makes the baseline stress-test realistic: `qwen2.5:1.5b` achieved `0.000` citation accuracy and `45.2%` stale citations without RAG, clearly isolating how much grounding comes from our retrieval + routing architecture rather than model memorisation.

### Q12. What happened in your `no_rag` baseline results—did the LLM really get 0% citation accuracy?
Yes. Across the **42** in-scope questions in `eval/gold_set.csv`, `no_rag` scored **`0.000` (`0/42`)** citation accuracy (`95%` bootstrap CI `[0.000, 0.000]`), **`0.452` (`19/42`)** stale citation rate, and **`0.000` (`0/8`)** abstention recall (`0` abstentions across all `50` questions). For instance, on `L01` (*punishment for murder*) it cited repealed `IPC 302`; on `C06` (*BNS equivalent of IPC 376*) it confused rape with adultery and expanded `BNS` as `"Bharat Nibandh Samiti"`; and on `O01` (*IPL 2023 winner*) it fabricated cricket scores instead of abstaining.

### Q13. Why does `eval/run_eval.py` score `citation_acc` on `raw_answer` instead of the formatted `answer`?
In RAG modes, `src/generate.py` appends `Sources: [BNS Sec 103, p.47]` in Python after generation, whereas `no_rag` has no retrieved chunks. Scoring `answer` would artificially credit RAG modes even if the LLM ignored the prompt. Scoring `raw_answer` (the LLM's own generated text before Python appends `Sources:`) puts `no_rag`, `dense`, `hybrid`, and `full` on a fair, identical footing.

### Q14. What happens when a user asks an unseen question?
There are three cases:
1. **Unseen in-scope question** (e.g., fact pattern not in `gold_set.csv`): `router.py` scans for old codes/dates, `hybrid_search` retrieves top `MAX_SOURCES = 3` sections via semantic + BM25 RRF fusion; if top dense similarity `>= ABSTAIN_THRESHOLD`, the LLM answers strictly from those chunks with `[Act Sec N, p.X]` badges.
2. **Unseen unmapped old section** (e.g., `"IPC 377"` which is absent from `mapping.csv`): `mapped_sections` is `[]`, so `full` mode cleanly falls back to hybrid retrieval and dense confidence rather than crashing or forcing a wrong `1.0` confidence.
3. **Unseen out-of-scope question** (e.g., `"Who won IPL 2024?"`): low dense similarity triggers the pre-LLM gate (`ABSTAIN_REPLY`), or if it slips past retrieval, the LLM/post-LLM grounding gate returns `ABSTAIN_REPLY`.

### Q15. What happens if `apply_section_boost()` or `router.py` sees a tricky query like `"theft of 420 rupees in 2022"`?
We specifically tested that in `tests/test_router.py` (`test_detect_old_reference_ignores_plain_numbers`). `detect_old_reference()` only treats a number as a section if paired with an old act name (`IPC`, `CrPC`, `IEA`, etc.), so `"420 rupees"` returns `[]` (`old_refs = []`), while `"2022"` still triggers `applicable_code = "old"`. Conversely, `"Bharatiya Nyaya Sanhita, 2023 section 103"` is protected by negative lookbehinds in `YEAR_RE` (`(?<!Sanhita, )...`) so `"2023"` is not misread as an offence year (`offence_date = None`).

### Q16. Why is `USE_RERANKER` set to `False` in `src/config.py`, and what happens if you enable it?
`BAAI/bge-reranker-v2-m3` (`sentence-transformers`) requires downloading a heavy cross-encoder model from Hugging Face and adds CPU inference latency per query. We built and unit-tested the reranking path in `src/retrieve.py` (`rerank()`, `load_reranker()`, graceful fallback if unavailable) and `confidence_of()` (preferring `rerank_score` when present), keeping it `False` by default so the baseline pipeline stays lightweight and strictly Ollama-only. Note that enabling it would require re-running `eval/tune_threshold.py` because cross-encoder scores differ in scale from cosine similarity.

### Q17. Why did you include `eval/stats.py`, and what does its small-`n` warning check?
With only `42` in-scope test questions, small improvements can look impressive without being statistically significant. `eval/stats.py` runs an exact binomial McNemar test (`scipy.stats.binomtest`) on paired citation correctness (`no_rag vs full`, `dense vs full`) and computes 1,000-resample 95% percentile bootstrap CIs. If total discordant pairs between two modes are so few that even a `0 vs N` split cannot reach `p < 0.05` (`min_possible_p > 0.05`, e.g., `<= 5` discordant pairs) or `< 10` discordant pairs, `small_n_note()` explicitly flags low statistical power so conclusions are not overstated.

### Q18. Why are `11` of the `106` rows in `data/processed/mapping.csv` marked `verified=no`?
All `106` rows were cross-checked programmatically against `data/processed/sections.json` (`0` missing target section numbers in `src/mapping.py`), meaning every mapped `BNS`/`BNSS`/`BSA` section exists in the official PDFs. However, for `11` rows—such as nuisance/mischief thresholds (`IPC 425/427` → `BNS 324`), criminal trespass (`IPC 441/447` → `BNS 329`), forgery/using forged documents (`IPC 468/471`), and confession/proviso splits (`IEA 25–27` → `BSA 23(1)-(2)`, `IEA 145/165`)—fine sub-clause equivalence was flagged `verified=no` for manual legal sign-off rather than silently claiming 100% sub-section parity.

### Q19. How would you scale BNS-Bench RAG beyond these three statutes and a single user?
1. **Corpus & Index**: Move from embedded SQLite/local Chroma to a client-server vector DB (e.g., Qdrant/pgvector) with metadata filtering by `act`, `jurisdiction` (state amendments), and `effective_date`, and expand chunking to include Schedule tables (cognizable/bailable classification in BNSS Schedule I).
2. **Retrieval & Reranking**: Enable `CrossEncoder` reranking (`BAAI/bge-reranker-v2-m3`) on GPU and add bilingual/Hindi tokenisation alongside `bge-m3`.
3. **Inference**: Serve a larger quantized model (`7B+`, or separate `qwen2.5:3b+` judge) behind an async inference server (`vLLM` / Ollama cluster) with prompt caching and request queuing instead of Streamlit's synchronous single-process `@st.cache_resource`.

### Q20. What are the main ethical and legal risks of deploying a legal AI assistant like this?
1. **False authority & automation bias**: Official-looking `[BNS Sec 103, p.47]` badges can lull lay users or practitioners into trusting incomplete or misinterpreted statutory extracts without checking exceptions, illustrations, or judicial precedent.
2. **Harm from stale or misapplied law**: Applying BNS punishments to pre-1 July 2024 offences—or missing an unmapped IPC nuance—could cause severe legal error (for instance, misadvising on bail eligibility or limitation).
3. **Unauthorized practice / advice risk**: Even with `ANSWER_FOOTER` (`"This is legal information, not legal advice."`) and strict statute-only prompting, users often ask fact-specific questions (*"Will I win my case?"*). Confidence-gated abstention mitigates this, but human review by a qualified lawyer remains essential.
4. **Confidentiality**: Legal queries frequently contain sensitive personal/victim details; running entirely locally via Ollama ensures user prompts never leave the machine to third-party cloud APIs.

---

## Five Weakest Points & One-Line Defences

1. **Dense index (`bge-m3`) and `dense`/`hybrid`/`full` evaluation results are not yet populated in the committed snapshot (`summary.csv` currently holds only `no_rag`, and `ABSTAIN_THRESHOLD = 0.35` is an untuned placeholder).**
   - *Defence*: The full pipeline, `tune_threshold.py`, `run_eval.py`, `stats.py`, and `plots.py` are implemented and verified by 64 passing tests; pulling `bge-m3` and running `src.index` + `eval/` populates every remaining table and chart automatically without changing a line of code.
2. **Small `1.5B` generator model (`qwen2.5:1.5b-instruct-q4_K_M`) and self-evaluation bias (`JUDGE_MODEL == LLM_MODEL`).**
   - *Defence*: Hardware constraints required a `1.5B` model that runs locally on CPU/laptop RAM, and we explicitly documented why `qwen:latest` failed RAGAS/calibration, enforced a `4/4` judge sanity check (`--check`), added blind `human_check.csv` + Cohen's $\kappa$ validation, and made `JUDGE_MODEL` a one-line swap in `config.py`.
3. **Manual mapping covers only `106` IPC/CrPC/IEA sections (`11` marked `verified=no`) and ingestion excludes BNSS Schedules and case law.**
   - *Defence*: Our `106` rows cover the core high-frequency criminal provisions with `100%` existence verification against `sections.json` (`0` missing targets), unmapped queries gracefully fall back to hybrid retrieval, and scoping out Schedules/case law avoids silent misinterpretation outside enacted statutory sections.
4. **Small evaluation dataset (`50` questions: `42` in-scope, `8` out-of-scope) limits statistical power.**
   - *Defence*: Rather than cherry-picking or overclaiming significance on `n = 50`, `eval/stats.py` computes exact McNemar $p$-values, 95% bootstrap CIs, and automatically prints low-power warnings whenever discordant pairs cannot reach $p < 0.05$.
5. **Regex heuristics in `src/router.py` and `src/generate.py` (e.g., `mentions_section` matching standalone bare numbers outside parentheses, or optional `"section"` before `IPC`/`CrPC`/`IEA`) can misfire on edge-case phrasing.**
   - *Defence*: All common citation and date edge cases are covered by `tests/test_router.py` and `tests/test_eval.py` (including negative lookbehinds for `"Sanhita, 2023"` and ignoring `"420 rupees"`), and centralising the regexes in two small helper functions makes tightening them trivial.
