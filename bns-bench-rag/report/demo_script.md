# BNS-Bench RAG — 3-Minute Live Demo Script

## Before the Viva (Pre-Flight Check)

Make sure the live demo environment is ready **before** you sit down with the examiners (run from `bns-bench-rag/`):

```powershell
.\.venv\Scripts\Activate.ps1
ollama serve                              # or open the Ollama desktop app
ollama pull bge-m3                        # required if not yet pulled on the demo machine
python -m src.index                       # ensure data/chroma/ is populated (1,061 chunks)
python -m eval.tune_threshold --write     # replace placeholder 0.35 threshold
python -m eval.run_eval                   # populate summary.csv for all 4 modes
python -m eval.stats
python -m eval.plots
streamlit run app.py
```

Keep two things open side by side:
1. Browser tab at `http://localhost:8501` (`streamlit run app.py`)
2. Terminal or editor tab showing `eval/results/summary.csv` and `eval/results/citation_accuracy_by_mode.png` (and `eval/results/full_hit5_by_category.png`)

---

## Live Demo Timeline (3:00 Total)

### Step (a) — Plain LLM Baseline (`no_rag` mode) `[0:00 – 0:35]`

- **UI action**: In the left sidebar under **Settings** → **Retrieval mode**, select **`no_rag`**.
- **Type into chat (`Ask about BNS, BNSS or BSA...`)**:
  ```text
  What is the punishment for murder under BNS?
  ```
- **What to expect**: No `Sources` expander appears and no citation badge is shown. A small `1.5B` model without retrieval typically cites repealed **IPC Section 302**, invents a wrong BNS section number, or hallucinates non-existent details (matching our `no_rag` evaluation where `L01` cited `"Section 302 of the Indian Penal Code (IPC)"`).
- **What to say**:
  > "This is our baseline—`qwen2.5:1.5b` answering purely from parametric memory with no retrieval. Notice there are no source badges or statute pages, and the model either falls back to repealed IPC Section 302 or guesses a wrong section number. Across 50 gold questions, `no_rag` scored `0.000` citation accuracy and had a `45.2%` stale citation rate."

---

### Step (b) — Grounded Answer & Citations (`full` mode) `[0:35 – 1:15]`

- **UI action**: Switch **Retrieval mode** back to **`full`**.
- **Type into chat**:
  ```text
  What is the punishment for murder under BNS?
  ```
- **UI action**: Once the reply appears, click **`Sources`** below the answer to expand the retrieved chunks.
- **What to expect**:
  - Grounded answer stating death or imprisonment for life, and fine.
  - Blue citation badge **`[BNS Sec 103, p.47]`** and footer `"This is legal information, not legal advice."`
  - Caption showing latency, `mode: full`, and `confidence ... (threshold ...)`.
  - Under **Sources**, **`BNS Section 103 - Punishment for murder`** (`p.47`, `BNS-103`) with `dense rank`, `BM25 rank`, and full statutory text.
- **What to say**:
  > "Now I switch to `full` mode and ask the exact same question. Hybrid retrieval fuses `bge-m3` dense search and `BM25Okapi` via Reciprocal Rank Fusion, retrieves BNS Section 103 on page 47 of the official IndiaCode PDF, and passes the top 3 chunks to the LLM. Crucially, the citation badge `[BNS Sec 103, p.47]` is built deterministically in Python from chunk metadata—the LLM is never allowed to invent citations."

---

### Step (c) — Old-to-New Mapping Router `[1:15 – 1:45]`

- **UI action**: Stay in **`full`** mode and expand **`Sources`** after the reply.
- **Type into chat**:
  ```text
  What replaced IPC 420?
  ```
- **What to expect**:
  - Answer explains that IPC 420 corresponds to **BNS Section 318(4)** (cheating and dishonestly inducing delivery of property, up to seven years' imprisonment and fine).
  - Blue citation badge **`[BNS Sec 318, p.95]`**.
  - Caption shows **`confidence 1.000`**; **Sources** shows `BNS-318` at rank 1 tagged **`mapped from old code`**.
- **What to say**:
  > "Most Indian users still search using colonial-era IPC, CrPC, or Evidence Act numbers. Before embedding or search runs, `src/router.py` detects `IPC 420`, resolves it through our 106-row SQLite mapping table (`mapping.db`) to `BNS 318(4)`, pins `BNS-318` at rank 1 with confidence `1.000`, and injects `'IPC 420 corresponds to BNS 318(4).'` directly into the prompt."

---

### Step (d) — Temporal Cutoff Date Rule (`1 July 2024`) `[1:45 – 2:15]`

- **UI action**: Stay in **`full`** mode.
- **Type into chat**:
  ```text
  Theft committed in 2022, which law applies?
  ```
- **What to expect**:
  - Answer begins with the prepended temporal warning:
    `"Note: offences committed before 1 July 2024 are tried under the old law (IPC/CrPC/Evidence Act). The new section is shown for reference."`
  - Followed by the retrieved theft provision (`[BNS Sec 303, p.88]`).
- **What to say**:
  > "Legally, BNS only applies to offences committed on or after **1 July 2024**. Our router parses dates, months, relative expressions, and bare years while ignoring act years like `'2023'`. Because `2022` ends before `2024-07-01`, the pipeline automatically prepends this old-law warning while still displaying BNS Section 303 for reference."

---

### Step (e) — Confidence-Gated Abstention `[2:15 – 2:35]`

- **UI action**: Stay in **`full`** mode.
- **Type into chat**:
  ```text
  Who won IPL 2024?
  ```
- **What to expect**:
  - Exact fixed reply: `"Not found in BNS/BNSS/BSA. This assistant only answers questions about India's new criminal laws."`
  - Gray **`Abstained`** badge, no citations, no `OLD_LAW_NOTE`, and caption shows `confidence < threshold`. (Notice `"2024"` in the query resolves to `applicable_code = "unknown"` and low retrieval similarity skips the LLM completely.)
- **What to say**:
  > "In `no_rag` evaluation on out-of-scope questions like IPL 2023 (`O01`), the 1.5B model fabricated match scores and answered `0%` with abstention. Here, retrieval confidence falls below `ABSTAIN_THRESHOLD`, so `pipeline.py` skips the LLM entirely and returns the exact refusal string—preventing hallucination and saving latency."

---

### Step (f) — Quantitative Results Table `[2:35 – 3:00]`

- **Action**: Switch to your terminal/editor showing `eval/results/summary.csv` (or the Results section in `README.md`) and `eval/results/citation_accuracy_by_mode.png`.
- **What to run/show** *(if showing directly in terminal)*:
  ```powershell
  Get-Content .\eval\results\summary.csv
  ```
- **What to say**:
  > "Finally, here is our 50-question benchmark across `lookup`, `conversion`, `lay_facts`, `procedure`, `evidence`, and `out_of_scope` queries. Without RAG (`no_rag`), citation accuracy is `0.000`, stale IPC/CrPC citation rate is `0.452`, abstention recall is `0.000`, and median latency is `2,278 ms`. Adding dense, hybrid, and routed `full` mode yields `[fill from post-index summary.csv]` Hit@5, `[fill]` citation accuracy, `[fill]` stale rate, and `[fill]` abstention precision/recall—with exact McNemar significance tests and 95% bootstrap confidence intervals in `eval/stats.py`. Thank you—I am ready for questions."
