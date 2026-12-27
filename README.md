# On-Device AICTE AI&DS Curriculum Assistant

**Reducate.ai / Planto.ai — AI & Data Science Intern Assignment (December 2026)**

A 100% local, privacy-first Retrieval-Augmented Generation (RAG) question-answering assistant built over the **157-page AICTE Model Curriculum for B.Tech in Computer Science and Engineering (AI & Data Science)**, accompanied by a 25-question evaluation benchmark and a scored dataset of 25 private universities in India suited for AI-enabled campuses.

---

## Table of Contents
1. [Part A: Build (On-Device AI Assistant)](#part-a-build-on-device-ai-assistant)
2. [Quick Start (Runs in Under 10 Minutes)](#quick-start-runs-in-under-10-minutes)
3. [Part B: Measure (Evaluation, Experiment & Failures)](#part-b-measure-evaluation-experiment--failures)
4. [Part C: Data (25 Private Universities in India)](#part-c-data-25-private-universities-in-india)
5. [Repository Structure](#repository-structure)
6. [AI Tools Used](#ai-tools-used)

---

## Part A: Build (On-Device AI Assistant)

### Architecture & Tech Stack
- **Local LLM (< 4B Parameters):** `qwen2.5:3b` (Q4 quantized via [Ollama](https://ollama.com/), ~1.9 GB) — no paid APIs, no cloud calls.
- **PDF Parser:** `PyMuPDF` (`pymupdf`) — extracts text while preserving exact page numbers and multi-column/table layout.
- **Embeddings:** `all-MiniLM-L6-v2` (~80 MB via `sentence-transformers`, runs locally on CPU).
- **Vector Database:** `ChromaDB` (persistent local storage in `./chroma_db`).
- **Orchestration:** Plain Python (minimal dependencies, easy to audit and run on the first try).
- **User Interface:** `Streamlit` with inline page citations, expandable source passages, and live sidebar metrics.
- **Resource Monitoring:** `psutil` (Python application RAM in MB) and Python `time` (latency in seconds).

### Key Features
- **100% Offline & Private:** Runs entirely on a standard laptop; no curriculum text or user queries ever leave the device.
- **Verifiable Page Citations:** Every answer cites source page number(s) inline and lets users inspect the exact retrieved passages.
- **Strict Grounding:** Explicitly refuses questions whose answers are not present in the document (`"I cannot find the answer in the provided document."`).
- **Live Metrics:** Displays response time (s) and Python app RAM usage (MB) in the sidebar for every query.

---

## Quick Start (Runs in Under 10 Minutes)

### 1. Prerequisites
- **Python 3.10+** (tested on Python 3.14.3 on Windows)
- **[Ollama](https://ollama.com/download)** installed and running

### 2. Pull the Local Model
```bash
ollama pull qwen2.5:3b
```

### 3. Clone the Repository & Install Dependencies
```bash
git clone <YOUR-GITHUB-REPO-URL>
cd reducate-ai-assistant

# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# On macOS / Linux:
# python3 -m venv .venv
# source .venv/bin/activate

# Install required packages
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Index the Curriculum PDF
Ensure `CS (AIDS).pdf` is placed in the project root folder, then run:
```bash
python ingest.py
```
This parses all 157 pages, creates overlapping text chunks (800 characters, 150-character overlap) with page-number metadata, computes local embeddings, and saves the index to `./chroma_db`.

### 5. Launch the Assistant UI
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser and ask questions about the curriculum.

---

## Part B: Measure (Evaluation, Experiment & Failures)

### Benchmark Design
We authored **25 test questions** grounded directly in `CS (AIDS).pdf`:
- **10 Easy:** Direct factual lookups (total credits, lecture/practical credit values, grading scale, course codes, committee members).
- **10 Hard:** Multi-row tables, cross-section lookups, and policy rules (EEC credit breakup, audit courses, UHV mentor ratio, SIP hours, PE-III vs. PE-IV electives).
- **5 Unanswerable:** Questions whose answers are not in the document (tuition fees, JEE Main cutoff, hostel/mess fees, 2024 placements, exam dates).

To reproduce the automated benchmark:
```bash
python eval.py
```
Change `TOP_K = 4` to `TOP_K = 8` (and update `EXPERIMENT_NAME`) in `eval.py` to reproduce the Before vs. After comparison.

### Before vs. After Comparison Table (`qwen2.5:3b`, 25 Questions)

| Metric | Before (`top_k=4`) | After (`top_k=8`) | Change |
| :--- | :--- | :--- | :--- |
| **Overall Accuracy** | 21 / 25 (84%) | **25 / 25 (100%)** | **+16%** |
| **Easy Accuracy** | 10 / 10 (100%) | **10 / 10 (100%)** | 0% |
| **Hard Accuracy** | 6 / 10 (60%) | **10 / 10 (100%)** | **+40%** |
| **Unanswerable Accuracy** | 5 / 5 (100%) | **5 / 5 (100%)** | 0% |
| **Hallucination Rate** | 1 / 25 (4%) | **0 / 25 (0%)** | **-4%** |
| **Avg Response Time** | **1.48 s** | 1.93 s | +0.45 s (+30%) |
| **Avg App RAM (Python)** | **604.6 MB** | 605.0 MB | +0.4 MB |

> **Notable Finding (PDF Typo Catch on Q7):** When asked for total Program Core (PC) credits, the model reported **55 credits** instead of 54. Manual verification confirmed a **typo inside the official AICTE PDF itself**: Page 17's header states `Credits: 55`, while Page 14 and the table total row state `54`.

### Three Worst Failures (Baseline `top_k=4`) & Proposed Fixes
1. **Q11 — EEC Credit Breakup (Missing Row + Arithmetic Error):**
   - *What happened:* Missed Semester VIII (`EEC402`, 7 credits) and miscalculated the sum of the remaining rows (`1.5 + 1.5 + 3 + 3 = 9`, reported `8` instead of `16`).
   - *Fix:* Increasing `top_k` from 4 to 8 resolved the missing row and produced the exact total (`16`). For production, add table-aware chunking and offload arithmetic to Python.
2. **Q17 — PE-III vs. PE-IV Electives (Conflated Categories):**
   - *What happened:* Returned only PE-IV topics (`GA / HMM / ANN / SVM`) for both PE-III and PE-IV, omitting PE-III (`Computer Vision / NLP / Speech Processing`).
   - *Fix:* Increasing `top_k` to 8 retrieved both adjacent rows from Page 121 together, fixing the answer completely.
3. **Q14 & Q16 — UHV Mentor Ratio & SIP Physical Health Hours (False Refusals):**
   - *What happened:* Replied `"I cannot find the answer in the provided document"` even though Page 152 (`1:20`) and Page 151 (`51 hours`) were present in retrieved context.
   - *Fix:* Increasing `top_k` to 8 eliminated both false refusals. Next step: add a lightweight local reranker (e.g., `bge-reranker-base`) and tune the refusal prompt to scan every retrieved source before declining.

*(Minor note on Q12: The baseline correctly listed all three Audit Courses, semesters, and credits, but appended a stray refusal sentence at the end. This disappeared in the `top_k=8` run.)*

---

## Part C: Data (25 Private Universities in India)

Using only **public data** (NIRF/NAAC standing, official university websites, and public program/intake info), we built a scored list of **25 private universities in India** best suited for an AI-enabled campus (e.g., **Coding Pro**).

Full scored dataset: **`part_c_private_universities_scored.csv`**

### Scoring Criteria (Total: 100 Points)

| Criterion | Weight | Description |
| :--- | :--- | :--- |
| **AI/CS Program Scale & Focus** | 25 | Dedicated B.Tech AI/DS, ML, CSE specializations, and intake size |
| **Industry / CoE Partnerships** | 20 | Existing Centers of Excellence, tech labs, and corporate tie-ups |
| **Placement & Career-Prep Priority** | 20 | Focus on tech placements, coding culture, and placement volume |
| **Research & Innovation Ecosystem** | 20 | NAAC/NIRF standing, incubators, hackathons, and R&D centers |
| **Digital Infra & Scalability** | 15 | Multi-campus footprint, LMS adoption, and readiness for AI-native tools |

### Top 5 Universities Ranked
1. **VIT (Vellore Institute of Technology) — 97/100:** Offers the most specialisations in both Computer Science and Artificial Intelligence. It also has excellent industry labs and a large number of placements – making it highly suitable for utilising AI powered testing and interview facilities as well as setting up AI/DS CoEs.
2. **BITS Pilani — 96/100:** A premier private institute with excellent research and entrepreneurial facilities and successful placements which are well-matched to advanced AI/DS CoEs.
3. **Manipal Institute of Technology (MAHE) — 92/100:** Recognised engineering institute with vibrant innovation facilities and international academic links.
4. **SRM Institute of Science & Technology — 92/100:** High numbers of students across multiple campuses majoring in AI and Data Science, coupled with strong preparations for effective campus placements.
5. **Amity University, Noida — 90/100:** Extensive multi-campus presence, specialised AI/DS programmes and well-established links with companies – making them highly suitable for implementing AI ‘copilots’ and testing facilities across their campuses.

---

## Repository Structure

```text
reducate-ai-assistant/
├── app.py                                 # Streamlit Q&A UI with citations & live metrics
├── ingest.py                              # PDF parsing, chunking & ChromaDB indexing
├── eval.py                                # Automated 25-question evaluation harness
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Excludes .venv/, chroma_db/, __pycache__/
├── CS (AIDS).pdf                          # 157-page AICTE B.Tech AI & DS curriculum
├── eval_baseline_qwen2.5_3b_k4_scored.csv # Part B baseline results (top_k=4)
├── eval_after_qwen2.5_3b_k8_scored.csv    # Part B improved results (top_k=8)
├── Part C explaination.docx               # Part C Scoring and top 5 explaination 
├── part_c_private_universities_scored.csv # Part C scored list of 25 private universities
├── reducate_ai_part_ab_report.pdf         # Full Part A & B evaluation report
└── README.md                              # Project documentation
```

---

## AI Tools Used
- **`qwen2.5:3b` (via Ollama):** On-device answer generation inside the assistant.
- **`all-MiniLM-L6-v2` (via `sentence-transformers`):** Local dense embeddings for ChromaDB retrieval.
- **Gemini:** Used for brainstorming architecture, drafting boilerplate `ingest.py`/`app.py`/`eval.py` code, structuring the Part C scoring criteria, and formatting documentation. All code was executed, tested, debugged, and verified locally.
