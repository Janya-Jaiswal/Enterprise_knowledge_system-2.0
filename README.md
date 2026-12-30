<p align="center">
  <img src="frontend/public/favicon.svg" width="80" alt="Enterprise Knowledge System Logo"/>
</p>

<h1 align="center">Enterprise Knowledge System 2.0</h1>

<p align="center">
  <strong>A production-grade, NLP-enhanced Hybrid RAG assistant for enterprise policy &amp; handbook retrieval with LangSmith observability</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Firebase-FFCA28?style=for-the-badge&logo=firebase&logoColor=black" alt="Firebase"/>
  <img src="https://img.shields.io/badge/Groq-qwen3.8--27b-FF6600?style=for-the-badge" alt="Groq LLM"/>
  <img src="https://img.shields.io/badge/LangSmith-Traced-1C3C3C?style=for-the-badge" alt="LangSmith"/>
  <img src="https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"/>
  <img src="https://img.shields.io/badge/RAG-Hybrid_%2B_Reranker-purple?style=flat-square" alt="RAG"/>
  <img src="https://img.shields.io/badge/NLP-NLTK_%2B_BM25_%2B_RRF-blue?style=flat-square" alt="NLP"/>
</p>

---

## ✨ Overview

**Enterprise Knowledge System 2.0** is a modular **Retrieval-Augmented Generation (RAG)** web application built for enterprise environments. It allows employees and supervisors to query company policies and handbooks in natural language and receive grounded, structured answers with interactive page-level citations — powered by **Hybrid + Reranker RAG**, **Groq (`qwen/qwen3.8-27b`)**, **ChromaDB**, **BM25**, **Firebase Firestore**, and **LangSmith**.

### Key Highlights

- 🧠 **5 Implemented RAG Architectures** — `basic`, `vectorless` (BM25), `hybrid` (Dense + BM25 RRF), `hybrid_rerank` *(active default)*, and `agentic_hybrid` (LangGraph `StateGraph`), selectable via `RAG_MODE`.
- 🔤 **Domain NLP Pipeline** — Intent classification, corpus-aware typo correction, NLTK lemmatization & stopword removal, HR acronym/synonym expansion, cross-page PDF merging, structure-aware chunking, and metadata enrichment.
- 📎 **Page-Level Citations & Preview Drawer** — Merges multiple chunks from the same page into a single citation tag with calibrated match percentages and an interactive excerpt drawer.
- 🔐 **Role-Based Access Control (RBAC)** — JWT-authenticated sessions (`Supervisor` and `Employee`). Both roles can view and query all documents; **only Supervisors can upload PDFs**, and all chat histories are strictly isolated per user.
- 📊 **LangSmith Observability & Benchmarking** — Full `@traceable` instrumentation across retrieval, reranking, and generation, plus an automated evaluation suite (`eval_langsmith.py`) tested on `handbook_rag_eval`.

---

## 📸 Screenshots

### Login — Clearance Card Authentication
![Login Page](docs/screenshots/login_page_v2.jpg)

### Supervisor Welcome & Document Ingestion Console
![Supervisor Console](docs/screenshots/supervisor_welcome_v2.jpg)

### Supervisor View — Structured Policy Table & Citations
![Supervisor View](docs/screenshots/query_supervisor_v2.jpg)

### Employee View — Typo-Tolerant Structured Query Interface
![Employee View](docs/screenshots/query_employee_v2.jpg)

### LangSmith Architecture Comparison (`handbook_rag_eval`)

#### Experiment Overview Table (All 5 Architectures, 15/15 Runs)
![LangSmith Experiment Comparison Table](docs/screenshots/langsmith_table.jpg)

#### Answer & LLM Quality Metrics (`answer_relevance`, `citation_accuracy`, `correctness`, `faithfulness`)
![LangSmith Quality Metrics](docs/screenshots/langsmith_metrics.png)

#### Latency (P50 / P99), Token Usage, Cost & Error Rate
| Latency (P50 & P99) | Token Usage (Input / Output) |
| :---: | :---: |
| ![LangSmith Latency](docs/screenshots/langsmith_latency.png) | ![LangSmith Tokens](docs/screenshots/langsmith_tokens.png) |

| Cost (Input / Output) | Error Rate |
| :---: | :---: |
| ![LangSmith Cost](docs/screenshots/langsmith_cost.png) | ![LangSmith Error Rate](docs/screenshots/langsmith_error_rate.png) |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    U["⚛️ React 19 UI (frontend/src/App.jsx)"] -->|"1. Login / JWT"| API["⚡ FastAPI Server (backend/main.py)"]
    API -->|"Verify User & Role"| FS["☁️ Firebase Firestore"]

    SUP["🛡️ Supervisor Uploads PDF"] -->|"2. POST /api/documents/upload"| ING["_ingest_pdf_bytes"]
    ING -->|"Merge Pages + Structure-Aware Split + NLP Metadata"| CHROMA["📦 ChromaDB (Cosine, 384-d)"]
    ING -->|"rag_suite.refresh_bm25()"| BM25["📑 In-Memory BM25Okapi + Corpus Vocab"]

    U -->|"3. Ask Question"| MSG["POST /api/chats/{id}/message"]
    MSG -->|"Save User Message"| FS
    MSG -->|"execute_rag(query, role)"| INTENT{"classify_query_intent (src/nlp.py)"}
    INTENT -->|"out_of_scope (greeting)"| GREET["Instant Polite Reply (0 tokens retrieved)"]
    INTENT -->|"policy_question / comparative_question"| SPELL["correct_query (Typo Fix)"]
    SPELL --> DENSE["Dense Vector Search (all-MiniLM-L6-v2 + ChromaDB)"]
    SPELL -->|"normalize_and_lemmatize + HR_SYNONYMS"| SPARSE["BM25 Sparse Search (rank_bm25)"]
    DENSE --> RRF["Reciprocal Rank Fusion (RRF)"]
    SPARSE --> RRF
    RRF -->|"Top 15 Candidates"| RERANK["Reranker + Calibrated Score Blending (min_score >= 0.35, top_k=3)"]
    RERANK --> GROUP["_group_docs_by_page (1 badge per page)"]
    GROUP --> LLM["🤖 Groq LLM (qwen/qwen3.8-27b)"]
    LLM -->|"Structured Answer + [1],[2] Citations"| FS
    LLM -.->|"@traceable"| LS["📊 LangSmith"]
    FS -->|"Return to UI"| U
```

---

## 🧩 Project Structure

```
Enterprise-Knowledge-System-2.0/
│
├── src/                              # Modular RAG & NLP Package
│   ├── __init__.py
│   ├── nlp.py                        # Intent classification, typo correction, NLTK lemmatization,
│   │                                 # HR synonym expansion, cross-page merging, structure-aware splitting,
│   │                                 # and metadata enrichment
│   ├── data_loader.py                # Multi-format loader (PDF cross-page merge, TXT, CSV, Excel, DOCX, JSON)
│   ├── embeddings.py                 # SentenceTransformer (all-MiniLM-L6-v2) + structure-aware splitter
│   ├── vectorstore.py                # ChromaDB PersistentClient (cosine space, SHA-256 deterministic IDs)
│   ├── search.py                     # Dense RAGRetriever with per-page diversity cap & @traceable
│   ├── pipeline.py                   # GroqLLM + AdvancedRAGPipeline + citation normalization
│   ├── rag_architectures.py          # All 5 RAG architectures (Basic, Vectorless, Hybrid, Hybrid+Rerank, Agentic)
│   └── ingest.py                     # CLI script to rebuild/upsert the ChromaDB vector store
│
├── backend/
│   ├── main.py                       # FastAPI REST API: Auth, Chat CRUD, RAG_MODE routing, PDF upload
│   ├── seed.py                       # Firestore default user seeding script
│   └── serviceAccountKey.json        # Firebase service account key (gitignored)
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                   # React 19 UI, FormattedMessage Markdown renderer, citation drawer
│   │   ├── index.css                 # Dark theme design tokens, chat & Markdown table/list styles
│   │   └── main.jsx                  # React entry point
│   ├── public/                       # Static assets (favicon)
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── docs/
│   ├── PROJECT_AND_NLP_EXPLANATION.md # Detailed architecture & NLP walkthrough
│   ├── comparison/                   # Hyperparameter tuning LangSmith screenshots
│   └── screenshots/                  # UI & LangSmith benchmark screenshots
│
├── data/
│   ├── pdf/                          # Source & uploaded PDFs (gitignored)
│   └── vector_store/                 # ChromaDB persistence directory (gitignored)
│
├── eval_langsmith.py                 # LangSmith benchmark across all 5 RAG architectures
├── eval_models_langsmith.py          # LangSmith benchmark across 4 LLMs (hybrid_rerank_rag)
├── tune_hyperparams_langsmith.py     # LangSmith 4-config hyperparameter tuning sweep
├── Dockerfile                        # Container image for backend deployment
├── .dockerignore                     # Excludes secrets, venv, and local data from Docker builds
├── .env                              # Environment variables & API keys (gitignored)
├── .gitignore                        # Secret & artifact exclusion rules
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Python project configuration
└── README.md
```

---

## 🧠 Deep-Dive: NLP Pipeline (`src/nlp.py`)

Standard RAG pipelines break on real employee queries because of typos (`"meals adn reak brake"`), abbreviations (`"PTO"`, `"FMLA"`), greetings (`"hi"`), and PDF page splits mid-sentence. Our NLP pipeline solves each of these:

1. **Query Intent Classification (`classify_query_intent` in [src/nlp.py](src/nlp.py))**:
   - `out_of_scope` (greetings/thanks like `"hi"`, `"hello"`) → returns an instant polite response with **0** retrieval calls and **0** citations.
   - `comparative_question` (queries containing `"compare"`, `"difference"`, `"vs"`, `"between"`, `"both"`) → expands the hybrid candidate pool (`candidate_k=15–20`) so both sides of a comparison are retrieved.
   - `policy_question` → standard retrieval pipeline.

2. **Corpus-Aware Typo & Fuzzy Correction (`correct_query` in [src/rag_architectures.py](src/rag_architectures.py) & `correct_query_typos` in [src/nlp.py](src/nlp.py))**:
   - Replaces common typos via `_COMMON_TYPOS` (`adn` → `and`, `reak` → `rest`, `brake`/`brks` → `break`, `meels` → `meals`, etc.).
   - For unknown words `>= 4` chars, uses `difflib.get_close_matches(..., cutoff=0.74)` against `_DOMAIN_VOCAB | self.corpus_vocab` (built from all indexed handbook text).
   - **Important design choice:** The clean corrected query (without synonym stuffing) is embedded for dense search so cosine similarity scores remain sharp and un-diluted.

3. **Lexical Normalization & HR Synonym Expansion (`normalize_and_lemmatize` in [src/nlp.py](src/nlp.py))**:
   - Removes NLTK English stopwords and lemmatizes verbs/nouns using NLTK `WordNetLemmatizer` (`"policies"` → `"policy"`, `"taking"` → `"take"`).
   - Expands HR acronyms/synonyms via `HR_SYNONYMS` (`pto` → `paid time off vacation holiday`, `fmla` → `family medical leave act`, `sick` → `illness medical health diagnosis preventive`, `pay` → `salary wage compensation review`) for **BM25** sparse retrieval.

4. **Cross-Page Merging & Structure-Aware Chunking (`merge_pages_for_cross_page_chunking` & `structure_aware_split` in [src/nlp.py](src/nlp.py))**:
   - Merges all pages of a PDF while tracking character-offset spans per page so policies that cross page boundaries (e.g., Page 11 → Page 12) are not cut in half.
   - Splits on policy section headings (`A. ...`, `I. ...`, `1. ...`) and paragraph boundaries (`chunk_size=1000`, `chunk_overlap=200`), recording `page` as `"11-12"` when a chunk spans pages.

5. **Metadata Enrichment (`enrich_chunk_metadata` in [src/nlp.py](src/nlp.py))**:
   - Extracts `section_heading`, `policy_topics` (e.g., `sick_leave`, `vacation_pto`, `harassment`, `jury_duty`, `compensation`), and `durations_mentioned` (e.g., `90 calendar days`) into ChromaDB metadata.

6. **Page-Level Citation Grouping & Format Normalization (`_group_docs_by_page` & `_filter_cited_sources` in [src/rag_architectures.py](src/rag_architectures.py) & [src/pipeline.py](src/pipeline.py))**:
   - Groups surviving chunks by `(source, page)` so multiple chunks from the same page produce **one citation badge** with merged excerpts and the highest match score.
   - Normalizes `[1]`, `[1, 2]`, and `【N†...】` citation markers into sequential `[1]`, `[2]` tags, and clears sources if the LLM declines to answer.

---

## 🔬 RAG Architectures: Pipelines, Code Locations & Benchmark

All five architectures are implemented in [src/rag_architectures.py](src/rag_architectures.py) (`RAGArchitectureSuite`) and selectable in [backend/main.py](backend/main.py) via `RAG_MODE`:

### 1. Basic RAG (`RAG_MODE=basic`)
- **Pipeline:** `Query → Typo Fix → all-MiniLM-L6-v2 Embedding → ChromaDB Cosine Search (top_k=6, min_score=0.25) → Page Grouping → Groq LLM`
- **Code:** `src/search.py` (`RAGRetriever`), `src/pipeline.py` (`AdvancedRAGPipeline`), and `src/rag_architectures.py` (`run_basic`).
- **Pros/Cons:** Fast and simple, but dense vectors alone can miss exact policy keywords/acronyms and occasionally retrieve low-precision chunks.

### 2. Vectorless RAG (`RAG_MODE=vectorless`)
- **Pipeline:** `Query → Typo Fix → NLTK Lemmatization + HR Synonyms → BM25Okapi Lexical Search → Page Grouping → Groq LLM`
- **Code:** `src/rag_architectures.py` (`_bm25_retrieve`, `run_vectorless`) + `src/nlp.py` (`normalize_and_lemmatize`).
- **Pros/Cons:** Strong on exact terms (e.g., `1,250 hours`, `COBRA`, `90 calendar days`), zero vector DB required, but misses purely semantic paraphrases.

### 3. Hybrid RAG (`RAG_MODE=hybrid`)
- **Pipeline:** `Query → Intent Check → Typo Fix → [Dense Cosine Search + BM25 Search] → Reciprocal Rank Fusion (RRF, k=60) → Page Grouping → Groq LLM`
- **Code:** `src/rag_architectures.py` (`_hybrid_retrieve`, `run_hybrid`).
- **Pros/Cons:** Combines semantic recall with exact keyword precision; fastest end-to-end latency in our benchmark (`911 ms`), though top-k ordering isn't jointly re-scored.

### 4. Hybrid + Re-ranker RAG (`RAG_MODE=hybrid_rerank` — **Active Production Default**)
- **Pipeline:** `Query → Intent Check → Typo Fix → Hybrid RRF (15 candidates) → Reranker (CrossEncoder if cached locally, else Groq Listwise Reranker) + Calibrated Score Blending (0.65 * prob + 0.35 * dense_score >= 0.35, top_k=3) → Page Grouping → Groq LLM`
- **Code:** `src/rag_architectures.py` (`_hybrid_rerank_retrieve`, `run_hybrid_reranker`), wired as default in `backend/main.py` (`execute_rag`).
- **Pros/Cons:** Prunes irrelevant RRF candidates before the LLM sees them, yielding the **highest Faithfulness (`0.933`)** and **lowest token usage (`813.0` tokens/query)** while keeping latency practical (`~3.3s`).

### 5. Agentic Hybrid RAG (`RAG_MODE=agentic_hybrid`)
- **Pipeline (LangGraph `StateGraph`):** `START → classify_and_rewrite → (SKIP → direct_reply | RETRIEVE → hybrid_retrieve → grade_documents → (YES → generate | NO & retries <= 1 → rewrite loop | else → generate_empty)) → END`
- **Code:** `src/rag_architectures.py` (`_build_agentic_graph`, `run_agentic_hybrid`).
- **Pros/Cons:** Self-correcting with **1.000 Citation Accuracy**, but makes multiple LLM calls per query (~16.9s avg latency, ~2,183.5 tokens/query).

---

### Experimental Benchmark on LangSmith (`handbook_rag_eval`, 15 Examples)

Evaluated via [eval_langsmith.py](eval_langsmith.py) on `https://aws.api.smith.langchain.com` using `openai/gpt-oss-120b` (generator) and `openai/gpt-oss-20b` (LLM-as-judge):

| Architecture | Correctness | Faithfulness | Answer Relevance | Citation Accuracy | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`basic_rag`** | `0.820` | `0.717` | `0.887` | `0.867` | `4,864.7` | `1,620.6` |
| **`vectorless_rag`** | `0.900` | `0.687` | `0.835` | `0.967` | `6,176.5` | `1,668.1` |
| **`hybrid_rag`** | **`0.900`** | `0.827` | **`0.967`** | `0.933` | **`911.0`** | `1,105.4` |
| **`hybrid_reranker_rag`** *(Default)* | **`0.900`** | **`0.933`** | `0.900` | `0.967` | `3,268.4` | **`813.0`** |
| **`agentic_hybrid_rag`** | `0.833` | `0.927` | `0.853` | **`1.000`** | `16,930.7` | `2,183.5` |

> **Why `hybrid_reranker_rag` was chosen as the production default:**
> - Tied for #1 in **Correctness (`0.900`)** and #1 in **Faithfulness (`0.933`)** — minimizing hallucinations on compliance/HR questions.
> - **Lowest token consumption (`813.0` tokens/query)** because the reranker filters out noisy chunks before generation.
> - **~5× faster than `agentic_hybrid_rag`** (`3.27s` vs `16.93s`) while maintaining `0.967` citation accuracy.
> - Use **`hybrid_rag`** when sub-second latency (`911 ms`) matters most, and **`agentic_hybrid_rag`** when multi-hop query rewriting and self-grading justify higher latency.

---

### Multi-LLM Benchmark on `hybrid_rerank_rag` (`handbook_rag_eval`, 15 Examples)

Evaluated via [eval_models_langsmith.py](eval_models_langsmith.py) (`top_k=3`, judged by `gemini-3.5-flash-lite`) across three Groq models and Google Gemini:

| Model | Provider | Correctness | Faithfulness | Answer Relevance | Citation Accuracy | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen/qwen3.8-27b`** *(Default)* | Groq | **`0.987`** | **`0.993`** | **`1.000`** | **`1.000`** | **`2,028.2`** | `572.5` |
| **`openai/gpt-oss-120b`** | Groq | `0.953` | `0.960` | **`1.000`** | `0.967` | `3,244.7` | `770.1` |
| **`openai/gpt-oss-20b`** | Groq | `0.940` | `0.980` | **`1.000`** | **`1.000`** | `4,498.3` | `778.5` |
| **`gemini-3.5-flash-lite`** | Google | `0.933` | `0.967` | **`1.000`** | `0.967` | `9,873.9` | **`537.8`** |

> **Why `qwen/qwen3.8-27b` was chosen over Gemini 3.5 Flash Lite, GPT-OSS-120B, and GPT-OSS-20B:**
> - **Highest Accuracy & Groundedness:** `qwen/qwen3.8-27b` led every model on **Correctness (`0.987`)** and **Faithfulness (`0.993`)**, meaning virtually zero hallucinations on policy rules and calculations.
> - **Perfect Relevance & Citations:** Tied for #1 on **Answer Relevance (`1.000`)** and **Citation Accuracy (`1.000`)**, consistently citing `[1]`, `[2]` inline without dropping or inventing sources.
> - **4.9× Faster than Gemini 3.5 Flash Lite:** Averaged **`2,028.2 ms`** vs **`9,873.9 ms`** for `gemini-3.5-flash-lite` (and faster than both `gpt-oss-120b` at `3,244.7 ms` and `gpt-oss-20b` at `4,498.3 ms`).
> - **Token-Efficient:** Used **`572.5` avg tokens/query** — ~26% fewer tokens than `gpt-oss-120b` (`770.1`) and `gpt-oss-20b` (`778.5`), and nearly on par with `gemini-3.5-flash-lite` (`537.8`) while delivering higher correctness (`0.987` vs `0.933`).

#### Multi-LLM LangSmith Experiment Table (`#13`–`#17`, 15/15 Runs)
![LangSmith Multi-LLM Table](docs/screenshots/langsmith_llm_table.jpg)

#### Combined Comparison Across All 9 Experiments (5 Architectures + 4 LLMs)
> **Note:** The evaluation of the LLMs (`#13` `openai/gpt-oss-120b`, `#14` `openai/gpt-oss-20b`, `#15` `qwen/qwen3.8-27b`, and `#17` `gemini-3.5-flash-lite`) is shown in the `langsmith_all_*.png` charts below (`langsmith_all_metrics.png`, `langsmith_all_latency.png`, `langsmith_all_tokens.png`, `langsmith_all_cost.png`, and `langsmith_all_error_rate.png`).

![LangSmith All Quality Metrics](docs/screenshots/langsmith_all_metrics.png)

| Latency (P50 & P99) | Token Usage (Input / Output) |
| :---: | :---: |
| ![LangSmith All Latency](docs/screenshots/langsmith_all_latency.png) | ![LangSmith All Tokens](docs/screenshots/langsmith_all_tokens.png) |

| Cost (Input / Output) | Error Rate |
| :---: | :---: |
| ![LangSmith All Cost](docs/screenshots/langsmith_all_cost.png) | ![LangSmith All Error Rate](docs/screenshots/langsmith_all_error_rate.png) |

---

### Hyperparameter Tuning (`hybrid_rerank_rag` + `qwen/qwen3.8-27b`)

Evaluated via [tune_hyperparams_langsmith.py](tune_hyperparams_langsmith.py) on the **`hyperparameter tuning`** dataset (`15` examples, judged by `gemini-3.5-flash-lite`) across four targeted configurations:

| Config | `top_k` | `candidate_k` | `min_score` | `temp` | Correctness | Faithfulness | Relevance | Citation Acc. | Context Precision | Chunks Used | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`strict_precision`** *(Active Default)* | `3` | `15` | `0.35` | `0.0` | **`0.987`** | **`0.993`** | **`1.000`** | **`1.000`** | **`0.900`** | **`1.20`** | `7,939.4` | **`659.0`** |
| **`baseline`** | `5` | `15` | `0.25` | `0.1` | **`0.987`** | `0.987` | **`1.000`** | **`1.000`** | `0.833` | `1.60` | **`6,237.6`** | `731.1` |
| **`balanced_deterministic`** | `5` | `20` | `0.30` | `0.0` | `0.953` | **`0.993`** | **`1.000`** | `0.967` | `0.823` | `1.53` | `11,412.5` | `737.8` |
| **`higher_recall`** | `6` | `25` | `0.20` | `0.1` | `0.940` | `0.980` | **`1.000`** | **`1.000`** | **`0.900`** | `1.73` | `11,353.9` | `774.6` |

> **Hyperparameter Tuning Takeaways:**
> - **`strict_precision` (`top_k=3, candidate_k=15, min_score=0.35, temp=0.0`):** Achieved the highest **Context Precision (`0.900`)**, **Correctness (`0.987`)**, **Faithfulness (`0.993`)**, **Relevance (`1.000`)**, and **Citation Accuracy (`1.000`)** while using the **fewest chunks (`1.20`)** and **fewest tokens (`659.0`)**.
> - **`baseline` (`top_k=5, candidate_k=15, min_score=0.25, temp=0.1`):** Fastest average latency (`6,237.6 ms`) with identical `0.987` correctness and `1.000` relevance/citations.
> - **Why `higher_recall` & `balanced_deterministic` scored lower:** Widening `candidate_k` to `20–25` and lowering `min_score` to `0.20` admitted noisier chunks, nearly doubling latency (`~11.4 s`) and reducing correctness (`0.940` / `0.953`).

#### LangSmith Hyperparameter Tuning Visual Comparison

![Hyperparameter Tuning Table](docs/comparison/tuning_table.png)

| Feedback Metrics | Latency (P50 & P99) |
| :---: | :---: |
| ![Tuning Feedback Metrics](docs/comparison/tuning_feedback_metrics.png) | ![Tuning Latency](docs/comparison/tuning_latency.png) |

| Token Usage (Input / Output) | Cost & Error Rate |
| :---: | :---: |
| ![Tuning Tokens](docs/comparison/tuning_tokens.png) | ![Tuning Cost and Errors](docs/comparison/tuning_cost_and_errors.png) |

---

## 🔄 Why LangChain + LangGraph?

- **LangChain** powers the linear components (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `ChatGroq`, `SystemMessage`/`HumanMessage`) used by Basic, Vectorless, Hybrid, and Hybrid+Reranker RAG—where execution is a single-pass DAG with zero branching loops.
- **LangGraph** (`StateGraph`) powers **Agentic Hybrid RAG** (`_build_agentic_graph` in `src/rag_architectures.py`), which requires conditional routing, shared `AgentState`, and cyclic retry loops (`classify_and_rewrite` → `hybrid_retrieve` → `grade_documents` → loop back on low relevance).

---

## 🔒 Role-Based Access Control (RBAC)

| Capability | Employee | Supervisor |
| :--- | :---: | :---: |
| Query chatbot over all ingested documents | ✅ | ✅ |
| View page-level citations & excerpt drawer | ✅ | ✅ |
| Create, view, and delete **own** chats | ✅ | ✅ |
| Access other users' conversations | ❌ | ❌ |
| Upload & ingest PDF documents | ❌ | ✅ |

- Document retrieval is **shared** across both roles (no document-level role filtering).
- **Chat Isolation:** Every `/api/chats/*` endpoint verifies `chat_data["user_id"] == current_user["id"]`.

---

## 💾 Firestore Data Schema

```
📁 /users/{user_id}
  ├── username: "Supervisor User"
  ├── email: "supervisor@company.com"
  ├── password: "$2b$12$...[BCrypt Hash]"
  ├── role: "Supervisor"
  └── created_at: "2026-12-30T..."

📁 /chats/{chat_id}
  ├── user_id: "{user_id}"
  ├── username: "Supervisor User"
  ├── role: "Supervisor"
  ├── title: "Sick leave policy"
  ├── created_at: "2026-12-30T..."
  ├── updated_at: "2026-12-30T..."
  │
  └── 📁 /messages/{message_id}
        ├── role: "user" | "assistant"
        ├── content: "..."
        ├── timestamp: "2026-12-30T..."
        └── sources: [{source, page, score, preview}, ...]
```

---

## 🚀 Getting Started

### 1. Environment Configuration (`.env`)

```env
GROQ_API_KEY="your_groq_api_key"
GROQ_MODEL="qwen/qwen3.8-27b"
FIREBASE_CREDENTIALS_PATH="backend/serviceAccountKey.json"
JWT_SECRET="your_strong_random_secret"
RAG_MODE="hybrid_rerank"
RAG_MIN_SCORE="0.35"

# LangSmith Observability
LANGSMITH_TRACING="true"
LANGSMITH_ENDPOINT="https://aws.api.smith.langchain.com"
LANGSMITH_API_KEY="your_langsmith_api_key"
LANGSMITH_PROJECT="enterprise-knowledge-system"
LANGSMITH_AGENT_ID="enterprise-knowledge-system"
LANGSMITH_AGENT_ENVIRONMENT="local"
```

### 2. Install Dependencies & Seed Users

```bash
pip install -r requirements.txt
python backend/seed.py
```

Default seeded accounts:
- **Supervisor:** `supervisor@company.com` / `supervisor123`
- **Employee:** `employee@company.com` / `employee123`

### 3. Build/Rebuild Vector Store (Optional CLI)

```bash
python -m src.ingest
```

### 4. Run Backend & Frontend

```bash
# Terminal 1 — Backend (http://127.0.0.1:8000)
python backend/main.py

# Terminal 2 — Frontend (http://localhost:5173 or next available port)
cd frontend
npm install
npm run dev
```

### 5. Run LangSmith Evaluation Benchmark

```bash
python eval_langsmith.py
# Or evaluate specific architectures:
python eval_langsmith.py --only hybrid_rag hybrid_reranker_rag agentic_hybrid_rag
```

---

## 🐳 Future Deployment (Docker & Hugging Face Spaces)

A [Dockerfile](Dockerfile) and [.dockerignore](.dockerignore) are included in the repository for containerized backend deployment.

### Deploy Backend for Free on Hugging Face Spaces (Docker Space)
Because the backend loads `all-MiniLM-L6-v2` + `PyTorch` + `ChromaDB` (~700–900 MB RAM), **Hugging Face Spaces (CPU Basic — Free 16 GB RAM, 2 vCPU, 50 GB disk)** is recommended over 512 MB free-tier hosts:

1. Create a new Space at **[huggingface.co/new-space](https://huggingface.co/new-space)** with **Docker → Blank** and **CPU basic (free)**.
2. Set the container port to **`7860`** (Hugging Face Spaces' default port) by updating `EXPOSE 7860` and `--port 7860` in `Dockerfile` (or setting `PORT=7860`).
3. In **Space Settings → Variables and secrets**, add:
   - **Secrets:** `GROQ_API_KEY`, `JWT_SECRET`, `FIREBASE_CREDENTIALS_JSON` *(single-line JSON from `backend/serviceAccountKey.json`)*, and optionally `LANGSMITH_API_KEY`.
   - **Variables:** `ENV=production`, `GROQ_MODEL=qwen/qwen3.8-27b`, `RAG_MODE=hybrid_rerank`, `RAG_MIN_SCORE=0.35`, `CORS_ORIGINS=https://<your-frontend-domain>.vercel.app`.
4. Push the repository to the Space's Git remote (or connect it). Your backend API will be live at `https://<your-username>-<space-name>.hf.space`.
5. Deploy `frontend/` on **Vercel** (Root Directory: `frontend`, Build Command: `npm run build`, Output Directory: `dist`) with `VITE_API_BASE_URL=https://<your-username>-<space-name>.hf.space`.

### Local Docker Test
```bash
docker build -t enterprise-knowledge-backend .
docker run -p 8000:8000 --env-file .env enterprise-knowledge-backend
```

---

## 🔌 API Reference

| Method | Endpoint | Auth | Description |
| :---: | :--- | :---: | :--- |
| `GET` | `/` | ❌ | API root status |
| `GET` | `/health` | ❌ | Health check and indexed ChromaDB chunk count |
| `POST` | `/api/auth/register` | ❌ | Register a new Employee account |
| `POST` | `/api/auth/login` | ❌ | Authenticate and receive JWT token |
| `GET` | `/api/auth/me` | 🔐 | Get current user profile |
| `GET` | `/api/chats` | 🔐 | List all chats for the authenticated user |
| `POST` | `/api/chats/create` | 🔐 | Create a new chat session |
| `GET` | `/api/chats/{id}` | 🔐 | Get chat messages (ownership verified) |
| `DELETE` | `/api/chats/{id}` | 🔐 | Delete a chat (ownership verified) |
| `POST` | `/api/chats/{id}/message` | 🔐 | Send a message and receive RAG response |
| `POST` | `/api/documents/upload` | 🛡️ | Upload PDF for ingestion (**Supervisor only**, ≤ 20 MB) |
