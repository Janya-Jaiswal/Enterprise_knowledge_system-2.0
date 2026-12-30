# Enterprise Knowledge System 2.0 — Complete Project & NLP Explanation

## 1. Project Overview

**Enterprise Knowledge System 2.0** is a role-based Retrieval-Augmented Generation (RAG) web application that lets employees and supervisors query internal company policies and handbooks in natural language with page-level citations and persistent chat history.

### Core Stack

| Layer | Technology | Role in Project |
| :--- | :--- | :--- |
| **Frontend** | React 19 + Vite 8 (`frontend/src/App.jsx`, `frontend/src/index.css`) | Login/registration, chat UI, sidebar history, supervisor PDF upload, citation preview drawer |
| **Backend API** | FastAPI (`backend/main.py`) | JWT authentication, RBAC enforcement, chat CRUD, PDF ingestion, RAG orchestration |
| **Database** | Firebase Cloud Firestore | Stores users (`/users`), chat sessions (`/chats`), and messages (`/chats/{id}/messages`) |
| **Vector Store** | ChromaDB (`data/vector_store`, `hnsw:space="cosine"`) | Stores 384-dimensional embeddings and chunk metadata (`page`, `policy_topics`, `section_heading`, etc.) |
| **Embedding Model** | `all-MiniLM-L6-v2` (`src/embeddings.py`) | Converts text chunks and user queries into 384-d dense vectors |
| **NLP Module** | NLTK + regex + `difflib` (`src/nlp.py`) | Intent classification, typo correction, lemmatization, HR synonym expansion, structure-aware chunking, metadata enrichment |
| **Reranker** | Local `cross-encoder/ms-marco-MiniLM-L-6-v2` or Groq listwise reranker (`src/rag_architectures.py`) | Re-scores `(query, chunk)` candidates after Hybrid RRF retrieval |
| **LLM** | Groq `openai/gpt-oss-120b` (`src/pipeline.py`) | Generates grounded answers with inline `[1]`, `[2]` citations |
| **Observability** | LangSmith (`@traceable`, `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`) | Traces retrieval, reranking, LLM calls, latency, and token usage |

---

## 2. Complete Project Workflow

```mermaid
flowchart TD
    U["User (React UI)"] -->|"1. Login / JWT"| API["FastAPI Backend"]
    API -->|"Verify User & Role"| FS["Firebase Firestore"]

    SUP["Supervisor Uploads PDF"] -->|"2. /api/documents/upload"| ING["_ingest_pdf_bytes"]
    ING -->|"Merge Pages + Structure-Aware Split + NLP Metadata"| CHROMA["ChromaDB Vector Store"]
    ING -->|"rag_suite.refresh_bm25()"| BM25["In-Memory BM25 Index"]

    U -->|"3. Ask Question"| MSG["/api/chats/{id}/message"]
    MSG -->|"Save User Message"| FS
    MSG -->|"execute_rag(query, role)"| INTENT{"classify_query_intent"}
    INTENT -->|"out_of_scope (greeting)"| GREET["Instant Greeting Reply"]
    INTENT -->|"policy_question / comparative_question"| SPELL["correct_query (Typo Fix)"]
    SPELL --> DENSE["Dense Cosine Search (ChromaDB)"]
    SPELL -->|"normalize_and_lemmatize + HR Synonyms"| SPARSE["BM25 Sparse Search"]
    DENSE --> RRF["Reciprocal Rank Fusion (RRF)"]
    SPARSE --> RRF
    RRF -->|"Top 15-20 Candidates"| RERANK["Hybrid Reranker (min_score >= 0.25)"]
    RERANK --> GROUP["_group_docs_by_page"]
    GROUP --> LLM["Groq LLM (openai/gpt-oss-120b)"]
    LLM -->|"Answer + Normalized [1],[2] Citations"| FS
    FS -->|"Return to UI"| U
```

### A. Authentication & RBAC Workflow
1. **Login / Registration**: `POST /api/auth/register` creates `Employee` accounts (passwords hashed with `bcrypt`, emails normalized to lowercase). Default `Supervisor` and `Employee` accounts are seeded via `backend/seed.py`.
2. **JWT Verification**: `POST /api/auth/login` issues a signed `HS256` JWT. Protected routes call `get_current_user` to decode the token and verify the user in Firestore.
3. **Upload & Chat RBAC**:
   - Only `Supervisor` users can upload PDFs to `POST /api/documents/upload`.
   - Both `Supervisor` and `Employee` users can view and query all ingested documents without document-level role filtering.
4. **Chat Isolation**: Every `/api/chats/*` endpoint checks `chat_data["user_id"] == current_user["id"]`.

### B. PDF Ingestion Workflow (`_ingest_pdf_bytes` in `backend/main.py` & `src/data_loader.py`)
1. `Supervisor` uploads a PDF (≤ 20 MB, validated for `.pdf` extension and `%PDF-` header), which is also saved to `data/pdf/`.
2. `PdfReader` (or `PyPDFLoader` in `src/data_loader.py`) extracts text per page with 1-based `page` numbering.
3. `merge_pages_for_cross_page_chunking` (`src/nlp.py`) merges all pages of a PDF into one continuous text while tracking character-offset spans for each page.
4. `structure_aware_split` (`src/nlp.py`) splits on policy section headings (`A. ...`, `I. ...`, `1. ...`) and paragraph boundaries (`chunk_size=1000`, `chunk_overlap=200`), resolving cross-page spans (e.g., `page: "11-12"` when a policy spans pages).
5. `enrich_chunk_metadata` (`src/nlp.py`) attaches `section_heading`, `policy_topics`, and `durations_mentioned` to ChromaDB metadata.
6. `EmbeddingManager.generate_embeddings` encodes chunks with `all-MiniLM-L6-v2` (384-d), `VectorStore.add_documents` upserts them with deterministic SHA-256 IDs, and `rag_suite.refresh_bm25()` updates the in-memory BM25 index.

---

## 3. How NLP Works in This Project

All custom NLP components live in `src/nlp.py`, `src/embeddings.py`, and `src/rag_architectures.py`.

### Step 1: Query Intent Classification (`classify_query_intent` in `src/nlp.py`)
Runs at the start of `execute_rag` in `backend/main.py`:
- **`out_of_scope`** (e.g., `"hi"`, `"hello"`, `"thanks"`): Returns a polite greeting immediately without running vector search or spending LLM tokens, with `sources: []`.
- **`comparative_question`** (contains `"compare"`, `"difference"`, `"vs"`, `"between"`, `"both"`): Expands the hybrid candidate pool (`candidate_k=20` instead of `15`) so both sides of a comparison are retrieved.
- **`policy_question`**: Standard retrieval (`candidate_k=15`).

### Step 2: Spell / Typo Correction (`correct_query` in `src/rag_architectures.py` & `correct_query_typos` in `src/nlp.py`)
- Fixes common short typos via `_COMMON_TYPOS` (`adn` → `and`, `reak` → `rest`, `brake`/`brks` → `break`, `meels` → `meals`, etc.).
- For words `>= 4` characters not found in `_DOMAIN_VOCAB | self.corpus_vocab` (built from all words in the indexed handbook), uses `difflib.get_close_matches(..., cutoff=0.74)` against the corpus vocabulary.
- Example: `"meals adn reak brake"` → `"meals and rest break"`.
- The clean corrected query is sent to dense retrieval (preserving accurate cosine similarity without synonym dilution) and to the reranker.

### Step 3: Lexical Normalization & HR Synonym Expansion (`normalize_and_lemmatize` in `src/nlp.py`)
Used by BM25 indexing and sparse search (`_bm25_retrieve`):
- **Stopword Removal & Lemmatization**: Strips NLTK English stopwords and lemmatizes verbs and nouns using NLTK `WordNetLemmatizer` (`"policies"` → `"policy"`, `"taking"` → `"take"`).
- **HR Synonym Expansion (`HR_SYNONYMS`)**: Expands acronyms and domain terms during BM25 query tokenization (`pto` → `paid time off vacation holiday`, `fmla` → `family medical leave act`, `sick` → `illness medical health diagnosis preventive`, `pay` → `salary wage compensation review`, `attire`/`grooming` → `dress code`).

### Step 4: Hybrid Retrieval (Dense Vector + Sparse BM25 + RRF)
- **Dense Retrieval (`_dense_retrieve`)**: Embeds the typo-corrected query with `all-MiniLM-L6-v2` and queries ChromaDB (`cosine` space, `score = 1 - distance`), preserving `dense_score`.
- **Sparse Retrieval (`_bm25_retrieve`)**: Scores the NLP-tokenized corpus with `BM25Okapi` (`rank_bm25`).
- **Reciprocal Rank Fusion (`_hybrid_retrieve`)**: Combines dense and sparse rankings using `RRF_score = sum(1 / (60 + rank))` and passes the top 15–20 candidates to the reranker.

### Step 5: Reranking & Score Calibration (`_hybrid_rerank_retrieve` in `src/rag_architectures.py`)
- If `cross-encoder/ms-marco-MiniLM-L-6-v2` is cached locally, scores `(clean_query, chunk)` pairs jointly, converts logits to `[0, 1]` via `1 / (1 + exp(-(logit + 4.0) / 2.0))`, and blends `0.65 * prob + 0.35 * dense_score`.
- Otherwise, uses a fast Groq listwise reranker over the candidates and blends `0.65 * rank_prob + 0.35 * dense_score`.
- Filters out any chunk below `RAG_MIN_SCORE` (`0.25`).

### Step 6: Page-Level Citation Grouping & Grounded Generation (`_group_docs_by_page` & `_generate_with_citations`)
- Groups surviving chunks by `(source, page)` so multiple chunks from the same page produce **one citation badge** (keeping the highest match score and merging excerpts).
- Prompts Groq (`openai/gpt-oss-120b`) to answer strictly from the excerpts and cite inline with `[1]`, `[2]`.
- `_filter_cited_sources` normalizes `[1]`, `[1, 2]`, and `【N†...】` citation formats, renumbers cited tags sequentially, and strips all sources if the LLM declines to answer.

---

## 4. Status of RAG Architectures in This Project

All five RAG architectures are **implemented** in `src/rag_architectures.py` and selectable via `RAG_MODE` in `.env` (defaulting to `hybrid_rerank` in `backend/main.py`):

| Architecture | `RAG_MODE` Value | Where Implemented | Status |
| :--- | :--- | :--- | :--- |
| **Basic RAG** (Dense Cosine) | `basic` | `src/search.py` (`RAGRetriever`) + `src/pipeline.py` (`AdvancedRAGPipeline`) / `RAGArchitectureSuite.run_basic` | **Implemented** |
| **Vectorless RAG** (NLP BM25) | `vectorless` | `src/rag_architectures.py` (`RAGArchitectureSuite.run_vectorless`) | **Implemented** |
| **Hybrid RAG** (Dense + BM25 RRF) | `hybrid` | `src/rag_architectures.py` (`RAGArchitectureSuite.run_hybrid`) | **Implemented** |
| **Hybrid + Re-ranker RAG** | `hybrid_rerank` | `src/rag_architectures.py` (`RAGArchitectureSuite.run_hybrid_reranker`) | **Implemented & Active Default** |
| **Agentic Hybrid RAG** (LangGraph) | `agentic_hybrid` | `src/rag_architectures.py` (`RAGArchitectureSuite.run_agentic_hybrid` with `StateGraph`) | **Implemented** |

Additionally, the LangSmith evaluation script comparing all five architectures is implemented in `eval_langsmith.py` and ready to run once you choose the evaluation dataset.
