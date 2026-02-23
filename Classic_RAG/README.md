# Document Q&A Assistant — Classic RAG

> **Gen AI Engineer Assignment — Option 1**
> Upload documents. Ask questions. Get grounded answers with exact page references.
> **Mistral 7B · FAISS · LangChain 0.2.16 · Gradio 6.6.0 · 100% Local · Zero API Keys**

---

## Quick Links

- [Quick Setup](#1-quick-setup-instructions)
- [Architecture](#2-architecture-overview)
- [Production Plan](#3-productionization-plan)
- [RAG Approach & Design](#4-rag--llm-approach--design-decisions)
- [Key Technical Decisions](#5-key-technical-decisions)
- [Engineering Standards](#6-engineering-standards)
- [AI Tools Usage](#7-ai-tools-usage)
- [What I'd Improve](#8-what-id-improve-with-more-time)
- [Troubleshooting](#troubleshooting)

---

## 1. Quick Setup Instructions

### Prerequisites

| Requirement | Minimum | Notes |
|---|---|---|
| OS | Windows 10 / macOS 12 / Ubuntu 20.04 | Tested on Windows 11 |
| Python | 3.11 | Via Anaconda recommended |
| RAM | 8 GB | 16 GB recommended |
| Disk | 10 GB free | Mistral model = 4.1 GB |
| CPU | Intel i5 / AMD Ryzen 5 | No GPU required |

---

### Step 1 — Install Ollama

Ollama runs Mistral 7B locally. Install it once and it stays running as a background service.

**Windows**
1. Download from [https://ollama.com/download](https://ollama.com/download)
2. Run `OllamaSetup.exe` — accept all defaults
3. Ollama starts automatically after installation

**macOS**
```bash
# Download from https://ollama.com/download  OR
brew install ollama
```

**Linux (Ubuntu/Debian)**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Verify Ollama installed:**
```bash
ollama --version
# Expected: ollama version 0.5.x
```

---

### Step 2 — Pull Mistral Model

Downloads ~4.1 GB. Only needed once.

```bash
ollama pull mistral
```

**Start the Ollama server** (keep this terminal open while using the app):
```bash
ollama serve
```

**Verify Mistral works:**
```bash
ollama run mistral "Say hello in one sentence"
# Press Ctrl+D or type /bye to exit
```

**Exact version used in this project:**
```
ollama version 0.5.x
Model: mistral:latest (Mistral 7B, Q4_K_M quantisation)
```

Check your versions:
```bash
ollama --version
ollama list
```

---

### Step 3 — Install Python Dependencies

```bash
pip install langchain==0.2.16 \
            langchain-community==0.2.16 \
            langchain-core==0.2.43 \
            langchain-text-splitters==0.2.4 \
            langchain-ollama==0.1.3 \
            langchain-huggingface==0.0.3 \
            sentence-transformers \
            faiss-cpu \
            PyMuPDF \
            docx2txt \
            gradio \
            jupyter \
            jupyterlab
```

Or with requirements file:
```bash
pip install -r requirements.txt
```

**Verify:**
```bash
python -c "import langchain; import gradio; import faiss; print('All OK')"
```

---

### Step 4 — Launch the Notebook

```bash
jupyter lab
```

Open `document_qa.ipynb` and **run cells 1 through 8 in order**:

| Cell | What It Does | Time |
|---|---|---|
| 1 | Verify all packages installed | ~5 sec |
| 2 | Import all libraries | ~10 sec |
| 3 | Configuration — chunk size, model names, paths | ~1 sec |
| 4 | Parallel document loader definition | ~1 sec |
| 5 | Text chunker definition | ~1 sec |
| 6 | **Load embedding model** (downloads 90 MB first run) | ~30 sec |
| 7 | RAG chain builder definition | ~1 sec |
| 8 | **Launch Gradio UI** — browser tab opens automatically | ~5 sec |

> Cell 6 downloads the embedding model on first run only. Cached after that (~5 sec to load).

---

### Step 5 — Use the Application

The Gradio UI opens at `http://localhost:7860`

1. **Upload** — click the left panel, select PDF/DOCX/TXT files
2. **Load** — click "Load Selected Documents" and wait for the success status
3. **Ask** — type a question and press Enter, or click a suggestion then Ask This

Every answer shows the source filename and page number.

---

### Step 6 — Run Evaluation (Optional)

After asking questions in the UI, run **Cell 9** to score your session:

```
1. Use the Gradio UI → ask questions
2. Return to Jupyter
3. Run Cell 9
```

Cell 9 scores every real question you asked — no hardcoded test questions.

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    USER UPLOADS DOCUMENT                     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  DOCUMENT LOADER (Cell 4)                                    │
│  PyMuPDFLoader / Docx2txtLoader / TextLoader                │
│  ThreadPoolExecutor — 4 parallel workers                     │
│  Filter: remove pages with < 50 characters                  │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  TEXT CHUNKER (Cell 5)                                       │
│  RecursiveCharacterTextSplitter                              │
│  chunk_size=1000  chunk_overlap=100                          │
│  Splits at: paragraph → line → sentence → word              │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  EMBEDDING MODEL (Cell 6)                                    │
│  sentence-transformers/all-MiniLM-L6-v2                     │
│  384-dimensional vectors  batch_size=128                     │
│  Pre-loaded once per session — reused on every upload        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  FAISS VECTOR STORE (Cell 6)                                 │
│  All chunk vectors stored in memory                          │
│  Persisted to disk (faiss_index/) for reuse                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                USER ASKS A QUESTION
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  MMR RETRIEVER (Cell 7)                                      │
│  fetch_k=15 candidates by cosine similarity                  │
│  Select k=3 by Maximal Marginal Relevance                    │
│  lambda_mult=0.7 (70% relevance, 30% diversity)             │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  MISTRAL 7B via OLLAMA (Cell 7)                              │
│  Prompt: "Answer using ONLY the context below"               │
│  temperature=0  num_predict=512  num_ctx=4096               │
│  Returns: answer text + source documents                     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  GRADIO UI (Cell 8)                                          │
│  Displays answer + source filename + page number            │
│  Logs Q&A to qa_log for Cell 9 evaluation                   │
│  Generates follow-up suggestions via Mistral                 │
└─────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  EVALUATION (Cell 9)                                         │
│  Reads qa_log — scores real user conversations              │
│  Metrics: Faithfulness · Relevance · Hallucination · Hit Rate│
│  Saves results to evaluation_results.json                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Productionization Plan

### Infrastructure Changes

| Current (Demo) | Production Replacement | Reason |
|---|---|---|
| FAISS in-memory | Pinecone or pgvector on AWS RDS | Persistent, multi-user, filterable by metadata |
| Ollama on CPU | AWS Bedrock or SageMaker GPU endpoint | 1–3 sec inference vs 30–120 sec, managed scaling |
| Jupyter Notebook | FastAPI REST backend | Proper routing, auth middleware, async concurrency |
| Gradio UI | React + CloudFront CDN | Production UX, proper loading states |
| Temp folder | S3 with lifecycle policies | Durable, encrypted, IAM-controlled per user |

### Scaling

- Application Load Balancer → multiple FastAPI instances
- SQS + Lambda workers for async document processing (large PDFs)
- Redis cache for repeated identical questions
- Auto-scaling group based on SQS queue depth

### Security

- JWT authentication on all API endpoints
- S3 bucket policies — no public access, per-user prefix isolation
- VPC with private subnets for LLM and vector store endpoints
- Prompt injection detection before sending user input to LLM
- Document-level access control — users only query their own documents
- AWS WAF rules on the API Gateway

### Monitoring & Observability

- CloudWatch metrics: latency per request, error rate, queue depth
- LangSmith or LangFuse for LLM call tracing
- Structured JSON logging with correlation IDs
- Alerting on faithfulness score drops below 0.7 (indicates retrieval degradation)

### Cost Optimisation

- Spot instances for document embedding batch jobs
- Reserved instances for always-on API servers
- Embedding cache — hash document chunks, skip re-embedding identical content
- S3 Intelligent-Tiering for infrequently accessed documents

---

## 4. RAG / LLM Approach & Design Decisions

### Chunking Strategy

**Algorithm:** `RecursiveCharacterTextSplitter`

Splits at natural language boundaries in priority order: paragraph → line → sentence → word → character. Only moves to a smaller unit if the chunk still exceeds `chunk_size`.

**Why not fixed-size:** Fixed-size chunking splits at character count 500 regardless of sentence boundaries — frequently cuts sentences in half, destroying meaning. Recursive splitting preserves semantic integrity.

| Parameter | Value | Reasoning |
|---|---|---|
| chunk_size | 1000 | 2–4 meaningful sentences — enough context for the LLM, precise enough for FAISS matching |
| chunk_overlap | 100 | 10% overlap prevents losing sentences that fall at chunk boundaries |

### Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

Achieves 91% of the accuracy of models 5× its size. 90 MB, loads in 30 seconds on CPU, processes 128 chunks per batch in < 1 second. Free, local, no data leaves the machine.

**Why not OpenAI ada-002:** Paid API, data sent externally, requires internet — contradicts the local-first design.

**Why not all-mpnet-base-v2:** 420 MB vs 90 MB for a 7% accuracy gain. The accuracy difference is smaller than the noise from imperfect user question phrasing.

### LLM Selection

**Model:** `Mistral 7B via Ollama`

Best quality-per-parameter for CPU-only inference. Grouped Query Attention (GQA) + Sliding Window Attention (SWA) make it faster and more memory-efficient than other 7B models. Runs on 8 GB RAM without a GPU.

**Why not GPT-4:** Paid, external, requires internet, data leaves machine.
**Why not Phi-3 Mini:** Faster but lower quality on multi-step reasoning.

### Retrieval Method

**Method:** MMR (Maximal Marginal Relevance)

- Fetches 15 candidates by cosine similarity (`fetch_k=15`)
- Selects 3 by MMR score (`k=3`, `lambda_mult=0.7`)
- 70% weight on relevance, 30% on diversity

**Why not cosine top-k:** Returns multiple chunks saying the same thing in different words. MMR ensures each of the 3 context slots carries a distinct piece of information.

### Prompt Design

```
You are a precise document assistant.
Answer using ONLY the context below.
Be concise and direct.
If answer not found say: "I could not find this in the provided documents."

Context: {context}
Question: {question}
Concise Answer:
```

**"Answer using ONLY"** — prevents Mistral from supplementing with training knowledge (hallucination).
**Explicit fallback** — prevents confident wrong answers when information is absent.
**"Concise Answer:" label** — primes direct output, reduces generation time 30–60 seconds on CPU.

### Context Window Management

- 3 chunks × 1000 chars ÷ 4 chars/token ≈ 750 tokens for context
- Prompt + question ≈ 100 tokens
- Answer budget = 512 tokens (`num_predict=512`)
- **Total: ~1362 / 4096 tokens** — 66% headroom remaining

### Guardrails

- Prompt-level: "ONLY context" instruction + explicit fallback phrase
- Temperature = 0: deterministic, no stochastic hallucination
- Empty page filter: removes < 50 char pages before embedding
- File type validation: Gradio restricts to PDF/DOCX/TXT only
- Error boundaries: every function has try/except with friendly messages
- Session isolation: qa_log and vector_store reset on new document load

### Quality Evaluation

Cell 9 scores every real user question using LLM-as-Judge with Mistral:

| Metric | Target | Measures |
|---|---|---|
| Faithfulness | > 0.80 | Is answer grounded in retrieved chunks? |
| Answer Relevance | > 0.70 | Does answer address the question? |
| Hallucination Rate | < 0.10 | % statements not in source document |
| Hit Rate | > 0.80 | Was the top retrieved chunk relevant? |

**Why LLM-as-Judge:** RAGAS requires OpenAI API — contradicts local-first design. Manual ground truth requires pre-written answers per question. Mistral-as-judge works instantly on any document.

### Observability

- Response time displayed per answer in the UI
- Source filename + page number on every answer
- 6-stage loading progress bar with descriptive labels
- Chunk count and page count in the status message after loading
- `qa_log` global accessible for inspection during session
- `evaluation_results.json` saved after Cell 9 run

---

## 5. Key Technical Decisions

| Decision | Choice | Why |
|---|---|---|
| LLM | Mistral 7B via Ollama | Best CPU quality, 100% local, free after download, GQA+SWA architecture |
| Embeddings | all-MiniLM-L6-v2 | 90 MB, < 1 sec/batch on CPU, 91% accuracy of 5× larger models |
| Vector Store | FAISS | No server, disk persistence, sub-ms retrieval, zero infrastructure |
| Retrieval | MMR over cosine top-k | Prevents 3 identical chunks, ensures diverse context coverage |
| Chunking | RecursiveCharacterTextSplitter | Preserves sentence boundaries vs fixed-size which cuts mid-sentence |
| Orchestration | LangChain 0.2.16 (pinned) | Pinned to prevent breaking changes between minor versions |
| UI | Gradio | Complete chat UI in ~20 lines, runs inside Jupyter, zero frontend code |
| Parallel loading | ThreadPoolExecutor | 3× faster for multiple PDFs — I/O-bound task suits threads not processes |
| Evaluation | LLM-as-Judge (Mistral) | Works on any document without ground truth, no external API required |

---

## 6. Engineering Standards

### Best Practices Applied

- **Single responsibility per cell** — Cell 3 config, Cell 4 loader, Cell 5 chunker, Cell 6 embeddings, Cell 7 chain, Cell 8 UI, Cell 9 evaluation
- **Explicit global state** — all shared variables declared at top of Cell 8, explicitly passed with `global` keyword
- **Graceful error handling** — every function has try/except; no raw stack traces reach the UI
- **Idempotent document loading** — clearing old files and resetting state before every new upload
- **Progress feedback** — 6-stage labelled progress bar so users know what is happening during 30–90 second waits
- **Source attribution** — every answer shows filename and page; fundamental for a trustworthy document Q&A system
- **Pinned dependencies** — all versions exact in requirements.txt for reproducibility

### Consciously Skipped

| Skipped | Why Skipped | Production Alternative |
|---|---|---|
| Unit tests | MVP notebook demo | pytest with fixture documents for each cell |
| Docker | Local Anaconda demo | Dockerfile + docker-compose with Ollama sidecar |
| Authentication | Single-user tool | JWT + FastAPI middleware |
| Streaming responses | LangChain 0.2.x streaming complexity | Add streaming callbacks for token-by-token display |
| Conversation memory | Each question independent | ConversationBufferMemory in the chain |
| Reranking | MMR sufficient for demo | ms-marco-MiniLM cross-encoder +15–20% accuracy |
| Hybrid search | Semantic sufficient for natural language queries | BM25 + semantic with Reciprocal Rank Fusion |

---

## 7. AI Tools Usage

### Tools Used

- **Claude (Anthropic)** — primary development assistant
- **Ollama + Mistral 7B** — the RAG system itself + evaluation judge in Cell 9

### How Claude Was Used

| Problem | How Claude Helped |
|---|---|
| Environment setup | Diagnosed Python version conflict, identified correct pip executable path |
| LangChain 0.2.x import errors | Identified the package split where embeddings moved to langchain-huggingface |
| Gradio 6.6.0 breaking changes | gr.Dataset AttributeError → suggested gr.Radio as compatible replacement |
| Kernel blocking | demo.launch() blocking Cell 9 → identified prevent_thread_lock=True |
| Suggestion loop bug | gr.Radio.change firing on programmatic reset → State + Ask This button pattern |
| Cell 9 evaluation design | Designed 3-call fast evaluation from 15-call full evaluation that took 75 min |

### Validation Approach

- Every generated code change was run in Jupyter before accepting — zero untested code
- Error messages from failed runs fed back iteratively until the cell executed cleanly
- End-to-end testing with real PDFs (Homer's Odyssey 482 pages, MkDocs guide) before declaring any feature complete
- Cell 9 faithfulness and relevance scores used to verify answer quality — not just that code runs

### Example Prompts

```
"Getting ModuleNotFoundError for langchain_huggingface on line 12.
 Python is C:/ProgramData/anaconda3/python.exe.
 Show the correct import for sentence transformer embeddings in LangChain 0.2.16."

"Gradio 6.6.0. gr.Chatbot raises 'unexpected keyword argument type'.
 Show valid Chatbot parameters for this exact version and fix the cell."

"The radio button change event fires when I set value=None programmatically.
 This causes an infinite loop when suggestion_submit resets the radio.
 How do I separate selection storage from submission triggering?"

"Cell 8 demo.launch() is blocking the Jupyter kernel —
 Cell 9 shows [*] and never runs while the Gradio tab is open.
 How do I keep the server alive without blocking the kernel?"
```

---

## 8. What I'd Improve With More Time

### Short Term (1–2 Days)

| Improvement | Why It Matters |
|---|---|
| Docker + docker-compose | One-command setup: `docker-compose up` — eliminates all manual installation |
| Streaming responses | Token-by-token display reduces perceived wait from 120 sec to near-instant |
| Conversation memory | Enables follow-up questions — currently each question is completely independent |
| Table-aware PDF extraction | camelot/pdfplumber preserves table structure — currently tables become flat text |

### Medium Term (1 Week)

| Improvement | Why It Matters |
|---|---|
| Cross-encoder reranking | ms-marco-MiniLM adds 15–20% accuracy — highest ROI quality improvement |
| Hybrid search (BM25 + semantic) | Catches exact keyword matches that semantic search misses |
| RAGAS evaluation suite | Ground truth dataset for Context Recall and Answer Correctness |
| Unit tests (pytest) | Prevent regressions when modifying any cell |

### Known Limitations

| Limitation | Impact |
|---|---|
| CPU inference: 30–120 sec/question | Expected on CPU; GPU reduces to 1–3 sec |
| No conversation memory | Follow-up questions lose prior context |
| Table structure lost in PDFs | Tables extracted as flat text — row/column relationships destroyed |
| Single user, no concurrency | Second request during generation queues or fails |
| LLM evaluation inconsistency | Mistral judging its own answers can vary slightly between runs |

---

## Project Structure

```
classic-rag-document-qa/
├── document_qa.ipynb          # Main application — all 9 cells
├── README.md                  # This file
├── requirements.txt           # Pinned dependency versions
├── .gitignore                 # Excludes temp files, PDFs, model cache
└── Technical_Deep_Dive.docx   # Full technical documentation
```

---

## Troubleshooting

**`Connection refused — Make sure Ollama is running`**
→ Open a terminal and run `ollama serve`. Keep that terminal open.

**`ModuleNotFoundError: No module named 'langchain_huggingface'`**
→ Run `pip install -r requirements.txt` in the same environment where Jupyter is running.

**`Cell 9 shows: qa_log is empty`**
→ Ask at least one question in the Gradio UI before running Cell 9.

**`Cell 9 shows [*] and never runs`**
→ Add `prevent_thread_lock=True` to `demo.launch()` in Cell 8 and re-run Cell 8.

**`Gradio UI did not open automatically`**
→ Go to `http://localhost:7860` in your browser manually.

**`Out of memory during embedding`**
→ Reduce `EMBEDDING_BATCH_SIZE` in Cell 3 from `128` to `32`.

---

*Built for the Gen AI Engineer Assignment — Option 1: Document Q&A using Classic RAG*
*Mistral 7B · FAISS · LangChain 0.2.16 · Gradio 6.6.0 · 100% local · zero API keys*
