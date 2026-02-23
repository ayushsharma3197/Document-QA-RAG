#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
print(f"Python: {sys.executable}")
print(f"Version: {sys.version}\n")

packages = [
    "langchain",
    "langchain_community",
    "langchain_ollama",
    "langchain_huggingface",
    "langchain_text_splitters",
    "faiss",
    "sentence_transformers",
    "fitz",
    "docx2txt",
    "gradio"
]

all_good = True
for pkg in packages:
    try:
        __import__(pkg)
        print(f"✅ {pkg}")
    except ImportError:
        print(f"❌ MISSING: {pkg}")
        all_good = False

if all_good:
    print("\n🎉 All packages ready!")
else:
    print("\n⚠️ Fix missing packages before continuing.")


# In[2]:


# Document Loaders
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import TextLoader

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Vector Store
from langchain_community.vectorstores import FAISS

# LLM
from langchain_ollama import OllamaLLM

# RAG Chain
from langchain.chains import RetrievalQA

# Prompt
from langchain_core.prompts import PromptTemplate

# Gradio UI
import gradio as gr

# Standard
import os
import glob
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

print("✅ All imports successful!")


# In[3]:


import os
import tempfile

# ── Models ────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL    = "mistral"

# ── RAG Settings ──────────────────────────────────────────
TOP_K_CHUNKS         = 3
CHUNK_SIZE           = 2000   # bigger chunks = fewer chunks = faster
CHUNK_OVERLAP        = 200
EMBEDDING_BATCH_SIZE = 128    # bigger batch = faster embedding
MAX_WORKERS          = 4

# ── Temp folder ───────────────────────────────────────────
TEMP_FOLDER = tempfile.mkdtemp()
INDEX_PATH  = os.path.join(TEMP_FOLDER, "faiss_index")

os.makedirs(INDEX_PATH, exist_ok=True)

print("✅ Configuration ready!")
print(f"   Model           : {OLLAMA_MODEL}")
print(f"   Chunk size      : {CHUNK_SIZE}")
print(f"   Embedding batch : {EMBEDDING_BATCH_SIZE}")
print(f"   Temp folder     : {TEMP_FOLDER}")


# In[4]:


def load_single_file(file_path):
    filename = os.path.basename(file_path)
    ext      = os.path.splitext(file_path)[1].lower()

    loaders = {
        ".pdf":  PyMuPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt":  TextLoader
    }

    if ext not in loaders:
        return filename, [], f"Unsupported: {ext}"

    try:
        loader = loaders[ext](file_path)
        docs   = loader.load()

        # Filter out empty or very short pages — speeds up processing
        docs = [
            d for d in docs
            if len(d.page_content.strip()) > 50
        ]

        return filename, docs, None

    except Exception as e:
        return filename, [], str(e)


def load_documents_fast(folder):
    all_files = (
        glob.glob(os.path.join(folder, "*.pdf"))  +
        glob.glob(os.path.join(folder, "*.docx")) +
        glob.glob(os.path.join(folder, "*.txt"))
    )

    if not all_files:
        print(f"⚠️ No files found in: {folder}")
        return []

    all_documents = []
    start_time    = time.time()

    print(f"📂 Found {len(all_files)} file(s) — loading in parallel...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(load_single_file, f): f
            for f in all_files
        }

        for future in as_completed(futures):
            filename, docs, error = future.result()
            if error:
                print(f"❌ Failed : {filename} — {error}")
            else:
                all_documents.extend(docs)
                print(f"✅ Loaded : {filename} ({len(docs)} pages)")

    elapsed = time.time() - start_time
    print(f"\n📄 Total pages loaded : {len(all_documents)}")
    print(f"⏱️  Load time          : {elapsed:.1f} seconds")

    return all_documents


# In[5]:


def chunk_documents_fast(documents):
    start_time = time.time()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size      = CHUNK_SIZE,
        chunk_overlap   = CHUNK_OVERLAP,
        length_function = len,
        separators      = ["\n\n", "\n", ".", " ", ""]
    )

    chunks  = splitter.split_documents(documents)
    elapsed = time.time() - start_time

    print(f"📦 Pages loaded   : {len(documents)}")
    print(f"📦 Chunks created : {len(chunks)}")
    print(f"⏱️  Chunk time     : {elapsed:.1f} seconds")

    return chunks


# In[6]:


# ── Pre-load embedding model ONCE at startup ──────────────
# Prevents reloading every time documents are uploaded
# This runs once when you execute this cell

print("🔄 Pre-loading embedding model...")
print("   First time downloads ~90MB — please wait...")

EMBEDDINGS = HuggingFaceEmbeddings(
    model_name    = EMBEDDING_MODEL,
    model_kwargs  = {"device": "cpu"},
    encode_kwargs = {
        "batch_size"          : EMBEDDING_BATCH_SIZE,
        "normalize_embeddings": True
    }
)

print("✅ Embedding model ready!\n")


def create_vector_store_fast(chunks):
    """
    Creates FAISS index using pre-loaded embedding model.
    Processes in batches of 100 chunks showing progress.
    Pre-loaded model means no reload on each upload.
    """
    global EMBEDDINGS

    start_time = time.time()
    total      = len(chunks)
    batch_size = 100

    print(f"🔄 Embedding {total} chunks in batches of {batch_size}...")

    # First batch initializes FAISS
    first_batch  = chunks[:batch_size]
    vector_store = FAISS.from_documents(first_batch, EMBEDDINGS)

    # Remaining batches added incrementally
    for i in range(batch_size, total, batch_size):
        batch = chunks[i : i + batch_size]
        vector_store.add_documents(batch)
        done = min(i + batch_size, total)
        pct  = int((done / total) * 100)
        print(f"   Progress: {done}/{total} chunks ({pct}%)")

    vector_store.save_local(INDEX_PATH)

    elapsed = time.time() - start_time
    print(f"\n✅ Vector store saved to: {INDEX_PATH}")
    print(f"⏱️  Total embedding time : {elapsed:.1f} seconds")

    return vector_store


def load_vector_store_fast():
    """
    Loads existing FAISS index from disk.
    Use this on subsequent runs to skip re-embedding.
    Saves significant time for large documents.
    """
    global EMBEDDINGS

    print("🔄 Loading saved vector store from disk...")

    vector_store = FAISS.load_local(
        INDEX_PATH,
        EMBEDDINGS,
        allow_dangerous_deserialization=True
    )

    print("✅ Vector store loaded from disk!")
    return vector_store


# In[7]:


def build_qa_chain(vector_store):
    """
    Connects FAISS retriever + Mistral LLM into RAG pipeline.
    Optimized settings for speed and accuracy without GPU.
    """

    prompt_template = """
You are a precise document assistant.
Answer using ONLY the context below.
Be concise and direct.
If answer not found say: "I could not find this in the provided documents."

Context:
{context}

Question: {question}

Concise Answer:"""

    prompt = PromptTemplate(
        template        = prompt_template,
        input_variables = ["context", "question"]
    )

    llm = OllamaLLM(
        model          = OLLAMA_MODEL,
        temperature    = 0,
        num_predict    = 512,
        num_ctx        = 4096,
        top_k          = 20,
        top_p          = 0.7,
        repeat_penalty = 1.1
    )

    retriever = vector_store.as_retriever(
        search_type   = "mmr",
        search_kwargs = {
            "k"          : TOP_K_CHUNKS,
            "fetch_k"    : 15,
            "lambda_mult": 0.7
        }
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm                     = llm,
        chain_type              = "stuff",
        retriever               = retriever,
        chain_type_kwargs       = {"prompt": prompt},
        return_source_documents = True
    )

    print("RAG chain ready!")
    print("Model     : " + OLLAMA_MODEL)
    print("Search    : MMR")
    print("Chunks    : top " + str(TOP_K_CHUNKS))
    print("Context   : 4096 tokens")

    return qa_chain


# build_qa_chain will be called automatically when documents are uploaded
print("build_qa_chain function is ready!")
print("It will be called when you upload documents in the UI.")


# In[ ]:





# In[8]:


import shutil
import time

# ── Global State ──────────────────────────────────────────
current_suggestions = [
    "What is this document about?",
    "Summarize the key points",
    "What are the main topics covered?",
    "What are the conclusions?"
]

vector_store  = None
qa_chain      = None
last_question = ""
last_answer   = ""

# ── NEW: Real Q&A Log ─────────────────────────────────────
# Every question asked in Gradio UI gets stored here.
# Cell 9 reads this list to score real conversations.
# Resets when new documents are loaded.
qa_log = []


# ── Suggestion Generation ─────────────────────────────────

def generate_followup_questions(question, answer):
    try:
        llm = OllamaLLM(
            model       = OLLAMA_MODEL,
            temperature = 0.9,
            num_predict = 120
        )
        prompt = (
            "Document Q&A context:\n"
            "Question: " + question + "\n"
            "Answer: " + answer[:150] + "\n\n"
            "Write 4 short follow-up questions.\n"
            "One per line. No bullets. No numbers.\n"
            "Max 8 words each. Only 4 lines.\n\n"
            "Questions:"
        )
        response = llm.invoke(prompt)
        lines = [
            line.strip()
            for line in response.strip().split("\n")
            if line.strip() and "?" in line
        ]
        if len(lines) >= 2:
            return lines[:4]
        return [
            "Can you explain further?",
            "What are the key points?",
            "Are there exceptions?",
            "What else is mentioned?"
        ]
    except Exception:
        return [
            "Can you explain further?",
            "What are the key points?",
            "Are there exceptions?",
            "What else is mentioned?"
        ]


def generate_initial_suggestions():
    try:
        all_files = (
            glob.glob(os.path.join(TEMP_FOLDER, "*.pdf"))  +
            glob.glob(os.path.join(TEMP_FOLDER, "*.docx")) +
            glob.glob(os.path.join(TEMP_FOLDER, "*.txt"))
        )
        if not all_files:
            return [
                "What is this document about?",
                "Summarize the key points",
                "What are the main topics covered?",
                "What are the conclusions?"
            ]

        first_file = all_files[0]
        ext        = os.path.splitext(first_file)[1].lower()
        sample     = ""

        try:
            if ext == ".pdf":
                loader = PyMuPDFLoader(first_file)
            elif ext == ".docx":
                loader = Docx2txtLoader(first_file)
            else:
                loader = TextLoader(first_file)
            docs   = loader.load()
            sample = docs[0].page_content[:400] if docs else ""
        except Exception:
            pass

        if not sample.strip():
            return [
                "What is this document about?",
                "Summarize the key points",
                "What are the main topics covered?",
                "What are the conclusions?"
            ]

        llm = OllamaLLM(
            model       = OLLAMA_MODEL,
            temperature = 0.7,
            num_predict = 120
        )
        prompt = (
            "Document excerpt:\n"
            + sample + "\n\n"
            "Write 4 questions a reader might ask.\n"
            "One per line. No bullets. No numbers.\n"
            "Max 8 words each. Only 4 lines.\n\n"
            "Questions:"
        )
        response = llm.invoke(prompt)
        lines = [
            line.strip()
            for line in response.strip().split("\n")
            if line.strip() and "?" in line
        ]
        if len(lines) >= 2:
            return lines[:4]
        return [
            "What is this document about?",
            "Summarize the key points",
            "What are the main topics covered?",
            "What are the conclusions?"
        ]

    except Exception:
        return [
            "What is this document about?",
            "Summarize the key points",
            "What are the main topics covered?",
            "What are the conclusions?"
        ]


def make_radio(suggestions):
    return gr.Radio(
        choices     = suggestions,
        value       = None,
        label       = "Select a suggestion then click Ask This",
        interactive = True
    )


# ── Core RAG Function ─────────────────────────────────────

def get_answer(question):
    global current_suggestions, last_question, last_answer
    # ── NEW ──
    global qa_log

    if not question or not question.strip():
        return None, current_suggestions

    if qa_chain is None:
        return "Please upload and load documents first.", current_suggestions

    try:
        start_time = time.time()
        result     = qa_chain.invoke({"query": question})
        raw_answer = result["result"]
        elapsed    = round(time.time() - start_time, 1)

        last_question = question
        last_answer   = raw_answer

        # Build source lines
        seen    = set()
        sources = []
        for doc in result["source_documents"]:
            fname = os.path.basename(doc.metadata.get("source", "Unknown"))
            page  = doc.metadata.get("page", "N/A")
            if isinstance(page, int):
                page = page + 1
            key = fname + str(page)
            if key not in seen:
                seen.add(key)
                sources.append(fname + " - Page " + str(page))

        # ── NEW: Log this Q&A for Cell 9 scoring ──────────
        qa_log.append({
            "question"  : question,
            "answer"    : raw_answer,
            "chunks"    : [doc.page_content for doc in result["source_documents"]],
            "sources"   : sources,
            "elapsed"   : elapsed
        })

        answer = raw_answer
        if sources:
            answer += "\n\n---\nSourced from:\n" + "\n".join(sources)
        answer += "\n\nResponse time: " + str(elapsed) + "s"

        new_suggestions     = generate_followup_questions(question, raw_answer)
        current_suggestions = new_suggestions

        return answer, new_suggestions

    except Exception as e:
        return (
            "Error: " + str(e) + "\n\nMake sure Ollama is running: ollama serve",
            current_suggestions
        )


# ── UI Event Handlers ─────────────────────────────────────

def user_submit(question, history):
    if not question or not question.strip():
        return history, history, "", make_radio(current_suggestions)

    answer, new_suggestions = get_answer(question)

    if answer is None:
        return history, history, "", make_radio(current_suggestions)

    new_history = list(history) + [
        {"role": "user",      "content": question},
        {"role": "assistant", "content": answer}
    ]

    return (
        new_history,
        new_history,
        "",
        make_radio(new_suggestions)
    )


def suggestion_submit(selected, history):
    if not selected or not selected.strip():
        return history, history, "", make_radio(current_suggestions)

    answer, new_suggestions = get_answer(selected)

    if answer is None:
        return history, history, "", make_radio(current_suggestions)

    new_history = list(history) + [
        {"role": "user",      "content": selected},
        {"role": "assistant", "content": answer}
    ]

    return (
        new_history,
        new_history,
        "",
        make_radio(new_suggestions)
    )


def process_uploaded_files(files, progress=gr.Progress()):
    global vector_store, qa_chain, current_suggestions
    global last_question, last_answer
    # ── NEW: reset log when new documents loaded ──────────
    global qa_log
    qa_log = []

    if not files:
        return "No files selected.", make_radio(current_suggestions)

    progress(0, desc="Clearing old files...")
    for old_file in (
        glob.glob(os.path.join(TEMP_FOLDER, "*.pdf"))  +
        glob.glob(os.path.join(TEMP_FOLDER, "*.docx")) +
        glob.glob(os.path.join(TEMP_FOLDER, "*.txt"))
    ):
        os.remove(old_file)

    last_question       = ""
    last_answer         = ""
    current_suggestions = [
        "What is this document about?",
        "Summarize the key points",
        "What are the main topics covered?",
        "What are the conclusions?"
    ]

    uploaded_names = []
    total_size_mb  = 0

    for file in files:
        filename  = os.path.basename(file.name)
        dest      = os.path.join(TEMP_FOLDER, filename)
        shutil.copy(file.name, dest)
        uploaded_names.append(filename)
        total_size_mb += os.path.getsize(dest) / (1024 * 1024)

    try:
        progress(0.2, desc="Loading documents...")
        all_documents = load_documents_fast(TEMP_FOLDER)
        if not all_documents:
            return "Could not read content from files.", make_radio(current_suggestions)

        progress(0.4, desc="Chunking...")
        chunks = chunk_documents_fast(all_documents)

        progress(0.6, desc="Creating embeddings...")
        new_vector_store = create_vector_store_fast(chunks)

        progress(0.85, desc="Building Q&A chain...")
        vector_store = new_vector_store
        qa_chain     = build_qa_chain(vector_store)

        progress(0.95, desc="Generating suggestions...")
        new_suggestions     = generate_initial_suggestions()
        current_suggestions = new_suggestions

        progress(1.0, desc="Done!")

        file_list = "\n".join(["   - " + n for n in uploaded_names])
        status = (
            "📁 Successfully loaded " + str(len(uploaded_names)) + " document(s):\n"
            + file_list + "\n\n"
            + "📊 Total size    : " + str(round(total_size_mb, 1)) + " MB\n"
            + "📃 Pages loaded  : " + str(len(all_documents)) + "\n"
            + "🧩 Chunks created: " + str(len(chunks)) + "\n\n"
            + "You can now ask questions!"
        )
        return status, make_radio(current_suggestions)

    except Exception as e:
        return "Error: " + str(e), make_radio(current_suggestions)


def refresh_suggestions_fn():
    global current_suggestions

    if last_question and last_answer:
        try:
            llm = OllamaLLM(
                model       = OLLAMA_MODEL,
                temperature = 0.9,
                num_predict = 120
            )
            prompt = (
                "Document Q&A context:\n"
                "Question: " + last_question + "\n"
                "Answer: " + last_answer[:150] + "\n\n"
                "Write 4 BRAND NEW follow-up questions.\n"
                "One per line. No bullets. No numbers.\n"
                "Max 8 words each. Only 4 lines.\n\n"
                "Questions:"
            )
            response  = llm.invoke(prompt)
            lines     = [
                line.strip()
                for line in response.strip().split("\n")
                if line.strip() and "?" in line
            ]
            if len(lines) >= 2:
                current_suggestions = lines[:4]
        except Exception:
            pass
    else:
        current_suggestions = generate_initial_suggestions()

    return make_radio(current_suggestions)


def get_loaded_documents():
    files = (
        glob.glob(os.path.join(TEMP_FOLDER, "*.pdf"))  +
        glob.glob(os.path.join(TEMP_FOLDER, "*.docx")) +
        glob.glob(os.path.join(TEMP_FOLDER, "*.txt"))
    )
    if not files:
        return "No documents loaded yet."
    lines = []
    for f in files:
        size_mb = os.path.getsize(f) / (1024 * 1024)
        lines.append(os.path.basename(f) + " (" + str(round(size_mb, 1)) + " MB)")
    return "Loaded (" + str(len(files)) + " files):\n" + "\n".join(lines)


# ── BUILD UI ──────────────────────────────────────────────
with gr.Blocks(title="Document Q&A Assistant") as demo:

    gr.Markdown(
        "# Document Q&A Assistant\n"
        "Upload documents, ask questions, get answers with page references.\n\n"
        "Powered by Mistral + FAISS + LangChain - 100% local, 100% free."
    )

    chat_history     = gr.State([])
    selected_suggest = gr.State("")

    with gr.Row():

        with gr.Column(scale=1):

            gr.Markdown("### Upload Documents")
            gr.Markdown(
                "Supports: PDF, DOCX, TXT\n"
                "Hold Ctrl to select multiple files."
            )

            file_upload = gr.File(
                label      = "Click to browse or drag and drop",
                file_count = "multiple",
                file_types = [".pdf", ".docx", ".txt"],
                height     = 200
            )

            upload_btn = gr.Button(
                value   = "Load Selected Documents",
                variant = "primary",
                size    = "lg"
            )

            upload_status = gr.Textbox(
                label       = "Status",
                lines       = 10,
                interactive = False,
                placeholder = "Select files and click Load..."
            )

            show_docs_btn = gr.Button(
                value   = "Show Loaded Documents",
                variant = "secondary",
                size    = "sm"
            )

            loaded_docs = gr.Textbox(
                label       = "Currently Loaded",
                lines       = 4,
                interactive = False,
                placeholder = "Click above to see loaded files..."
            )

        with gr.Column(scale=2):

            gr.Markdown("### Ask Questions")

            chatbot = gr.Chatbot(
                value       = [],
                height      = 380,
                show_label  = False,
                layout      = "bubble",
                placeholder = "👈 Upload documents first, then ask questions here!"
            )

            with gr.Row():
                txt_input = gr.Textbox(
                    placeholder = "Type your question here...",
                    label       = "",
                    lines       = 1,
                    scale       = 8
                )
                send_btn = gr.Button(
                    value   = "Send",
                    variant = "primary",
                    scale   = 1
                )

            gr.Markdown("### Suggested Questions")
            gr.Markdown(
                "🐥 Suggestions appear after document loads and update after every answer.\n"
                "1. Click a suggestion to select it\n"
                "2. Click **Ask This** to submit it\n"
                "3. Click **Refresh Suggestions** for new ones anytime"
            )

            suggestions_radio = gr.Radio(
                choices     = current_suggestions,
                value       = None,
                label       = "Select a suggestion then click Ask This",
                interactive = True
            )

            with gr.Row():
                ask_btn = gr.Button(
                    value   = "Ask This",
                    variant = "primary",
                    size    = "sm",
                    scale   = 1
                )
                refresh_btn = gr.Button(
                    value   = "Refresh Suggestions",
                    variant = "secondary",
                    size    = "sm",
                    scale   = 1
                )

    send_btn.click(
        fn      = user_submit,
        inputs  = [txt_input, chat_history],
        outputs = [chatbot, chat_history, txt_input, suggestions_radio]
    )

    txt_input.submit(
        fn      = user_submit,
        inputs  = [txt_input, chat_history],
        outputs = [chatbot, chat_history, txt_input, suggestions_radio]
    )

    suggestions_radio.change(
        fn      = lambda x: x if x else "",
        inputs  = [suggestions_radio],
        outputs = [selected_suggest]
    )

    ask_btn.click(
        fn      = suggestion_submit,
        inputs  = [selected_suggest, chat_history],
        outputs = [chatbot, chat_history, txt_input, suggestions_radio]
    )

    upload_btn.click(
        fn      = process_uploaded_files,
        inputs  = [file_upload],
        outputs = [upload_status, suggestions_radio]
    )

    show_docs_btn.click(
        fn      = get_loaded_documents,
        inputs  = [],
        outputs = [loaded_docs]
    )

    refresh_btn.click(
        fn      = refresh_suggestions_fn,
        inputs  = [],
        outputs = [suggestions_radio],
        queue   = True
    )


demo.launch(
    share               = False,
    inbrowser           = True,
    theme               = gr.themes.Soft(),
    prevent_thread_lock = True
)


# In[10]:


# Quick check — run this before Cell 9
print("qa_chain  : " + str(qa_chain))
print("vector_store: " + str(vector_store))

if qa_chain is None:
    print("")
    print("qa_chain is None — document not loaded yet")
    print("Go to Gradio UI tab and load a document first")
else:
    print("")
    print("qa_chain is ready")


# In[ ]:





# In[15]:


# ============================================================
# CELL 9 - SCORE AND VALIDATE REAL USER CONVERSATIONS
# ============================================================
# Scores every question the user actually asked in Gradio UI.
# No hardcoded questions. Generic — works for any document.
#
# HOW IT WORKS:
#   Cell 8 logs every Q&A into global qa_log list.
#   Cell 9 reads qa_log and scores each real conversation.
#
# CORRECT ORDER:
#   1. Run Cell 8  →  Gradio UI opens
#   2. Upload document  →  click Load Selected Documents
#   3. Ask questions in the chat
#   4. Come back to Jupyter  →  run Cell 9
# ============================================================

import time
import json
import re
import os
from datetime import datetime


# ── SCORER — 3 OLLAMA CALLS PER QUESTION ─────────────────

def score_question(question, answer, chunks):
    """
    Scores one real Q&A from the Gradio UI.
    Uses exactly 3 Ollama calls:
      Call 1: Faithfulness  — is answer grounded in the chunks?
      Call 2: Relevance     — does answer address the question?
      Call 3: Hit Rate      — was the top retrieved chunk relevant?
    """
    llm     = OllamaLLM(
        model       = OLLAMA_MODEL,
        temperature = 0,
        num_predict = 10
    )
    context = "\n\n".join(chunks)[:800]
    scores  = {}

    # Call 1 — Faithfulness
    print("      Call 1/3: Faithfulness...")
    try:
        resp = llm.invoke(
            "Context:\n" + context + "\n\n"
            "Answer:\n" + answer[:300] + "\n\n"
            "Is the answer fully supported by the context?\n"
            "Reply with a decimal between 0.0 and 1.0 only."
        ).strip()
        nums = re.findall(r"1\.0|0\.\d+|\d+\.\d+", resp)
        scores["faithfulness"] = round(float(nums[0]), 3) if nums else 0.5
    except Exception:
        scores["faithfulness"] = 0.5

    # Call 2 — Answer Relevance
    print("      Call 2/3: Answer Relevance...")
    try:
        resp = llm.invoke(
            "Question: " + question + "\n\n"
            "Answer: " + answer[:300] + "\n\n"
            "How relevant is the answer to the question?\n"
            "Reply with a decimal between 0.0 and 1.0 only."
        ).strip()
        nums = re.findall(r"1\.0|0\.\d+|\d+\.\d+", resp)
        scores["answer_relevance"] = round(float(nums[0]), 3) if nums else 0.5
    except Exception:
        scores["answer_relevance"] = 0.5

    # Call 3 — Hit Rate
    print("      Call 3/3: Retrieval Hit Rate...")
    try:
        resp = llm.invoke(
            "Question: " + question + "\n\n"
            "Chunk:\n" + chunks[0][:300] + "\n\n"
            "Is this chunk relevant to the question?\n"
            "Reply YES or NO only."
        ).strip().upper()
        scores["hit_rate"] = 1.0 if "YES" in resp else 0.0
    except Exception:
        scores["hit_rate"] = 0.5

    # Hallucination derived from faithfulness
    # Hallucination = 1 - Faithfulness
    # If faithfulness is 0.9 then hallucination is 0.1 (10%)
    scores["hallucination_rate"] = round(1.0 - scores["faithfulness"], 3)

    return scores


# ── GRADE HELPER ──────────────────────────────────────────

def get_grade(score, metric="default"):
    if metric == "hallucination":
        if score <= 0.10:   return "  PASS [EXCELLENT]"
        elif score <= 0.20: return "  PASS [ACCEPTABLE]"
        elif score <= 0.30: return "  FAIL [HIGH]"
        else:               return "  FAIL [CRITICAL]"
    else:
        if score >= 0.80:   return "  PASS [EXCELLENT]"
        elif score >= 0.70: return "  PASS [GOOD]"
        elif score >= 0.50: return "  FAIL [NEEDS WORK]"
        else:               return "  FAIL [POOR]"


# ── MAIN EVALUATION ───────────────────────────────────────

def run_evaluation():

    # ── Check qa_chain ────────────────────────────────────
    if qa_chain is None:
        print("ERROR: No documents loaded.")
        print("Load documents in Gradio UI first.")
        return None

    # ── Check qa_log ──────────────────────────────────────
    if not qa_log:
        print("=" * 60)
        print("NO CONVERSATIONS TO SCORE YET")
        print("=" * 60)
        print("")
        print("qa_log is empty — no questions asked in Gradio UI yet.")
        print("")
        print("To score real conversations:")
        print("  1. Go to Gradio UI tab")
        print("  2. Ask at least one question")
        print("  3. Come back and run Cell 9 again")
        print("")
        print("qa_log updates automatically every time")
        print("a question is asked in the Gradio UI.")
        return None

    print("=" * 60)
    print("RAG EVALUATION — REAL CONVERSATION SCORING")
    print("=" * 60)
    print("Date         : " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("Model        : " + OLLAMA_MODEL)
    print("Source       : Real questions from Gradio UI session")
    print("Questions    : " + str(len(qa_log)) + " (all questions user asked)")
    print("Scoring mode : 3 Ollama calls per question")
    print("Est. time    : " + str(len(qa_log) * 2) + "-"
          + str(len(qa_log) * 4) + " minutes on CPU")
    print("=" * 60)
    print("")
    print("WHAT IS BEING SCORED:")
    print("  Faithfulness       — Is answer grounded in retrieved chunks?")
    print("  Answer Relevance   — Does answer address the question?")
    print("  Hallucination Rate — What % of answer is not in the chunks?")
    print("  Hit Rate           — Was the top retrieved chunk relevant?")
    print("")
    print("ALL QUESTIONS THAT WILL BE SCORED:")
    for idx, entry in enumerate(qa_log):
        print("  " + str(idx + 1) + ". " + entry["question"])
    print("=" * 60)

    all_results = []

    for i, entry in enumerate(qa_log):

        question = entry["question"]
        answer   = entry["answer"]
        chunks   = entry["chunks"]
        sources  = entry["sources"]
        elapsed  = entry["elapsed"]

        print("")
        print("QUESTION " + str(i + 1) + " OF " + str(len(qa_log)))
        print("-" * 60)
        print("Q       : " + question)
        print("A       : " + answer[:150] + ("..." if len(answer) > 150 else ""))
        print("Sources : " + (", ".join(sources) if sources else "None"))
        print("RAG time: " + str(elapsed) + "s  (already answered — not re-running)")
        print("Scoring (3 calls)...")

        scores = score_question(question, answer, chunks)

        print("")
        print("  Faithfulness       (target >0.80) : "
              + str(scores["faithfulness"])
              + get_grade(scores["faithfulness"]))
        print("  Answer Relevance   (target >0.70) : "
              + str(scores["answer_relevance"])
              + get_grade(scores["answer_relevance"]))
        print("  Hallucination Rate (target <0.10) : "
              + str(scores["hallucination_rate"])
              + get_grade(scores["hallucination_rate"], "hallucination"))
        print("  Hit Rate           (target >0.80) : "
              + str(scores["hit_rate"])
              + get_grade(scores["hit_rate"]))

        all_results.append({
            "question"        : question,
            "generated_answer": answer,
            "sources"         : sources,
            "rag_response_time": elapsed,
            "scores"          : scores
        })

    # ── Final Summary ──────────────────────────────────────
    if not all_results:
        print("No results collected.")
        return None

    def avg(key):
        vals = [r["scores"][key] for r in all_results]
        return round(sum(vals) / len(vals), 3)

    a_faith  = avg("faithfulness")
    a_rel    = avg("answer_relevance")
    a_halluc = avg("hallucination_rate")
    a_hit    = avg("hit_rate")
    a_time   = round(
        sum(r["rag_response_time"] for r in all_results) / len(all_results), 1
    )

    print("")
    print("=" * 60)
    print("FINAL SUMMARY — " + str(len(all_results)) + " REAL QUESTIONS SCORED")
    print("=" * 60)
    print("")
    print("  Faithfulness       (target >0.80) : "
          + str(a_faith) + get_grade(a_faith))
    print("  Answer Relevance   (target >0.70) : "
          + str(a_rel) + get_grade(a_rel))
    print("  Hallucination Rate (target <0.10) : "
          + str(a_halluc) + get_grade(a_halluc, "hallucination"))
    print("  Hit Rate           (target >0.80) : "
          + str(a_hit) + get_grade(a_hit))
    print("")
    print("  Avg RAG response time : " + str(a_time) + "s per question")
    print("  Total questions scored: " + str(len(all_results)))
    print("")
    print("WHAT TO FIX IF SCORES ARE LOW:")
    print("  Faithfulness low     -> Tighten prompt in Cell 7")
    print("  Relevance low        -> Reduce CHUNK_SIZE in Cell 3")
    print("  Hallucination high   -> Set temperature=0 in Cell 7")
    print("  Hit Rate low         -> Reduce CHUNK_SIZE or increase fetch_k in Cell 7")

    # ── Save to JSON ───────────────────────────────────────
    output_path = os.path.join(TEMP_FOLDER, "evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "date"            : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model"           : OLLAMA_MODEL,
            "source"          : "real user conversations from Gradio UI",
            "total_questions" : len(all_results),
            "summary": {
                "faithfulness"      : a_faith,
                "answer_relevance"  : a_rel,
                "hallucination_rate": a_halluc,
                "hit_rate"          : a_hit,
                "avg_rag_time"      : a_time
            },
            "individual_results": all_results
        }, f, indent=2)

    print("")
    print("=" * 60)
    print("Results saved to: " + output_path)
    print("=" * 60)

    return all_results


# ── AUTO RUN ──────────────────────────────────────────────
print("=" * 60)
print("CELL 9 — REAL CONVERSATION EVALUATION")
print("=" * 60)
print("")
print("This cell scores every question you asked in the Gradio UI.")
print("No hardcoded questions — fully generic for any document.")
print("")
print("qa_log currently has "
      + str(len(qa_log)) + " question(s) ready to score.")
print("")

results = run_evaluation()


# In[ ]:





# In[ ]:




