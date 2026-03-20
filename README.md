# AskDoc 📄

A RAG (Retrieval-Augmented Generation) chat app that lets you upload PDFs and ask questions about them. 
Document processing and vector search run locally on your machine, while answer generation is powered by 
Groq's cloud API (LLaMA 3.3 70B).

---

## How It Works

```
PDF → Chunks → BGE Embeddings → FAISS Index (local)
                                      ↓
User Query → Vector Search → BGE Reranker → Groq LLaMA 3.3 70B → Answer
```

1. Uploaded PDFs are chunked and embedded locally using `BAAI/bge-small-en-v1.5`
2. Chunks are stored in a local in-memory FAISS vector index (per browser session)
3. On each query, the top 15 chunks are retrieved and reranked locally using `BAAI/bge-reranker-base`
4. The top 6 reranked chunks are sent as context to Groq's API for answer generation
5. The answer is rendered with full markdown and syntax highlighting in the browser

---

## Features

- **Multi-PDF support** — Upload and query multiple PDFs in one session
- **Local embeddings & reranking** — BGE models run on your machine; PDF content is never sent for embedding
- **Cross-encoder reranking** — Re-scores retrieved chunks for higher answer quality
- **Prompt injection protection** — Detects and skips chunks that contain injection attempts
- **Markdown rendering** — Answers render with full markdown, tables, and syntax-highlighted code blocks
- **Copy code button** — One-click copy on every code block in responses
- **Drag & drop upload** — Drop PDFs directly onto the upload zone
- **Session isolation** — Each browser tab gets its own independent FAISS index

---

## Tech Stack

| Component | Where it runs | Technology |
|---|---|---|
| Backend | Local | Flask (Python) |
| Vector Store | Local | FAISS |
| Embeddings | Local | `BAAI/bge-small-en-v1.5` (HuggingFace) |
| Reranker | Local | `BAAI/bge-reranker-base` (CrossEncoder) |
| LLM | ☁ Groq Cloud | `llama-3.3-70b-versatile` |
| PDF Parsing | Local | PyMuPDF via LangChain |
| Frontend | Browser | Vanilla HTML/CSS/JS + marked.js + highlight.js |

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/your-username/askdoc.git
cd askdoc
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install flask python-dotenv groq faiss-cpu \
  langchain langchain-community langchain-huggingface \
  langchain-text-splitters pymupdf sentence-transformers
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## Usage

1. **Upload a PDF** — Click the upload area or drag and drop one or more PDF files, then click **Upload**
2. **Ask a question** — Type your question in the input box and press Enter or click Send
3. **Read the answer** — Answers are pulled directly from your document with the source PDF shown below
4. **Upload more** — Keep adding PDFs to the same session; all are searchable together
5. **Clear session** — Click **Clear** in the top right to reset and start fresh

---

## Project Structure

```
askdoc/
├── app.py                  # Flask backend — routes, RAG pipeline, Groq API call
├── templates/
│   └── index.html          # Frontend — chat UI with markdown rendering
├── uploads/                # Uploaded PDFs stored here (auto-created)
├── .env                    # Your GROQ_API_KEY (do not commit)
└── requirements.txt
```

---

## Privacy Note

- PDF text is embedded and stored **entirely on your local machine**
- Only the final prompt (your question + top matching chunks as context) is sent to Groq's API
- Nothing is persisted to disk beyond the uploaded PDF files; all indexes are in-memory

---

> Built with [Groq](https://groq.com) · [FAISS](https://github.com/facebookresearch/faiss) · [LangChain](https://langchain.com) · [HuggingFace](https://huggingface.co)
