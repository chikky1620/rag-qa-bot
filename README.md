# 📄 PDF RAG Chatbot

A command-line chatbot that answers questions about any PDF using **Retrieval-Augmented Generation (RAG)** — built entirely with free, local, open-source tools. No API keys, no cloud costs, runs fully offline.

## How it works

1. **Ingest** — the PDF is read, split into overlapping text chunks, and each chunk is converted into a vector embedding using a sentence-transformer model. Embeddings are stored in a local ChromaDB vector database.
2. **Retrieve** — when you ask a question, it's embedded the same way, and the database returns the most semantically similar chunks from the document.
3. **Generate** — those chunks are inserted into a prompt alongside your question and sent to a locally-running LLM (via Ollama), which produces a grounded answer.

This means answers come from *your* document's actual content, not just the model's general training knowledge.

## Tech stack

| Component | Tool |
|---|---|
| PDF parsing | [`pypdf`](https://pypi.org/project/pypdf/) |
| Embeddings | [`sentence-transformers`](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| Vector database | [`ChromaDB`](https://www.trychroma.com/) |
| LLM inference | [`Ollama`](https://ollama.com/) running `llama3.2` |
| Language | Python 3 |

## Setup

**1. Clone this repo**
```bash
git clone https://github.com/YOUR-USERNAME/rag-qa-bot.git
cd rag-qa-bot
```

**2. Create a virtual environment**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Install Ollama and pull a model**

Download from [ollama.com](https://ollama.com/download), then:
```bash
ollama pull llama3.2
```

**5. Add your PDF**

Place a PDF in the project folder and rename it to `notes.pdf` (or edit `PDF_PATH` in `ingest.py`).

## Usage

**Ingest the document** (run once, or whenever you change the PDF):
```bash
python ingest.py
```

**Start chatting:**
```bash
python chat.py
```

Ask questions about your document. Type `exit` to quit.

## Example

```
You: what is stemming?
Bot: Stemming is a technique used to extract the base form of words
by removing affixes from them...

You: what is this document about?
Bot: This document appears to be about natural language processing,
specifically discussing syntax and parsing techniques...
```

## Project structure

```
rag-qa-bot/
├── ingest.py          # reads PDF → chunks → embeds → stores in ChromaDB
├── chat.py            # retrieval + generation loop
├── requirements.txt   # Python dependencies
├── notes.pdf          # your source document (not included)
└── chroma_db/         # local vector database (created after running ingest.py)
```

## Why no LangChain?

This project implements the retrieval and prompting logic manually rather than using a framework, to demonstrate a clear understanding of how RAG works under the hood — chunking strategy, embedding generation, similarity search, and prompt construction — rather than relying on abstracted library calls.

## Possible extensions

- Swap the CLI for a Streamlit web interface
- Support multiple PDFs / multi-document retrieval
- Add conversation memory for follow-up questions
- Experiment with different chunk sizes or embedding models
