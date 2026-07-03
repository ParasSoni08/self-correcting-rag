# Self-Correcting RAG: A Minimal Agentic Retrieval Demo

Most RAG tutorials stop at "retrieve, then generate." That works fine when
retrieval succeeds — but when it doesn't, the LLM usually doesn't notice.
It quietly answers from its own background knowledge instead of your
documents, sounding just as confident whether it's right or wrong.

This project adds one checkpoint to fix that: **after retrieving context,
ask the LLM to grade whether that context is actually sufficient before
generating an answer.** If it isn't, rewrite the query and try again. If it
still isn't after a couple of retries, say so honestly instead of guessing.

This pattern is sometimes called **Corrective RAG (CRAG)** — a small piece
of the broader "agentic RAG" trend in 2025–2026 production LLM systems.

## Stack (100% free, runs locally)

| Component | Tool |
|---|---|
| Vector database | [ChromaDB](https://www.trychroma.com/) (local, open-source) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (free, CPU-friendly) |
| LLM | [Ollama](https://ollama.com/) running `llama3.2` (free, local) |

No API keys. No cloud costs. Everything runs on your machine.

## Setup

```bash
# 1. Install Ollama from https://ollama.com/download, then:
ollama pull llama3.2

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Ingest the sample documents into the vector database
python ingest.py
```

## Usage

**Try the naive (baseline) version:**
```bash
python rag_naive.py
```

**Try the self-correcting version:**
```bash
python rag_agentic.py
```

**See both side by side (best for understanding the difference):**
```bash
python compare_demo.py
```

## How it works

```
User question
     │
     ▼
Embed question → search vector DB → retrieve top-k chunks
     │
     ▼
┌─────────────────────────────────────┐
│  CHECKPOINT: Ask LLM to grade        │
│  "Is this context sufficient?"       │
└─────────────────────────────────────┘
     │
     ├── YES → generate answer from context
     │
     └── NO  → rewrite query → retrieve again (up to 2 retries)
                  │
                  └── still NO after retries → honestly report
                      "I don't have enough information"
```

## Project structure

```
.
├── data/
│   └── cloudsync_docs.txt    # sample knowledge base (fictional product docs)
├── ingest.py                 # chunks docs + stores embeddings in ChromaDB
├── rag_naive.py               # baseline RAG, no quality check
├── rag_agentic.py             # self-correcting RAG with grading + retry
├── compare_demo.py            # runs both side by side on the same questions
└── requirements.txt
```

## Example queries to try

The sample docs cover a fictional product called CloudSync Pro. Try:

- `"How much does the Business tier cost?"` — in-scope, both should succeed
- `"Does CloudSync Pro work with Kubernetes deployments?"` — **not** in the docs at all; best example of naive RAG hallucinating vs. agentic RAG catching it
- `"What happens if I cancel my account, do I get my files back?"` — also out of scope, good second example
<img width="1811" height="776" alt="image" src="https://github.com/user-attachments/assets/3ca8b88c-3a05-44b1-9f5e-2f9e5c56e4f0" />
<img width="1801" height="633" alt="image" src="https://github.com/user-attachments/assets/eca10536-f931-47b2-8618-c1fa7690af2f" />

## Notes

This is intentionally a minimal, readable implementation (not a production
framework) so the core idea — grade before you generate — is easy to follow
and extend. Swap in your own `.txt` files in `data/`, or point it at a
larger Ollama model (e.g. `llama3.1:8b`) for better grading accuracy.
