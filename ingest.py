"""
STEP 1: INGESTION
==================
Concept: Before an LLM can "search" your documents, we need to convert text
into numbers it can compare mathematically. We do this with EMBEDDINGS —
a model reads a chunk of text and outputs a list of numbers (a vector) that
represents the *meaning* of that text. Similar meanings -> similar vectors.

We store these vectors in ChromaDB (a free, local vector database). Later,
when a user asks a question, we embed the question the same way and ask
ChromaDB: "which stored chunks have vectors closest to this one?"
That's semantic search — matching by meaning, not exact keywords.
"""

import chromadb
from chromadb.utils import embedding_functions
import os

# ---- 1. Set up the embedding model ----
# all-MiniLM-L6-v2 is a small, free, open-source model (~80MB) that runs on
# CPU. It converts any sentence into a 384-number vector. No API key, no cost.
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# ---- 2. Set up ChromaDB (a local, free vector database) ----
# PersistentClient saves data to disk in ./chroma_db so it survives restarts.
client = chromadb.PersistentClient(path="./chroma_db")

# A "collection" is like a table in a normal database.
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=embedding_fn
)


def chunk_text(text, chunk_size=300, overlap=50):
    """
    Concept: LLMs and embedding models work better on small chunks of text
    rather than whole documents. We split text into overlapping windows so
    that an idea spanning a chunk boundary doesn't get cut off awkwardly.

    chunk_size = how many words per chunk
    overlap    = how many words repeat between consecutive chunks (context glue)
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_documents(folder_path="./data"):
    """Reads every .txt file in the data folder, chunks it, and stores it."""
    doc_id_counter = 0

    for filename in os.listdir(folder_path):
        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join(folder_path, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)
        print(f"📄 {filename}: split into {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],
                metadatas=[{"source": filename, "chunk_index": i}],
                ids=[f"doc_{doc_id_counter}"]
            )
            doc_id_counter += 1

    print(f"\n✅ Ingestion complete. Total chunks stored: {doc_id_counter}")


if __name__ == "__main__":
    ingest_documents()
