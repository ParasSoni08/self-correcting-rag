"""
STEP 2: NAIVE RAG (the "before" version)
==========================================
Concept: This is the standard RAG pattern almost every tutorial teaches:
  1. Embed the user's question
  2. Find the top-k most similar chunks in the vector database
  3. Stuff those chunks into a prompt and ask the LLM to answer

The problem: if the retrieved chunks are irrelevant (wrong topic, vague
match, or the document just doesn't contain the answer), the LLM usually
doesn't say "I don't know." It quietly falls back on its own internal
knowledge and answers anyway -- sounding equally confident whether it's
right or wrong. That's the "lie."

We'll deliberately NOT fix this here, so you can compare it against the
self-correcting version in rag_agentic.py.
"""

import chromadb
from chromadb.utils import embedding_functions
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=embedding_fn
)


def retrieve(query, top_k=3):
    """Find the top_k chunks whose meaning is closest to the query."""
    results = collection.query(query_texts=[query], n_results=top_k)
    return results["documents"][0]  # list of chunk strings


def ask_ollama(prompt):
    """Send a prompt to the local Ollama server and get the model's reply."""
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    })
    return response.json()["response"]


def naive_rag(query):
    chunks = retrieve(query)
    context = "\n\n".join(chunks)

    prompt = f"""Answer the question using ONLY the context below.

Context:
{context}

Question: {query}

Answer:"""

    answer = ask_ollama(prompt)
    return answer, chunks


if __name__ == "__main__":
    question = input("Ask a question: ")
    answer, used_chunks = naive_rag(question)

    print("\n--- Retrieved chunks (what the system found) ---")
    for i, c in enumerate(used_chunks):
        print(f"[{i+1}] {c[:120]}...")

    print("\n--- Answer (naive RAG, no quality check) ---")
    print(answer)
