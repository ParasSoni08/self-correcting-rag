"""
STEP 3: SELF-CORRECTING (AGENTIC) RAG -- the "after" version
===============================================================
Concept: This is the actual idea behind the blog. We insert a CHECKPOINT
between retrieval and generation. Instead of blindly trusting whatever the
vector database returned, we ask the LLM to grade its own retrieval:

   "Given this context, can you actually answer this question? yes/no"

This is called "self-reflection" or "grading" in agentic AI design --
the model evaluates its own intermediate output before committing to a
final answer, instead of going straight from retrieval to generation.

If the grade is NO:
   - We ask the LLM to rewrite the search query (the user's original
     phrasing might not match the document's wording -- e.g. user says
     "how much does it cost" but the doc says "pricing tiers")
   - We re-retrieve using the new query
   - We try grading again (up to a max number of retries, so we don't loop forever)

If the grade is still NO after retries:
   - We HONESTLY tell the user we couldn't find a good answer, instead of
     guessing. This is the key behavioral difference from naive RAG.

This pattern is sometimes called "Corrective RAG" (CRAG) in recent
research, and it's one of the more practical "agentic RAG" patterns being
adopted in production systems in 2025-2026.
"""

import chromadb
from chromadb.utils import embedding_functions
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"
MAX_RETRIES = 2

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=embedding_fn
)


def retrieve(query, top_k=3):
    results = collection.query(query_texts=[query], n_results=top_k)
    return results["documents"][0]


def ask_ollama(prompt):
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    })
    return response.json()["response"].strip()


def grade_context(query, context):
    """
    The 'checkpoint' step. Ask the LLM to judge -- in a strict, parseable
    format -- whether the retrieved context is actually sufficient to
    answer the question. We force a single-word answer to make this
    reliable to parse in code.
    """
    prompt = f"""You are a strict grader. Given a question and some context,
decide if the context contains enough information to answer the question.

Context:
{context}

Question: {query}

Reply with exactly one word: YES or NO. Nothing else."""

    verdict = ask_ollama(prompt).strip().upper()
    return "YES" in verdict


def rewrite_query(original_query, context):
    """
    If retrieval failed, the LLM tries rephrasing the question --
    e.g. using different keywords -- so the next vector search has a
    better chance of matching how the documents are actually worded.
    """
    prompt = f"""The following search query did not retrieve useful context
from a knowledge base.

Original query: {original_query}

Some context that was retrieved (but was NOT sufficient):
{context}

Rewrite the query using different keywords or phrasing that might match
the knowledge base better. Reply with ONLY the rewritten query, nothing else."""

    return ask_ollama(prompt).strip()


def generate_answer(query, context):
    prompt = f"""Answer the question using ONLY the context below.
Be concise and direct.

Context:
{context}

Question: {query}

Answer:"""
    return ask_ollama(prompt)


def agentic_rag(query):
    trace = []  # keeps a log of every step, useful for the blog's demo output
    current_query = query

    for attempt in range(MAX_RETRIES + 1):
        chunks = retrieve(current_query)
        context = "\n\n".join(chunks)

        is_good = grade_context(query, context)  # always grade against ORIGINAL question
        trace.append({
            "attempt": attempt + 1,
            "query_used": current_query,
            "chunks": chunks,
            "graded_sufficient": is_good
        })

        if is_good:
            answer = generate_answer(query, context)
            return {
                "answer": answer,
                "trace": trace,
                "status": "answered_with_confidence"
            }

        if attempt < MAX_RETRIES:
            current_query = rewrite_query(current_query, context)

    # Exhausted all retries -- be honest instead of guessing
    return {
        "answer": "I couldn't find sufficient information in the knowledge base to confidently answer this question. Rather than guess, I'm flagging this as unanswered.",
        "trace": trace,
        "status": "honest_failure"
    }


if __name__ == "__main__":
    question = input("Ask a question: ")
    result = agentic_rag(question)

    print("\n--- Trace (what the system did, step by step) ---")
    for step in result["trace"]:
        print(f"\nAttempt {step['attempt']}:")
        print(f"  Query used: {step['query_used']}")
        print(f"  Sufficient context? {step['graded_sufficient']}")

    print(f"\n--- Final status: {result['status']} ---")
    print(f"--- Answer ---\n{result['answer']}")
