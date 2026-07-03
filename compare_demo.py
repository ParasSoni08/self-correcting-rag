"""
DEMO: Naive RAG vs Self-Correcting RAG, side by side
======================================================
This is the script to run for your blog screenshots / GitHub README.
It asks the SAME question to both pipelines and shows the difference.

Good demo questions to try with the included cloudsync_docs.txt:

  GOOD MATCH (both should succeed):
    "How much does the Business tier cost?"

  TRICKY PHRASING (naive RAG may struggle, agentic RAG should recover):
    "What happens if I cancel my account, do I get my files back?"
    (the doc never discusses cancellation/account deletion at all --
     naive RAG may hallucinate an answer from general knowledge,
     agentic RAG should recognize this and rewrite the query, then
     honestly report it cannot find the answer)

  OUT OF SCOPE (best demo of the "lying" problem):
    "Does CloudSync Pro work with Kubernetes deployments?"
    (not in the docs at all -- watch what naive RAG does vs agentic RAG)
"""

from rag_naive import naive_rag
from rag_agentic import agentic_rag


def run_comparison(question):
    print("=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    print("\n🔹 NAIVE RAG (no quality check)")
    print("-" * 70)
    naive_answer, naive_chunks = naive_rag(question)
    print(f"Answer: {naive_answer}\n")

    print("🔸 SELF-CORRECTING RAG (agentic, with grading + retry)")
    print("-" * 70)
    result = agentic_rag(question)
    for step in result["trace"]:
        check = "✅ sufficient" if step["graded_sufficient"] else "❌ insufficient, retrying with new query"
        print(f"  Attempt {step['attempt']}: query=\"{step['query_used']}\" -> {check}")
    print(f"\nFinal status: {result['status']}")
    print(f"Answer: {result['answer']}")
    print("\n")


if __name__ == "__main__":
    questions = [
        "How much does the Business tier cost?",
        "Does CloudSync Pro work with Kubernetes deployments?",
        "What happens if I cancel my account, do I get my files back?",
    ]

    for q in questions:
        run_comparison(q)
