from .agent_router import analyze_query
from .pinecone_retriever import retrieve_chunks
from .agent_rerank import rerank_chunks
from .agent_synthesis import synthesize_answer
from .agent_selfcheck import verify_answer
from ..ollama_client import generate_from_ollama_stream

import time

def run_advanced_rag(query: str, history=""):
    start_total = time.time()
    
    # Step 1: Router decides retrieval logic
    t0 = time.time()
    route = analyze_query(query, history)
    print(f"DEBUG: [Timing] Router took {time.time() - t0:.2f}s")

    if not route["need_retrieval"]:
        return generate_from_ollama_stream(query), []

    # Step 2: Retrieve
    t0 = time.time()
    chunks = retrieve_chunks(query, top_k=route["k"])
    print(f"DEBUG: [Timing] Retrieval took {time.time() - t0:.2f}s")

    # Step 3: Rerank
    t0 = time.time()
    chunks = rerank_chunks(query, chunks)
    print(f"DEBUG: [Timing] Rerank took {time.time() - t0:.2f}s")

    # Step 4: Synthesis (internal CoT)
    t0 = time.time()
    plan = synthesize_answer(query, chunks, history)
    print(f"DEBUG: [Timing] Synthesis took {time.time() - t0:.2f}s")

    # Step 5: Build main prompt including the plan
    rag_prompt = f"""
You are a helpful assistant.

INTERNAL PLAN:
{plan}

Now answer the user's question based on the context.

QUESTION:
{query}

ANSWER:
"""

    # Step 6: Stream the draft answer
    print(f"DEBUG: [Timing] Total setup took {time.time() - start_total:.2f}s (starting stream)")
    draft_stream = generate_from_ollama_stream(rag_prompt)

    return draft_stream, chunks
