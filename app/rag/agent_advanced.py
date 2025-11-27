from .agent_router import analyze_query
from .pinecone_retriever import retrieve_chunks
from .agent_rerank import rerank_chunks
from .agent_synthesis import synthesize_answer
from .agent_selfcheck import verify_answer
from ..ollama_client import generate_from_ollama_stream

from .agent_search import run_search_agent
from .agent_thinking import generate_thoughts
import time

def run_advanced_rag(query: str, history="", use_thinking_model=False):
    start_total = time.time()
    
    # Step 1: Router decides retrieval logic
    t0 = time.time()
    route = analyze_query(query, history)
    print(f"DEBUG: [Timing] Router took {time.time() - t0:.2f}s")

    if not route["need_retrieval"]:
        return generate_from_ollama_stream(query), {"source": "none", "data": []}

    # Step 2: Retrieve
    t0 = time.time()
    chunks = retrieve_chunks(query, top_k=route["k"])
    print(f"DEBUG: [Timing] Retrieval took {time.time() - t0:.2f}s")

    # Step 2.5: Check Similarity Threshold
    # If no chunks or best chunk is below 0.90, fallback to Web Search
    if not chunks or max(c['score'] for c in chunks) < 0.90:
        print(f"DEBUG: [Fallback] Max score < 0.90. Triggering Search Agent.")
        stream, results = run_search_agent(query)
        return stream, {"source": "search", "data": results}

    # Step 3: Rerank
    t0 = time.time()
    chunks = rerank_chunks(query, chunks)
    print(f"DEBUG: [Timing] Rerank took {time.time() - t0:.2f}s")

    # Step 3.5: Thinking Model (Optional)
    thoughts = ""
    if use_thinking_model:
        print("DEBUG: [Thinking] Generating thoughts...")
        t0 = time.time()
        # Prepare context text for thinking model
        context_text = "\n\n".join([c["content"] for c in chunks])
        thoughts = generate_thoughts(query, context_text, history)
        print(f"DEBUG: [Timing] Thinking took {time.time() - t0:.2f}s")

    # Step 4: Synthesis (internal CoT)
    t0 = time.time()
    plan = synthesize_answer(query, chunks, history)
    print(f"DEBUG: [Timing] Synthesis took {time.time() - t0:.2f}s")

    # Step 5: Build main prompt including the plan and thoughts
    rag_prompt = f"""
You are a helpful assistant.

INTERNAL PLAN:
{plan}

THOUGHTS/REASONING:
{thoughts}

Now answer the user's question based on the context and reasoning above.

QUESTION:
{query}

ANSWER:
"""

    # Step 6: Stream the draft answer
    print(f"DEBUG: [Timing] Total setup took {time.time() - start_total:.2f}s (starting stream)")
    draft_stream = generate_from_ollama_stream(rag_prompt)

    return draft_stream, {"source": "rag", "data": chunks, "thoughts": thoughts}
