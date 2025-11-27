from typing import List, Dict

def build_rag_prompt(query: str, chunks: List[Dict]) -> str:
    if chunks:
        context_text = ""
        for i, c in enumerate(chunks, start=1):
            src = c["metadata"].get("source", "")
            page = c["metadata"].get("page", "")
            context_text += f"[{i}] (source={src}, page={page})\n{c['content']}\n\n"
    else:
        context_text = "No relevant documents found."

    prompt = f"""
You are a highly knowledgeable assistant.

Answer the user's QUESTION using only the CONTEXT provided.
If the CONTEXT does not contain enough information, say
"I am not sure based on the provided documents."

Always avoid hallucinations.

CONTEXT:
{context_text}

QUESTION:
{query}

ANSWER:
"""

    return prompt.strip()

def build_router_prompt(query: str, history: str=""):
    return f"""
You are a query router for an AI assistant.

User query:
{query}

Your task:
1. Decide if document retrieval is needed.
2. Choose which document collections to search (choose from: visa, dorm, nhis, bufs, scholarship).
3. Decide how many chunks to retrieve (3 to 10).

Respond STRICTLY as JSON:

{{
  "need_retrieval": "yes/no",
  "collections": ["visa", "nhis"],
  "k": 3
}}
"""

def build_synthesis_prompt(query, chunks, history=""):
    ctx = ""
    for i, c in enumerate(chunks, 1):
        ctx += f"[{i}] {c['content']}\n\n"

    return f"""
You are an expert reasoner. Do not answer the user yet.

CONTEXT:
{ctx}

HISTORY:
{history}

QUESTION:
{query}

TASK:
Think step-by-step about the answer.
Output ONLY your internal reasoning plan. Do NOT output the final answer.
"""

def build_selfcheck_prompt(query, chunks, draft):
    ctx = ""
    for i, c in enumerate(chunks, 1):
        ctx += f"[{i}] {c['content']}\n\n"

    return f"""
CONTEXT:
{ctx}

DRAFT ANSWER:
{draft}

TASK:
1. Compare draft answer with CONTEXT.
2. Fix any hallucinations.
3. Output ONLY the final corrected answer.
"""
