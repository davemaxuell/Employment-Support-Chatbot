import requests
from .config import THINKING_MODEL_NAME

OLLAMA_URL = "http://localhost:11434/api/generate"

def generate_thoughts(query: str, context_text: str, history: str = "") -> str:
    """
    Uses the thinking model to reason about the query and context.
    Returns the generated thoughts/reasoning.
    """
    prompt = f"""
You are a deep thinking AI. Your task is to analyze the user's question and the provided context to plan a comprehensive answer.
Do not answer the question directly. Instead, output your reasoning process, step-by-step analysis, and key points to cover.

CONTEXT:
{context_text}

HISTORY:
{history}

USER QUESTION:
{query}

REASONING:
"""
    payload = {
        "model": THINKING_MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload)
        r.raise_for_status()
        data = r.json()
        return data.get("response", "")
    except Exception as e:
        return f"[Thinking Error] Could not generate thoughts: {e}"
