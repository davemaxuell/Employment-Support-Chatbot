from .prompt_builder import build_router_prompt
from ..ollama_client import generate_from_ollama_sync
import json

def analyze_query(query: str, history: str = ""):
    prompt = build_router_prompt(query, history)
    result = generate_from_ollama_sync(prompt)

    # Expect strict JSON output
    try:
        data = json.loads(result)
        return {
            "need_retrieval": data.get("need_retrieval", True),
            "collections": data.get("collections", ["general"]),
            "k": data.get("k", 6),
        }
    except:
        return {
            "need_retrieval": True,
            "collections": ["general"],
            "k": 3,
        }
