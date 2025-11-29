from ..ollama_client import generate_from_ollama_sync, MODEL_STANDARD
from .prompt_builder import build_planner_prompt
import json
import re

def plan_execution(query: str, history: str = "", model_name: str = MODEL_STANDARD) -> dict:
    """
    Generates a structured execution plan for the given query.
    """
    prompt = build_planner_prompt(query, history)
    
    # Call LLM to generate the plan
    result = generate_from_ollama_sync(prompt, model_name=model_name)

    try:
        # Attempt to parse JSON
        # Sometimes models wrap JSON in ```json ... ```
        clean_result = result.strip()
        if clean_result.startswith("```json"):
            clean_result = clean_result[7:]
        if clean_result.endswith("```"):
            clean_result = clean_result[:-3]
        
        plan = json.loads(clean_result)
        return plan
    except Exception as e:
        print(f"Error parsing plan JSON: {e}")
        # Fallback plan
        return {
            "intent": {"label": "unknown", "thinking_confidence": 0.0},
            "routing": {"use_rag": True, "use_search": False, "reason": "Fallback due to parsing error"},
            "rag": {"retrieval_query": query},
            "web_search": {"search_query": query, "expected_sources": []},
            "missing_information": []
        }
