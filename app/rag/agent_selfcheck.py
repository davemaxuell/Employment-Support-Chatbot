from .prompt_builder import build_selfcheck_prompt
from ..ollama_client import generate_from_ollama_sync

def verify_answer(query, chunks, draft_answer):
    prompt = build_selfcheck_prompt(query, chunks, draft_answer)
    final_answer = generate_from_ollama_sync(prompt)
    return final_answer
