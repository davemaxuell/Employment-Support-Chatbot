from .prompt_builder import build_synthesis_prompt
from ..ollama_client import generate_from_ollama_sync

def synthesize_answer(query, chunks, history=""):
    prompt = build_synthesis_prompt(query, chunks, history)
    internal_plan = generate_from_ollama_sync(prompt)
    return internal_plan
