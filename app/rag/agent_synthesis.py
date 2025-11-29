from .prompt_builder import build_synthesis_prompt
from ..ollama_client import generate_from_ollama_sync, MODEL_STANDARD

def synthesize_answer(query: str, chunks: list, history: str = "", model_name: str = MODEL_STANDARD) -> str:
    """
    Synthesizes an answer using the LLM based on the retrieved chunks.
    Returns the answer string.
    """
    prompt = build_synthesis_prompt(query, chunks, history)
    
    return generate_from_ollama_sync(prompt, model_name=model_name)
