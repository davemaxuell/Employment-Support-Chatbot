import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_STANDARD = "exaone3.5:7.8b"
MODEL_LIGHT = "exaone3.5:2.4b"
MODEL_DEEP = "exaone-deep:7.8b"

def generate_from_ollama(prompt: str, model_name: str = MODEL_STANDARD) -> str:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": True
    }

    with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                try:
                    chunk = json.loads(line)
                    # Ollama returns 'response' field for 'generate' endpoint
                    # or 'message' field for 'chat' endpoint.
                    # Based on payload, we are using 'generate' endpoint (implied by 'prompt' key).
                    # But let's handle both just in case.
                    if "response" in chunk:
                        yield chunk["response"]
                    elif "message" in chunk and "content" in chunk["message"]:
                        yield chunk["message"]["content"]
                except json.JSONDecodeError:
                    continue

def generate_from_ollama_sync(prompt: str, model_name: str = MODEL_STANDARD) -> str:
    """Synchronous version that returns the complete response."""
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False
    }
    
    r = requests.post(OLLAMA_URL, json=payload)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")

def generate_from_ollama_stream(prompt: str, model_name: str = MODEL_STANDARD):
    """Alias for generate_from_ollama for compatibility."""
    return generate_from_ollama(prompt, model_name)
