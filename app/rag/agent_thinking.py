import requests
from .config import THINKING_MODEL_NAME

OLLAMA_URL = "http://localhost:11434/api/generate"

def generate_thoughts(query: str, context_text: str, history: str = "") -> str:
    """
    Uses the thinking model to reason about the query and context.
    Returns the generated thoughts/reasoning.
    """
    prompt = f"""
당신은 깊이 생각하는 AI입니다. 당신의 임무는 사용자의 질문과 제공된 문맥을 분석하여 포괄적인 답변을 계획하는 것입니다.
질문에 직접 답변하지 마십시오. 대신, 추론 과정, 단계별 분석, 그리고 답변에 포함해야 할 핵심 내용을 출력하십시오.

문맥(CONTEXT):
{context_text}

대화 기록(HISTORY):
{history}

사용자 질문(USER QUESTION):
{query}

추론(REASONING):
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
