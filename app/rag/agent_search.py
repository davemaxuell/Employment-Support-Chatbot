from tavily import TavilyClient
from ..ollama_client import generate_from_ollama
from .agent_thinking import generate_thoughts
from .config import TAVILY_API_KEY
import time

def run_search_agent(query: str, history: str = "", use_thinking_model: bool = False):
    """
    Performs a web search using Tavily and synthesizes an answer using the LLM.
    Optionally uses the thinking model to reason about the search results.
    """
    print(f" [Search Agent] Triggered for: {query}")
    
    # 1. Search
    results = []
    try:
        tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
        # basic search depth is faster, advanced is deeper. basic is usually enough for RAG.
        response = tavily_client.search(query, search_depth="basic", max_results=3)
        
        # Map Tavily results to our expected format
        # Tavily returns 'content' and 'url', we used 'body' and 'href' with ddgs
        for res in response.get("results", []):
            results.append({
                "title": res.get("title", "No Title"),
                "href": res.get("url", "#"),
                "body": res.get("content", "")
            })
            
    except Exception as e:
        def error_stream():
            yield f"\n[Search Error] {e}\n"
        return error_stream(), []

    if not results:
        def empty_stream():
            yield "No search results found to answer your question.\n"
        return empty_stream(), []

    # 2. Format context
    context_str = ""
    for i, res in enumerate(results, 1):
        context_str += f"Source {i}: {res.get('title', 'No Title')}\n"
        context_str += f"URL: {res.get('href', '#')}\n"
        context_str += f"Snippet: {res.get('body', '')}\n\n"

    # 2.5 Thinking Model (Optional)
    thoughts = ""
    if use_thinking_model:
        print("DEBUG: [Search Agent] Generating thoughts...")
        t0 = time.time()
        thoughts = generate_thoughts(query, context_str, history)
        print(f"DEBUG: [Search Agent] Thinking took {time.time() - t0:.2f}s")

    # 3. Prompt
    prompt = (
        "당신은 유용한 AI 비서입니다. 사용자의 질문에 대한 답이 내부 지식 베이스에 없어 인터넷 검색 결과를 제공합니다.\n"
        "다음은 인터넷 검색 결과입니다:\n\n"
        f"{context_str}\n"
    )

    if thoughts:
        prompt += (
            f"추론/생각(Thoughts):\n"
            f"{thoughts}\n\n"
        )

    prompt += (
        f"사용자 질문: {query}\n\n"
        "위의 검색 결과(와 제공된 추론)를 바탕으로 포괄적인 답변을 제공하십시오. "
        "가능한 경우 출처를 인용하십시오. 링크는 마크다운 형식 [텍스트](URL)을 사용하고, 굵게(**)나 기울임꼴(*)은 사용하지 마십시오. "
        "중요: 사용자의 질문과 동일한 언어(한국어)로 답변하십시오."
    )

    # 4. Stream response
    def stream():
        yield f"🌐 Searching the Web...\n\n"
        # Delegate to Ollama for synthesis
        for chunk in generate_from_ollama(prompt):
            yield chunk

    # Return thoughts as well so the caller can use/display them
    return stream(), {"results": results, "thoughts": thoughts}
