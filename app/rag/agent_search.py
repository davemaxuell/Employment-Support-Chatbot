from tavily import TavilyClient
from ..ollama_client import generate_from_ollama, MODEL_STANDARD
from .agent_thinking import generate_thoughts
from .config import TAVILY_API_KEY
import time
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

def clean_url(url: str) -> str:
    """
    Clean tracking parameters and validate URL.
    Returns cleaned URL or empty string if suspicious.
    """
    try:
        parsed = urlparse(url)
        
        # Block suspicious domains
        suspicious_domains = ['bit.ly', 'tinyurl.com', 'goo.gl', 't.co']
        if any(domain in parsed.netloc for domain in suspicious_domains):
            print(f"WARNING: Blocked suspicious short URL: {url}")
            return ""
        
        # Remove common tracking parameters
        if parsed.query:
            params = parse_qs(parsed.query)
            # Keep only essential params, remove tracking
            tracking_params = ['utm_source', 'utm_medium', 'utm_campaign', 'fbclid', 'gclid', 'srsltid']
            cleaned_params = {k: v for k, v in params.items() if k not in tracking_params}
            
            # Reconstruct URL with cleaned params
            new_query = urlencode(cleaned_params, doseq=True)
            cleaned = urlunparse((parsed.scheme, parsed.netloc, parsed.path, 
                                 parsed.params, new_query, parsed.fragment))
            return cleaned
        
        return url
    except Exception as e:
        print(f"ERROR cleaning URL {url}: {e}")
        return ""

def _search_metadata(results=None, thoughts: str = "", error: str = "") -> dict:
    return {"results": results or [], "thoughts": thoughts, "error": error}


def run_search_agent(
    query: str,
    history: str = "",
    use_thinking_model: bool = False,
    model_name: str = MODEL_STANDARD,
):
    """
    Performs a web search using Tavily and synthesizes an answer using the LLM.
    Optionally uses the thinking model to reason about the search results.
    """
    print(f" [Search Agent] Triggered for: {query}")

    if not TAVILY_API_KEY:
        error = "TAVILY_API_KEY is not configured. Copy .env.example to .env and set TAVILY_API_KEY before using web search."

        def missing_key_stream():
            yield f"\n[Search Error] {error}\n"

        return missing_key_stream(), _search_metadata(error=error)
    
    # 1. Search
    results = []
    try:
        tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
        # basic search depth is faster, advanced is deeper. basic is usually enough for RAG.
        response = tavily_client.search(query, search_depth="basic", max_results=3)
        
        # Map Tavily results to our expected format
        # Tavily returns 'content' and 'url', we used 'body' and 'href' with ddgs
        for res in response.get("results", []):
            raw_url = res.get("url", "")
            cleaned_url = clean_url(raw_url)
            
            # Only add if URL is valid and not blocked
            if cleaned_url:
                print(f"DEBUG: Adding result - {res.get('title', 'No Title')}")
                print(f"DEBUG: Original URL: {raw_url}")
                print(f"DEBUG: Cleaned URL: {cleaned_url}")
                results.append({
                    "title": res.get("title", "No Title"),
                    "href": cleaned_url,
                    "body": res.get("content", "")
                })
            else:
                print(f"WARNING: Skipped suspicious URL: {raw_url}")
            
    except Exception as e:
        error = str(e)

        def error_stream():
            yield f"\n[Search Error] {error}\n"
        return error_stream(), _search_metadata(error=error)

    if not results:
        def empty_stream():
            yield "No search results found to answer your question.\n"
        return empty_stream(), _search_metadata()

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
        "**매우 중요**: 모든 정보 출처의 URL을 반드시 포함하십시오. "
        "링크는 마크다운 형식 [텍스트](URL)을 사용하십시오. "
        "예: [백엔드 개발자 (부산) - 사람인](https://www.saramin.co.kr/...) "
        "중요: 사용자의 질문과 동일한 언어(한국어)로 답변하십시오."
    )

    # 4. Stream response
    def stream():
        yield f"🌐 Searching the Web...\n\n"
        # Delegate to Ollama for synthesis
        for chunk in generate_from_ollama(prompt, model_name=model_name):
            yield chunk
        
        # Always append source URLs at the end to ensure they're visible
        yield "\n\n---\n**참고 링크:**\n"
        for i, res in enumerate(results, 1):
            url = res.get('href', '#')
            title = res.get('title', 'No Title')
            # Only include if it's a valid URL
            if url.startswith('http'):
                yield f"\n{i}. [{title}]({url})"

    # Return thoughts as well so the caller can use/display them
    return stream(), _search_metadata(results, thoughts)
