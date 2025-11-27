from duckduckgo_search import DDGS
from ..ollama_client import generate_from_ollama

def run_search_agent(query: str):
    """
    Performs a web search using DuckDuckGo and synthesizes an answer using the LLM.
    """
    print(f" [Search Agent] Triggered for: {query}")
    
    # 1. Search
    results = []
    try:
        with DDGS() as ddgs:
            # simple text search
            # max_results=3 is usually enough for a quick summary
            search_gen = ddgs.text(query, max_results=3)
            if search_gen:
                results = list(search_gen)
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

    # 3. Prompt
    prompt = (
        "You are a helpful assistant. The user asked a question that was not found in the internal knowledge base.\n"
        "Here are some search results from the internet:\n\n"
        f"{context_str}\n"
        f"User Question: {query}\n\n"
        "Based on the search results above, provide a comprehensive answer. "
        "Cite the sources if possible."
    )

    # 4. Stream response
    def stream():
        yield f"🌐 **Searching the Web...**\n\n"
        # Delegate to Ollama for synthesis
        for chunk in generate_from_ollama(prompt):
            yield chunk

    return stream(), results
