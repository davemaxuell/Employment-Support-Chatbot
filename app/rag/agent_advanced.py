from .agent_planner import plan_execution
from .pinecone_retriever import retrieve_chunks
from .agent_rerank import rerank_chunks
from .agent_synthesis import synthesize_answer
from ..ollama_client import generate_from_ollama_stream, MODEL_STANDARD, MODEL_LIGHT
from .agent_search import run_search_agent
from .agent_thinking import generate_thoughts
import time
import json

def run_advanced_rag(query: str, history="", use_thinking_model=False, use_light_model=False):
    start_total = time.time()
    
    # Determine model to use
    selected_model = MODEL_LIGHT if use_light_model else MODEL_STANDARD
    print(f"DEBUG: Using model: {selected_model}")

    # Step 1: Planner decides execution strategy
    t0 = time.time()
    # Pass model choice to planner if needed, or keep planner on standard/light?
    # Planner is critical, maybe keep it on standard or use selected?
    # Let's use selected model for consistency and speed if requested.
    plan = plan_execution(query, history, model_name=selected_model)
    print(f"DEBUG: [Timing] Planner took {time.time() - t0:.2f}s")
    print(f"DEBUG: [Plan] {json.dumps(plan, indent=2, ensure_ascii=False)}")

    # Check for missing info (Optional: could return early here if we want to ask user)
    # For now, we proceed with what we have.

    chunks = []
    search_results = []
    search_thoughts = ""

    # Step 2: Execute RAG if needed
    if plan["routing"]["use_rag"]:
        t0 = time.time()
        rag_query = plan["rag"].get("retrieval_query", query)
        # Retrieve 10 results for better job posting coverage
        chunks = retrieve_chunks(rag_query, top_k=10)
        print(f"DEBUG: [Timing] Retrieval took {time.time() - t0:.2f}s")
        
        # Check confidence threshold - if RAG results are low quality, trigger search
        from .config import RAG_CONFIDENCE_THRESHOLD
        if chunks:
            best_score = chunks[0].get("score", 0.0)
            print(f"DEBUG: [Confidence Check] Best RAG score: {best_score:.3f} (threshold: {RAG_CONFIDENCE_THRESHOLD})")
            if best_score < RAG_CONFIDENCE_THRESHOLD and not plan["routing"]["use_search"]:
                print(f"DEBUG: [Auto-Fallback] RAG confidence too low ({best_score:.3f} < {RAG_CONFIDENCE_THRESHOLD}), triggering search agent...")
                plan["routing"]["use_search"] = True
                plan["web_search"]["search_query"] = query

    # Step 3: Execute Web Search if needed
    if plan["routing"]["use_search"]:
        t0 = time.time()
        search_query = plan["web_search"].get("search_query", query)
        print(f"DEBUG: [Search] Triggering Search Agent for: {search_query}")
        # We need run_search_agent to return data, not just stream
        # We'll use the existing function but we might need to adjust how we consume it
        # For now, let's assume we can get the data. 
        # Actually, run_search_agent returns (stream, metadata). Metadata has "results".
        # Search agent uses its own logic, maybe we should pass model there too?
        # For now, let's keep search agent simple or update it if needed. 
        # It uses generate_from_ollama internally. Let's update it later if needed.
        # But wait, run_search_agent signature doesn't accept model_name yet.
        # Let's assume search agent uses standard or we update it. 
        # Given the plan, we didn't explicitly say we'd update search agent model, but we should for consistency.
        # However, let's stick to the plan for now and update search agent if we have time.
        _, search_data = run_search_agent(search_query, history, use_thinking_model)
        search_results = search_data.get("results", [])
        search_thoughts = search_data.get("thoughts", "")
        print(f"DEBUG: [Timing] Search took {time.time() - t0:.2f}s")

    # If neither, fallback to RAG (or just chat)
    if not chunks and not search_results:
        # If the plan said no retrieval but we are here, maybe just chat?
        # But let's default to RAG with original query if nothing else
        pass

    # Combine context
    # We will treat search results as chunks for the synthesis step
    for res in search_results:
        chunks.append({
            "content": f"Title: {res.get('title')}\nURL: {res.get('href')}\nSnippet: {res.get('body')}",
            "metadata": {"source": "web_search", "page": "internet"},
            "score": 1.0 # High score for search results
        })

    # Step 3: Rerank
    t0 = time.time()
    chunks = rerank_chunks(query, chunks)
    print(f"DEBUG: [Timing] Rerank took {time.time() - t0:.2f}s")

    # Step 3.5: Thinking Model (Optional)
    thoughts = ""
    if use_thinking_model:
        print("DEBUG: [Thinking] Generating thoughts...")
        t0 = time.time()
        # Prepare context text for thinking model
        context_text = "\n\n".join([c["content"] for c in chunks])
        thoughts = generate_thoughts(query, context_text, history)
        print(f"DEBUG: [Timing] Thinking took {time.time() - t0:.2f}s")

    # Step 4: Synthesis (internal CoT)
    t0 = time.time()
    # Pass model to synthesis
    synthesis_plan = synthesize_answer(query, chunks, history, model_name=selected_model)
    print(f"DEBUG: [Timing] Synthesis took {time.time() - t0:.2f}s")

    # Step 5: Build main prompt including the plan and thoughts
    rag_prompt = f"""
당신은 유용한 AI 비서입니다.

내부 계획(Internal Plan):
{synthesis_plan}

추론/생각(Thoughts):
{thoughts}

위의 문맥과 추론을 바탕으로 사용자의 질문에 답변하십시오. 링크는 마크다운 형식 [텍스트](URL)을 사용하고, 굵게(**)나 기울임꼴(*)은 사용하지 마십시오.
답변에 [Context [x]]와 같은 출처 표기를 포함하지 마십시오.
중요: 사용자의 질문과 동일한 언어(한국어)로 답변하십시오.

대화 기록(History):
{history}

사용자 질문:
{query}

답변:
"""

    # Step 6: Extract job links for direct display
    from .job_link_extractor import extract_job_links
    job_links = extract_job_links(chunks)
    
    # Step 7: Stream the draft answer
    print(f"DEBUG: [Timing] Total setup took {time.time() - start_total:.2f}s (starting stream)")
    draft_stream = generate_from_ollama_stream(rag_prompt, model_name=selected_model)

    return draft_stream, {"source": "rag", "data": chunks, "thoughts": thoughts, "plan": plan, "job_links": job_links}
