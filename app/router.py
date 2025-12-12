from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from .schemas import ChatRequest, Message
from .ollama_client import generate_from_ollama, MODEL_STANDARD
from .rag.agent_advanced import run_advanced_rag
from .cv_agent import parse_pdf_with_docling, analyze_cv_summary, analyze_cv_details, expand_job_description, calculate_job_fit, validate_and_repair_format
from fastapi import UploadFile, File, Form, HTTPException
import shutil
import os
import tempfile

router = APIRouter()


def format_history_for_llm(history: list[Message]) -> str:
    lines = []
    for msg in history:
        if not msg.content:
            continue
        role = "User" if msg.role == "user" else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    history_text = format_history_for_llm(request.history)

    def stream():
        try:
            draft_stream, context = run_advanced_rag(
                request.message, 
                history=history_text, 
                use_thinking_model=request.use_thinking_model,
                use_light_model=request.use_light_model
            )

            # Extract job links if available
            job_links = context.get("job_links", [])
            
            # Display job links FIRST (before AI response)
            if job_links:
                yield "### 📋 채용 공고 링크\n\n"
                for i, job in enumerate(job_links, 1):
                    company = job.get("company", "회사명 미상")
                    category = job.get("job_category", "직무 미상")
                    link = job.get("link", "")
                    desc = job.get("description", "")
                    
                    yield f"{i}. **[{company} - {category}]({link})**\n"
                    if desc:
                        yield f"   {desc}...\n"
                    yield "\n"
                
                yield "\n---\n\n"

            # If debug mode is on, prepend chunk information
            if request.debug_mode:
                source = context.get("source", "unknown")
                data = context.get("data", [])
                thoughts = context.get("thoughts", "")

                if thoughts:
                    yield "🧠 **Thinking Process:**\n\n"
                    yield f"{thoughts}\n\n"
                    yield "---\n\n"

                if source == "rag":
                    yield "📚 **Retrieved RAG Chunks:**\n\n"
                    for i, c in enumerate(data, 1):
                        yield f"**[Chunk {i}]** (Score: {c.get('score', 0):.4f})\n"
                        yield f"Source: {c.get('metadata', {}).get('source', 'unknown')}\n"
                        yield f"Content: {c['content'][:200]}...\n\n"
                
                elif source == "search":
                    yield "🌐 **Triggered Search Agent** (RAG confidence low)\n\n"
                    yield "📚 **Search Results:**\n\n"
                    for i, res in enumerate(data, 1):
                        yield f"**[{i}] {res.get('title', 'No Title')}**\n"
                        yield f"URL: {res.get('href', '#')}\n"
                        yield f"Snippet: {res.get('body', '')[:200]}...\n\n"

                yield "---\n\n**AI Response:**\n\n"

            for chunk in draft_stream:
                yield chunk
        except Exception as e:
            yield f"\n[SERVER ERROR] {e}\n"

    return StreamingResponse(stream(), media_type="text/plain")

@router.post("/analyze-cv")
async def analyze_cv(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    model_name: str = Form(MODEL_STANDARD)
):
    # Save uploaded file to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        # Parse PDF
        print(f"Processing file: {file.filename} at {tmp_path}")
        cv_text = parse_pdf_with_docling(tmp_path)
        if not cv_text:
             print("PDF parsing returned empty text.")
             raise HTTPException(status_code=400, detail="Failed to parse PDF")
        
        print(f"CV Text extracted ({len(cv_text)} chars). Starting analysis with model {model_name}...")
        
        # Generator to stream both phases
        async def workflow_stream():
            # Step 0: Expand JD and Calculate Fit
            print("DEBUG: Step 0 - Expanding JD and Calculating Fit...")
            expanded_jd = expand_job_description(job_description)
            fit_score, cv_summary, jd_summary = calculate_job_fit(cv_text, expanded_jd)
            
            # Phase 1: Summary
            summary_xml = ""
            print("DEBUG: Starting Phase 1 (Summary)...")
            for chunk in analyze_cv_summary(cv_text, expanded_jd, fit_score, cv_summary, jd_summary, model_name):
                summary_xml += chunk
                yield chunk
            
            # Add separator after summary
            yield "\n\n"
            
            # Ensure summary is complete before Phase 2
            print(f"DEBUG: Phase 1 Complete. Full Summary:\n{summary_xml}")
            
            # Phase 2: Details (collect full output before streaming)
            print("DEBUG: Starting Phase 2 (Details)...")
            details_output = ""
            for chunk in analyze_cv_details(cv_text, expanded_jd, summary_xml, model_name):
                details_output += chunk
            
            print("DEBUG: Phase 2 Complete. Running quality control...")
            
            # Quality Control: Validate and repair format
            validated_output = validate_and_repair_format(details_output)
            
            print("DEBUG: Quality control complete. Streaming validated output...")
            # Stream the validated output to UI
            yield validated_output

        return StreamingResponse(
            workflow_stream(),
            media_type="text/plain"
        )
    except Exception as e:
        print(f"Error in analyze_cv: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@router.post("/search-jobs-by-skills")
async def search_jobs_by_skills(skills: str = Form(...)):
    """
    Searches for job postings based on CV skills.
    Returns job links directly from RAG.
    """
    from .rag.pinecone_retriever import retrieve_chunks
    from .rag.job_link_extractor import extract_job_links, format_job_links_markdown
    
    # Retrieve job postings matching skills
    chunks = retrieve_chunks(skills, top_k=10)
    job_links = extract_job_links(chunks)
    
    # Format response
    response = {
        "job_count": len(job_links),
        "jobs": job_links,
        "formatted_message": format_job_links_markdown(job_links) if job_links else "관련 채용 공고를 찾을 수 없습니다."
    }
    
    return response
