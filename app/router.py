from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from .schemas import ChatRequest, Message
from .ollama_client import generate_from_ollama
from .rag.agent_advanced import run_advanced_rag

router = APIRouter()


def format_history_for_llm(history: list[Message]) -> str:
    """
    Turn multi-turn history into a simple chat transcript for the model.

    Example:
    User: hi
    Assistant: hello!
    User: how about visa?
    """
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
                use_thinking_model=request.use_thinking_model
            )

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
