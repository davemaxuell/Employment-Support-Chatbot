from .pinecone_retriever import retrieve_chunks
from .prompt_builder import build_rag_prompt


def run_basic_rag(query: str):
    """
    Runs a simple RAG: retrieve top_k chunks and build the final prompt.
    This returns the prompt string; the FastAPI route is responsible for
    streaming it with Ollama.
    """
    chunks = retrieve_chunks(query)
    print(f"DEBUG: Query: {query}")
    print(f"DEBUG: Retrieved {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        print(f"DEBUG: Chunk {i}: {c['content'][:50]}... (Score: {c['score']})")
    
    prompt = build_rag_prompt(query, chunks)
    return prompt, chunks
