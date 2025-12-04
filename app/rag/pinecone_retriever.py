from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec
import os

from .config import PINECONE_API_KEY, PINECONE_INDEX_NAME, TOP_K
from .embedder import embed_query

pc = Pinecone(api_key=PINECONE_API_KEY)
print(f"🔗 DEBUG: Connecting to Pinecone index: {PINECONE_INDEX_NAME}")
index = pc.Index(name=PINECONE_INDEX_NAME)


def retrieve_chunks(query: str, top_k: int = TOP_K) -> List[Dict]:
    q_vec = embed_query(query)

    res = index.query(
        vector=q_vec,
        top_k=top_k,
        include_metadata=True,
    )

    chunks = []
    for m in res.matches:
        meta = m.metadata or {}
        
        # Format job posting data
        content = meta.get("content", "")
        
        # If this is a job posting (has job_category or link), format it nicely
        if meta.get("job_category") or meta.get("link"):
            job_category = meta.get("job_category", "미분류")
            company_name = meta.get("company_name", "회사명 미상")
            description = meta.get("description", "")
            link = meta.get("link", "")
            categories = meta.get("categories", [])
            
            # Build formatted content
            content = f"직무: {job_category}\n"
            content += f"회사: {company_name}\n"
            if categories:
                content += f"카테고리: {', '.join(categories)}\n"
            if description:
                content += f"설명: {description}\n"
            if link:
                content += f"링크: {link}\n"
        
        chunks.append({
            "id": m.id,
            "score": m.score,
            "content": content,
            "metadata": meta,
        })

    return chunks
