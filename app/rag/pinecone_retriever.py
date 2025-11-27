from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec
import os

from .config import PINECONE_API_KEY, PINECONE_INDEX_NAME, TOP_K
from .embedder import embed_query

pc = Pinecone(api_key=PINECONE_API_KEY)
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
        chunks.append({
            "id": m.id,
            "score": m.score,
            "content": meta.get("content", ""),
            "metadata": meta,
        })

    return chunks
