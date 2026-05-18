import json
import os
from typing import List, Dict
from .pinecone_retriever import get_pinecone_index
from .embedder import embed_texts

def load_chunks_from_json(file_path: str) -> List[Dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def ingest_data(file_path: str):
    chunks = load_chunks_from_json(file_path)
    if not chunks:
        print("No chunks found.")
        return

    index = get_pinecone_index()
    print(f"Loaded {len(chunks)} chunks. Generating embeddings...")
    
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)

    vectors = []
    for i, c in enumerate(chunks):
        vectors.append({
            "id": str(c.get("id", i)),
            "values": embeddings[i],
            "metadata": {
                "content": c["content"],
                "source": c.get("source", "unknown"),
                "page": c.get("page", 1)
            }
        })

    # Batch upsert
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        index.upsert(vectors=batch)
        print(f"Upserted batch {i} to {i+len(batch)}")

if __name__ == "__main__":
    # Assuming run from project root
    data_path = os.path.join("app", "data", "chunks.json")
    ingest_data(data_path)
