# embedder.py
from typing import List
import torch
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-m3")
model.max_seq_length = 1024


def embed_texts(texts: List[str]) -> List[List[float]]:
    with torch.no_grad():
        emb = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    return emb.tolist()

def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]
