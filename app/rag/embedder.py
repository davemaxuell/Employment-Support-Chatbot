# embedder.py
from typing import List
import torch
from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM

print(f"🔧 DEBUG: Loading embedding model: {EMBEDDING_MODEL_NAME}")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)
model.max_seq_length = 512  # Standard max length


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
