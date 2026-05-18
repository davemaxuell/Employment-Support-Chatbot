# embedder.py
from functools import lru_cache
from typing import List
from .config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def get_embedding_model():
    print(f"DEBUG: Loading embedding model: {EMBEDDING_MODEL_NAME}")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    model.max_seq_length = 512  # Standard max length
    return model


def embed_texts(texts: List[str]) -> List[List[float]]:
    import torch

    model = get_embedding_model()
    with torch.no_grad():
        emb = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    return emb.tolist()

def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]
