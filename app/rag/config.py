# config.py
import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "pcsk_4CYkvR_LR8PYrfe3jtAUCzDry2JKLXgAKNZTzrKCgcnaynMpXRxKGi8iuWxdSWvy7CQkHj")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "bufs-rag")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
TOP_K = int(os.getenv("TOP_K", "3"))
THINKING_MODEL_NAME = "exaone-deep:7.8b"
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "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")
