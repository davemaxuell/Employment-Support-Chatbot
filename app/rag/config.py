# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys - MUST be set via environment variables
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")  # Required: Your Pinecone API key
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "job-rag")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-large")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))  # multilingual-e5-large uses 1024 dims
TOP_K = int(os.getenv("TOP_K", "10"))  # Retrieve more results for job postings
RAG_CONFIDENCE_THRESHOLD = float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.8"))  # Trigger search if best RAG score < threshold
THINKING_MODEL_NAME = "exaone-deep:2.4b"
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")  # Required: Your Tavily API key
