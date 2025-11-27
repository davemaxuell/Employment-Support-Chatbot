from pinecone import Pinecone, ServerlessSpec
from app.rag.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_DIM

pc = Pinecone(api_key=PINECONE_API_KEY)
dim = EMBEDDING_DIM

# Check if index exists
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=dim,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )
    print(f"Index '{PINECONE_INDEX_NAME}' created.")
else:
    print(f"Index '{PINECONE_INDEX_NAME}' already exists.")