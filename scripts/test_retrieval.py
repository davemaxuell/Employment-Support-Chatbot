from app.rag.pinecone_retriever import retrieve_chunks

def test_retrieval():
    query = "What is Enterprise AI?"
    print(f"Testing retrieval for query: '{query}'")
    
    chunks = retrieve_chunks(query, top_k=3)
    
    print(f"Retrieved {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f"[{i}] Score: {c['score']:.4f}")
        print(f"    Content: {c['content']}")
        print("-" * 40)

if __name__ == "__main__":
    test_retrieval()
