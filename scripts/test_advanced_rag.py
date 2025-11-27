import sys
import os
sys.path.append(os.getcwd())
from app.rag.agent_advanced import run_advanced_rag
import time

def test_advanced_rag():
    query = "What is Enterprise AI?"
    print(f"Testing Advanced RAG for query: '{query}'")
    
    start = time.time()
    stream, context = run_advanced_rag(query)
    
    print("Stream started. Consuming stream...")
    content = ""
    for token in stream:
        content += token
        
    print(f"\nTotal time: {time.time() - start:.2f}s")
    print(f"Final Answer Length: {len(content)}")
    print(f"Source: {context.get('source')}")
    print(f"Data Items: {len(context.get('data', []))}")

if __name__ == "__main__":
    test_advanced_rag()
