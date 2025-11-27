import sys
import os
sys.path.append(os.getcwd())
from app.rag.agent_advanced import run_advanced_rag
import time

def test_query(query, expected_type):
    print(f"\n--- Testing Query: '{query}' (Expected: {expected_type}) ---")
    start = time.time()
    stream, context = run_advanced_rag(query)
    
    source = context.get("source")
    data = context.get("data", [])
    print(f"Source: {source}, Items: {len(data)}")

    if expected_type == "SEARCH" and source == "search":
        print("✅ SUCCESS: Search Agent triggered.")
    elif expected_type == "RAG" and source == "rag":
        print(f"✅ SUCCESS: RAG triggered.")
    else:
        print(f"❌ FAILURE: Expected {expected_type} but got {source}.")

    print("Response snippet:")
    response = ""
    for token in stream:
        response += token
        # print(token, end="", flush=True)
    print(response[:200] + "..." if len(response) > 200 else response)
    print(f"\nTime: {time.time() - start:.2f}s")

if __name__ == "__main__":
    # 1. Test Search Fallback (Unknown topic)
    test_query("What is the latest iPhone model released in 2024?", "SEARCH")

    # 2. Test RAG (Known topic)
    test_query("What is Enterprise AI?", "RAG")
