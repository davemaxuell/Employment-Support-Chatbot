import sys
import os
sys.path.append(os.getcwd())
from app.rag.agent_advanced import run_advanced_rag
import time

def test_thinking_model():
    query = "What is Enterprise AI?"
    print(f"\n--- Testing Query: '{query}' with Thinking Model ---")
    
    start = time.time()
    # Enable thinking model
    stream, context = run_advanced_rag(query, use_thinking_model=True)
    
    thoughts = context.get("thoughts", "")
    print(f"Thoughts generated: {len(thoughts)} chars")
    
    if thoughts:
        print("✅ SUCCESS: Thoughts generated.")
        print(f"Snippet: {thoughts[:200]}...")
    else:
        print("❌ FAILURE: No thoughts generated.")

    print("Stream started. Consuming stream...")
    content = ""
    for token in stream:
        content += token
        
    print(f"\nTotal time: {time.time() - start:.2f}s")
    print(f"Final Answer Length: {len(content)}")

if __name__ == "__main__":
    test_thinking_model()
