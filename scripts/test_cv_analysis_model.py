import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ollama_client import generate_from_ollama_sync

def test_model():
    model_name = "exaone-deep:32b"
    print(f"Testing model: {model_name}...")
    try:
        response = generate_from_ollama_sync("Hello, are you working?", model_name=model_name)
        print("Response received:")
        print(response)
        print("✅ Model test successful!")
    except Exception as e:
        print(f"❌ Model test failed: {e}")

if __name__ == "__main__":
    test_model()
