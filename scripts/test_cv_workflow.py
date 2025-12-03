import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    print("numpy imported successfully")
except ImportError as e:
    print(f"Error importing numpy: {e}")

try:
    from sklearn.metrics.pairwise import cosine_similarity
    print("sklearn imported successfully")
except ImportError as e:
    print(f"Error importing sklearn: {e}")

try:
    from app.cv_agent import expand_job_description, calculate_job_fit
    print("cv_agent imported successfully")
except ImportError as e:
    print(f"Error importing cv_agent: {e}")
    sys.exit(1)

def test_workflow():
    print("\n--- Testing Workflow ---")
    
    # Test 1: Expand JD
    short_jd = "Python Developer"
    print(f"\nTesting Expansion for: '{short_jd}'")
    try:
        expanded = expand_job_description(short_jd)
        print(f"Expansion Result (first 100 chars): {expanded[:100]}...")
    except Exception as e:
        print(f"Error in expand_job_description: {e}")

    # Test 2: Calculate Fit
    cv_text = "Experienced Python Developer with 5 years of experience in Django and FastAPI."
    jd_text = "We are looking for a Python Developer with Django skills."
    print(f"\nTesting Fit Calculation...")
    try:
        score = calculate_job_fit(cv_text, jd_text)
        print(f"Fit Score: {score}")
    except Exception as e:
        print(f"Error in calculate_job_fit: {e}")

if __name__ == "__main__":
    test_workflow()
