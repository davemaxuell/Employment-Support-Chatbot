import sys
import os

# Add the parent directory to sys.path to import app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.cv_agent import (
    analyze_cv_summary,
    analyze_cv_details,
    calculate_job_fit,
    expand_job_description,
    validate_and_repair_format,
)
from app.ollama_client import MODEL_STANDARD

def verify_output_format():
    print("Starting CV Analysis Verification...")
    
    dummy_cv = """
    이름: 홍길동
    기술: Python, Machine Learning, Data Analysis
    경력: 
    - AI 스타트업 (2020-2023): 추천 시스템 개발
    - 데이터 분석가 (2018-2020): 마케팅 데이터 분석
    학력: 컴퓨터공학 학사
    """
    
    dummy_job = """
    직무: AI 엔지니어
    요구사항:
    - Python 능숙자
    - 머신러닝/딥러닝 모델 개발 경험
    - AWS 클라우드 경험 우대
    """
    
    print("Calling current CV analysis workflow...")
    expanded_job = expand_job_description(dummy_job)
    fit_score, cv_summary, jd_summary = calculate_job_fit(dummy_cv, expanded_job)

    summary_xml = ""
    for chunk in analyze_cv_summary(
        dummy_cv,
        expanded_job,
        fit_score,
        cv_summary,
        jd_summary,
        model_name=MODEL_STANDARD,
    ):
        summary_xml += chunk

    details_output = ""
    for chunk in analyze_cv_details(dummy_cv, expanded_job, summary_xml, model_name=MODEL_STANDARD):
        details_output += chunk

    full_response = summary_xml + "\n\n" + validate_and_repair_format(details_output)
        
    print("\n--- Full Response Received ---")
    print(full_response)
    print("------------------------------\n")

    # Clean the response (simulate frontend logic)
    import re
    # Remove <thought>...</thought> blocks
    cleaned_response = re.sub(r'<(thought|thinking)>[\s\S]*?(<\/(thought|thinking)>|$)', '', full_response).strip()
    
    print("\n--- Cleaned Response ---")
    print(cleaned_response)
    print("------------------------\n")
    
    # Verification Checks on CLEANED response
    all_passed = True
    checks = {
        "Starts with <summary>": cleaned_response.startswith("<summary>"),
        "Has <fit> tag": "<fit>" in cleaned_response,
        "Has <skills> tag": "<skills>" in cleaned_response,
        "Has <missing> tag": "<missing>" in cleaned_response,
        "Has <improvement> tag": "<improvement>" in cleaned_response,
        "Has numbered header 1": "### 1. 강점 분석" in cleaned_response,
        "Has numbered header 2": "### 2. 약점 및 보완점" in cleaned_response,
        "Has numbered header 3": "### 3. 수정 제안" in cleaned_response,
        "Has numbered header 4": "### 4. 면접 예상 질문" in cleaned_response,
        "Has numbered header 5": "### 5. 종합 평가" in cleaned_response,
        "No <analysis> tag": "<analysis>" not in cleaned_response,
        "No <answer> tag": "<answer>" not in cleaned_response,
        # We don't check for No <thought> tag here because we just removed it.
        # Instead we check if the cleaning worked effectively
        "Cleaning worked": "<thought>" not in cleaned_response,
    }
    
    with open("verification_result.txt", "w", encoding="utf-8") as f:
        f.write("Verification Results:\n")
        for check, passed in checks.items():
            status = "PASS" if passed else "FAIL"
            f.write(f"[{status}] {check}\n")
            if not passed:
                all_passed = False
                
        if all_passed:
            f.write("\nSUCCESS: All format checks passed!\n")
        else:
            f.write("\nFAILURE: Some format checks failed.\n")
        
        f.write("\n--- Full Response ---\n")
        f.write(full_response)

if __name__ == "__main__":
    verify_output_format()
