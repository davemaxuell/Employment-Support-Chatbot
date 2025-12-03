import os
from docling.document_converter import DocumentConverter
from .ollama_client import generate_from_ollama_stream, generate_from_ollama_sync, MODEL_STANDARD, MODEL_LIGHT
from .rag.embedder import embed_query
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def parse_pdf_with_docling(file_path: str) -> str:
    """
    Parses a PDF file using docling and returns the markdown content.
    """
    try:
        print(f"DEBUG: Parsing PDF {file_path} with docling...")
        converter = DocumentConverter()
        result = converter.convert(file_path)
        markdown = result.document.export_to_markdown()
        print("DEBUG: PDF parsing successful.")
        return markdown
    except Exception:
        print("Error parsing PDF with docling (details suppressed to avoid encoding errors).")
        print("Attempting fallback with pypdf...")
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            print("Fallback parsing with pypdf successful.")
            return text
        except Exception as fallback_e:
            print(f"Error parsing PDF with pypdf: {fallback_e}")
            return ""

def expand_job_description(text: str) -> str:
    """
    Expands short job descriptions (< 20 words) using the light model.
    """
    word_count = len(text.split())
    if word_count >= 20:
        return text
    
    print(f"DEBUG: JD is short ({word_count} words). Expanding...")
    prompt = f"""
다음은 채용 공고의 핵심 키워드 또는 짧은 설명입니다: "{text}"

이 내용을 바탕으로 약 300단어 분량의 상세한 직무 설명(Job Description)을 한국어로 작성하십시오.
포함해야 할 내용:
1. 주요 업무 (Responsibilities)
2. 필요 역량 (Requirements)
3. 우대 사항 (Preferred Qualifications)

중요: 출력은 반드시 한국어로만 작성하십시오.
"""
    expanded = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    print("DEBUG: JD Expansion complete.")
    return expanded

def extract_keywords(text: str, context_name: str = "텍스트") -> str:
    """
    Extracts 10-20 relevant keywords from text using the light model.
    Returns comma-separated keywords in Korean.
    """
    print(f"DEBUG: Extracting keywords from {context_name}...")
    prompt = f"""
다음 {context_name}에서 가장 중요한 핵심 키워드 10-20개를 추출하십시오.

[{context_name}]:
{text[:4000]}

[지시사항]:
1. 기술 스택, 역량, 경험, 자격 등 채용/이력서 매칭에 중요한 키워드를 선택하십시오.
2. 키워드는 반드시 한국어로 작성하십시오.
3. 쉼표(,)로 구분하여 나열하십시오.
4. 다른 설명 없이 키워드만 출력하십시오.

출력 형식 예시:
Python, Django, FastAPI, 데이터 분석, 머신러닝, AWS, Docker, Git, 팀 협업, 프로젝트 관리

키워드:
"""
    keywords = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    # Clean up the output
    keywords = keywords.strip()
    if keywords.startswith("키워드:"):
        keywords = keywords[4:].strip()
    print(f"DEBUG: Extracted keywords: {keywords[:100]}...")
    return keywords

def calculate_job_fit(cv_text: str, jd_text: str) -> tuple[int, str, str]:
    """
    Calculates cosine similarity between CV and JD keyword embeddings.
    Returns a tuple of (fit_score, cv_keywords, jd_keywords).
    """
    print("DEBUG: Calculating Keyword-Based Job Fit...")
    
    # Extract keywords from CV and JD
    cv_keywords = extract_keywords(cv_text, "이력서")
    jd_keywords = extract_keywords(jd_text, "직무 설명")
    
    print(f"DEBUG: CV Keywords: {cv_keywords[:100]}...")
    print(f"DEBUG: JD Keywords: {jd_keywords[:100]}...")
    
    # Embed keywords
    cv_emb = embed_query(cv_keywords)
    jd_emb = embed_query(jd_keywords)
    
    # Reshape for sklearn
    cv_emb = np.array(cv_emb).reshape(1, -1)
    jd_emb = np.array(jd_emb).reshape(1, -1)
    
    # Calculate similarity
    score = cosine_similarity(cv_emb, jd_emb)[0][0]
    fit_score = int(score * 100)
    print(f"DEBUG: Calculated Fit Score: {fit_score}%")
    return fit_score, cv_keywords, jd_keywords

def analyze_cv_summary(cv_text: str, job_description: str, fit_score: int, cv_keywords: str, jd_keywords: str, model_name: str = MODEL_STANDARD):
    """
    Phase 1: Analyze CV and generate XML summary.
    Strictly checks for hallucinations.
    Uses pre-calculated fit score and extracted keywords.
    All outputs must be in Korean.
    """
    prompt = f"""
당신은 냉철한 채용 담당자입니다.
다음은 지원자의 이력서와 직무 설명입니다.

[이력서(CV) 내용]:
{cv_text}

[직무 설명(JD)]:
{job_description}

[계산된 직무 적합도]: {fit_score}%

[이력서에서 추출된 키워드]: {cv_keywords}
[직무 설명에서 추출된 키워드]: {jd_keywords}

[목표]:
이력서와 직무 설명을 비교하여 다음 4가지 항목을 XML 형식으로 요약하십시오.

[매우 중요한 규칙 - 환각 방지]:
1. **<fit>** 태그: 반드시 위에서 제공된 **[계산된 직무 적합도] 값({fit_score}%)**을 그대로 적으십시오.

2. **<skills>** (갖춘 능력) 작성 시:
   - **오직 [이력서에서 추출된 키워드]를 참고**하십시오.
   - **절대로 [직무 설명에서 추출된 키워드]의 내용을 가져오지 마십시오.**
   - 이력서에 명시되지 않은 기술을 적으면 당신은 해고됩니다.

3. **<missing>** (부족한 영역) 작성 시:
   - [직무 설명에서 추출된 키워드]에는 있지만 [이력서에서 추출된 키워드]에는 없는 키워드를 적으십시오.
   - 이것이 지원자가 갖추지 못한 부분입니다.

4. **<improvement>** (개선할 점) 작성 시:
   - <missing>에서 확인된 부족한 키워드를 채우기 위해 지원자가 무엇을 해야 하는지 구체적으로 조언하십시오.
   - 예: "Python 경험 부족 -> Python 프로젝트 경험 쌓기, 관련 자격증 취득"

5. **모든 출력은 반드시 한국어로 작성**하십시오.

6. **절대로 <thought>, <thinking>, <job-fit> 등의 추가 태그를 사용하지 마십시오.**

7. **XML 구조를 정확히 지키십시오. 중복된 태그나 잘못된 닫기 태그를 사용하지 마십시오.**

[출력 형식]:
반드시 다음 XML 태그만 출력하십시오. 다른 태그나 설명은 절대 포함하지 마십시오.
<summary>
<fit>{fit_score}%</fit>
<skills>이력서에 있는 핵심 역량 (반드시 한국어, 쉼표로 구분)</skills>
<missing>직무 대비 부족한 점 (반드시 한국어)</missing>
<improvement>구체적인 개선 방안 (반드시 한국어)</improvement>
</summary>

주의: 위 형식 외의 다른 태그나 텍스트를 출력하지 마십시오.
"""
    return generate_from_ollama_stream(prompt, model_name=model_name)

def analyze_cv_details(cv_text: str, job_description: str, summary_xml: str, model_name: str = MODEL_STANDARD):
    """
    Phase 2: Generate detailed markdown analysis using the summary as context.
    All outputs must be in Korean.
    """
    prompt = f"""
당신은 전문 커리어 코치입니다.
앞서 진행된 이력서 요약 분석 결과를 바탕으로 상세한 피드백을 한국어로 작성하십시오.

[이력서(CV)]:
{cv_text}

[직무 설명(JD)]:
{job_description}

[요약 분석 결과]:
{summary_xml}

[지시사항]:
1. 위 [요약 분석 결과]의 내용을 바탕으로, 지원자에게 도움이 되는 구체적인 상세 분석 보고서를 작성하십시오.
2. 요약 결과와 상충되는 내용을 작성하지 마십시오.
3. **모든 출력은 반드시 한국어로 작성**하십시오.
4. **모든 사고(thinking) 과정도 한국어로 진행**하십시오.

[출력 형식]:
다음 마크다운 형식을 정확히 따르십시오. (XML 태그는 출력하지 마십시오)

### 1. 강점 분석
- (이력서에 기반한 강점, 한국어로 작성)

### 2. 약점 및 보완점
- (직무 대비 부족한 점, 한국어로 작성)

### 3. 수정 제안
- (구체적인 조언, 한국어로 작성)

### 4. 면접 예상 질문
- (질문 1, 한국어로 작성)
- (질문 2, 한국어로 작성)

### 5. 종합 평가
- (냉철하고 현실적인 조언, 한국어로 작성)

중요:
- 각 섹션 제목(### 1. 강점 분석 등)을 변경하지 마십시오.
- 각 섹션 사이에는 빈 줄을 두십시오.
- 모든 내용은 한국어로 작성하십시오.
"""
    return generate_from_ollama_stream(prompt, model_name=model_name)
