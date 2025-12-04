import os
from docling.document_converter import DocumentConverter
from .ollama_client import generate_from_ollama_stream, generate_from_ollama_sync, MODEL_STANDARD, MODEL_LIGHT, MODEL_DEEP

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

def generate_competency_summary(text: str, context_name: str = "텍스트") -> str:
    """
    Generates an HR-friendly competency summary from text using the light model.
    Returns a 2-3 paragraph prose summary in Korean.
    """
    print(f"DEBUG: Generating competency summary from {context_name}...")
    prompt = f"""
당신은 인사팀(HR) 전문가입니다.
다음 {context_name}을 읽고 **지원자의 핵심 역량을 HR 담당자가 이해하기 쉽도록** 요약하십시오.

[{context_name}]:
{text[:4000]}

[요약 지시사항]:
1. 6개 문단으로 작성하십시오.
2. 다음 내용을 포함하십시오:
   - 주요 기술 스택 및 숙련도
   - 관련 경험 및 성과
   - 전문 분야 및 자격
   - 협업 능력 및 소프트 스킬
3. 반드시 한국어로 작성하십시오.
4. HR 담당자가 읽고 즉시 이해할 수 있도록 명확하고 구체적으로 작성하십시오.
5. 키워드 나열이 아닌 완전한 문장으로 작성하십시오.

역량 요약:
"""
    summary = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    # Clean up the output
    summary = summary.strip()
    if summary.startswith("역량 요약:"):
        summary = summary[6:].strip()
    print(f"DEBUG: Generated competency summary: {summary[:100]}...")
    return summary

def llm_compare_competencies(cv_summary: str, jd_summary: str) -> int:
    """
    Uses LLM to directly compare CV and JD competency summaries.
    Returns a compatibility score from 0 to 100%.
    """
    print("DEBUG: Using LLM to compare competencies...")
    
    prompt = f"""
당신은 채용 전문가입니다.
다음 두 가지 역량 요약을 읽고 **지원자가 직무에 얼마나 적합한지** 평가하십시오.

[지원자 역량 요약]:
{cv_summary}

[직무 요구 역량 요약]:
{jd_summary}

[평가 지시사항]:
1. 지원자의 기술과 경험이 직무 요구사항과 얼마나 일치하는지 분석하십시오.
2. 필수 요구사항 충족도를 우선적으로 고려하십시오.
3. 우대 사항 충족도도 고려하십시오.
4. 경험의 깊이와 관련성을 평가하십시오.
5. 0%부터 100%까지의 적합도 점수를 산출하십시오.

[중요 규칙]:
- 반드시 정수 하나만 출력하십시오 (0-100).
- 다른 설명, 이유, 텍스트는 절대 포함하지 마십시오.
- 예시 출력: 85

적합도 점수:
"""
    
    result = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    
    # Parse the score
    result = result.strip()
    # Remove any potential prefixes
    if result.startswith("적합도 점수:"):
        result = result[7:].strip()
    
    # Extract only digits
    import re
    match = re.search(r'\d+', result)
    if match:
        score = int(match.group())
        # Ensure it's within 0-100 range
        score = max(0, min(100, score))
    else:
        print(f"WARNING: Could not parse score from LLM output: {result}")
        score = 50  # Default fallback
    
    print(f"DEBUG: LLM Compatibility Score: {score}%")
    return score


def calculate_job_fit(cv_text: str, jd_text: str) -> tuple[int, str, str]:
    """
    Calculates compatibility between CV and JD using LLM-based comparison.
    Returns a tuple of (fit_score, cv_summary, jd_summary).
    """
    print("DEBUG: Calculating LLM-Based Job Fit...")
    
    # Generate competency summaries from CV and JD
    cv_summary = generate_competency_summary(cv_text, "지원자 역량")
    jd_summary = generate_competency_summary(jd_text, "요구 역량")
    
    print(f"DEBUG: CV Summary: {cv_summary[:100]}...")
    print(f"DEBUG: JD Summary: {jd_summary[:100]}...")
    
    # Use LLM to compare and score
    fit_score = llm_compare_competencies(cv_summary, jd_summary)
    
    print(f"DEBUG: Calculated Fit Score: {fit_score}%")
    return fit_score, cv_summary, jd_summary


def llm_extract_cv_skills(competency_summary: str, model_name: str = MODEL_LIGHT) -> str:
    """
    LLM Call 1: Extract main skills from competency summary.
    Returns comma-separated skills in Korean.
    """
    prompt = f"""
다음은 지원자의 역량 요약입니다:

{competency_summary}

위 역량 요약을 바탕으로 지원자가 갖춘 핵심 기술만 나열하십시오.

[중요 규칙]:
1. 반드시 한국어로 작성하십시오.
2. 쉼표(,)로 구분하여 나열하십시오.
3. 다른 설명 없이 기술 목록만 출력하십시오.
4. 역량 요약에 명시된 기술만 포함하십시오.

출력 형식 예시:
Python, Django, Docker, NLP, 프로젝트 관리

핵심 기술:
"""
    return generate_from_ollama_sync(prompt, model_name=model_name).strip()

def llm_identify_missing_skills(fit_score: int, cv_summary: str, jd_summary: str, model_name: str = MODEL_DEEP) -> str:
    """
    LLM Call 2: Identify skills missing from CV compared to JD that explain the fit score.
    Returns comma-separated missing skills in Korean, or '없음' if none.
    """
    prompt = f"""
당신은 채용 전문가입니다.
다음 두 역량 요약을 비교한 결과 적합도가 {fit_score}%로 평가되었습니다.

[지원자 역량 요약]:
{cv_summary}

[직무 요구 역량 요약]:
{jd_summary}

[적합도 점수]: {fit_score}%

**적합도가 {fit_score}%인 이유를 설명하는 부족한 기술이나 역량**을 찾아 나열하십시오.

[중요 규칙]:
1. 반드시 한국어로 작성하십시오.
2. 쉼표(,)로 구분하여 나열하십시오.
3. **오직 부족한 기술 목록만** 출력하십시오.
4. 직무 요구사항에는 있지만 지원자 역량에는 없는 것만 포함하십시오.
5. 만약 부족한 기술이 없다면 (예: 95%+ 적합도) "없음"이라고 출력하십시오.
6. 다른 설명, 제안, 추가 정보는 절대 포함하지 마십시오.

출력 형식 예시:
머신러닝 알고리즘, 데이터 분석, 영어 능력

또는

없음

부족한 기술:
"""
    return generate_from_ollama_sync(prompt, model_name=model_name).strip()

def llm_suggest_improvements(missing_skills: str, model_name: str = MODEL_STANDARD) -> str:
    """
    LLM Call 3: Suggest specific improvements to address missing skills.
    Returns improvement suggestions as bullet points in Korean.
    """
    # Handle case when no skills are missing
    if missing_skills.strip() in ["없음", "None", "none", ""]:
        return "지원자는 직무 요구사항을 매우 잘 충족하고 있습니다. 현재의 역량을 유지하며 지속적으로 발전시키는 것을 권장합니다."
    
    prompt = f"""
지원자는 다음 기술이나 역량이 부족합니다:
{missing_skills}

위 부족한 역량을 채우기 위한 **간결한** 개선 방안을 제시하십시오.

[중요 규칙]:
1. 반드시 한국어로 작성하십시오.
2. 단순 불렛 포인트(-) 형식만 사용하십시오.
3. **굵은 글씨(**)나 중첩 구조를 절대 사용하지 마십시오.**
4. 각 항목은 **1-2문장**으로 간결하게 작성하십시오.
5. **최대 3-4개 항목**만 작성하십시오.
6. 구체적인 학습 방법을 포함하되 간결하게 작성하십시오.

출력 형식 예시:
- Kubernetes 학습을 위해 공식 문서와 온라인 강의를 수강하고, 개인 프로젝트에 적용해보세요.
- Redis 캐싱을 토이 프로젝트에 추가하여 실습 경험을 쌓으세요.
- 기술 문서를 영어로 읽고 작성하는 연습을 통해 영어 능력을 향상시키세요.

개선 방안:
"""
    return generate_from_ollama_sync(prompt, model_name=model_name).strip()

def plan_improvement_searches(improvement_suggestions: str, missing_skills: str) -> list[str]:
    """
    Plans web searches to find learning resources for improvement suggestions.
    Returns a list of search queries (1-3 queries max).
    """
    # Handle case when no improvements needed
    if "없음" in improvement_suggestions or "매우 잘 충족" in improvement_suggestions:
        return []
    
    prompt = f"""
다음은 지원자에게 제안된 개선 사항입니다:

{improvement_suggestions}

부족한 기술:
{missing_skills}

위 개선 사항을 바탕으로 **구체적인 학습 자료를 찾기 위한 검색 쿼리** 1-3개를 생성하십시오.

[검색 쿼리 생성 규칙]:
1. 한국어로 검색 쿼리를 작성하십시오.
2. 온라인 강의, 튜토리얼, 공식 문서 등을 찾을 수 있도록 구체적으로 작성하십시오.
3. 각 쿼리는 한 줄로 작성하십시오.
4. 최대 3개의 쿼리만 생성하십시오.
5. 다른 설명 없이 쿼리만 출력하십시오.

출력 형식 예시:
Kubernetes 초보자 강의 추천
Redis 캐싱 튜토리얼 한국어
Python 백엔드 개발 온라인 강의

검색 쿼리:
"""
    
    result = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    
    # Parse queries (one per line)
    queries = [q.strip() for q in result.strip().split('\n') if q.strip()]
    # Remove any potential prefix
    queries = [q.replace("검색 쿼리:", "").strip() for q in queries]
    # Filter out empty or very short queries
    queries = [q for q in queries if len(q) > 3]
    # Limit to 3 queries
    queries = queries[:3]
    
    print(f"DEBUG: Planned {len(queries)} search queries: {queries}")
    return queries

def search_for_improvements(search_queries: list[str]) -> str:
    """
    Executes web searches for improvement resources.
    Returns formatted search results as markdown.
    """
    if not search_queries:
        return ""
    
    from .rag.agent_search import run_search_agent
    
    all_results = []
    
    for query in search_queries:
        print(f"DEBUG: Searching for: {query}")
        try:
            stream_gen, context = run_search_agent(query, history="", use_thinking_model=False)
            
            # Consume the stream (we don't need the synthesized answer, just the raw results)
            for _ in stream_gen:
                pass  # Consume stream
            
            results = context.get("results", [])
            if results:
                all_results.append({
                    "query": query,
                    "results": results[:2]  # Top 2 results per query
                })
        except Exception as e:
            print(f"WARNING: Search failed for '{query}': {e}")
            continue
    
    # Format results as markdown
    if not all_results:
        return ""
    
    formatted = "### 📚 추천 학습 자료\n\n"
    
    for item in all_results:
        formatted += f"**{item['query']}**\n"
        for res in item['results']:
            title = res.get('title', 'No Title')
            url = res.get('href', '#')
            snippet = res.get('body', '')[:150]
            if snippet:
                snippet += "..."
            formatted += f"- [{title}]({url})\n"
            if snippet:
                formatted += f"  {snippet}\n"
        formatted += "\n"
    
    return formatted


def analyze_cv_summary(cv_text: str, job_description: str, fit_score: int, cv_summary: str, jd_summary: str, model_name: str = MODEL_STANDARD):
    """
    Generate XML summary using 3 LLM calls + web search for resources.
    Uses the competency summary already generated from calculate_job_fit.
    Each call focuses on one specific task for better accuracy.
    """
    # cv_summary is already the competency summary from generate_competency_summary()
    # No need to call summarize_cv() again
    
    print("DEBUG: Calling LLM 1 - Extracting CV skills from competency summary...")
    skills = llm_extract_cv_skills(cv_summary, model_name)
    
    print("DEBUG: Calling LLM 2 - Identifying missing skills that explain fit score...")
    missing = llm_identify_missing_skills(fit_score, cv_summary, jd_summary, model_name)
    
    print("DEBUG: Calling LLM 3 - Suggesting improvements...")
    improvement = llm_suggest_improvements(missing, model_name)
    
   # NEW: Search for learning resources
    print("DEBUG: Planning searches for improvement resources...")
    search_queries = plan_improvement_searches(improvement, missing)
    
    print("DEBUG: Searching for learning resources...")
    search_results = search_for_improvements(search_queries)
    
    # Manually construct XML (now includes search results)
    summary_xml = f"""<summary>
<fit>{fit_score}%</fit>
<skills>{skills}</skills>
<missing>{missing}</missing>
<improvement>{improvement}</improvement>
<resources>{search_results}</resources>
</summary>"""
    
    print(f"DEBUG: Summary XML constructed with {len(search_queries)} search results")
    
    # Return as a generator for compatibility with streaming interface
    yield summary_xml

def analyze_cv_details(cv_text: str, job_description: str, summary_xml: str, model_name: str = MODEL_STANDARD):
    """
    Phase 2: Generate detailed markdown analysis using the summary as context.
    Now includes learning resources from web search.
    All outputs must be in Korean.
    Uses exaone3.5:7.8b (standard) model by default.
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
2. **<resources> 태그에 있는 학습 자료 링크를 반드시 '3. 수정 제안' 섹션에 포함**하십시오.
3. 요약 결과와 상충되는 내용을 작성하지 마십시오.
4. **모든 출력은 반드시 한국어로 작성**하십시오.
5. **각 섹션은 반드시 불렛 포인트(-)만 사용**하십시오. 번호 매기기(1., 2.)를 사용하지 마십시오.
6. 각 섹션 제목을 변경하지 마십시오.
7. 각 섹션 사이에는 빈 줄을 두십시오.
8. **굵은 글씨(**)나 추가 구조를 사용하지 마십시오.**
9. 학습 자료 링크를 자연스럽게 제안에 통합하십시오.

[출력 형식]:
다음 형식을 정확히 따르십시오:

### 1. 강점 분석
- (강점 1: 한 줄로 설명)
- (강점 2: 한 줄로 설명)
- (강점 3: 한 줄로 설명)

### 2. 약점 및 보완점
- (약점 1: 한 줄로 설명 및 간단한 조언)
- (약점 2: 한 줄로 설명 및 간단한 조언)
- (약점 3: 한 줄로 설명 및 간단한 조언)

### 3. 수정 제안
- (제안 1: 구체적이고 실행 가능한 조언 + 학습 자료 링크)
- (제안 2: 구체적이고 실행 가능한 조언 + 학습 자료 링크)
- (제안 3: 구체적이고 실행 가능한 조언 + 학습 자료 링크)

### 4. 면접 예상 질문
- (질문 1)
- (질문 2)
- (질문 3)

### 5. 종합 평가
- (냉철하고 현실적인 종합 조언 2-3문장)

주의: 위 5개 섹션만 출력하십시오. 다른 주석, 메타 정보, 번호 매기기를 사용하지 마십시오.
"""
    return generate_from_ollama_stream(prompt, model_name=model_name)

def validate_and_repair_format(text: str) -> str:
    """
    Final quality control layer using exaone3.5:2.4b (light model).
    Validates markdown format integrity and ensures Korean language.
    Repairs broken formatting without changing content meaning.
    """
    print("DEBUG: Running quality control validation...")
    
    prompt = f"""
당신은 최종 품질 검증 담당자입니다.
다음 CV 분석 결과를 검토하고 필요한 경우에만 수정하십시오.

[검증 및 수정 사항]:
1. "주의 사항", "중요:", "참고:" 등의 메타 정보가 있다면 제거
2. 한국어가 아닌 부분이 있다면 한국어로 번역
3. 깨진 마크다운 형식이 있다면 수정
4. 내용의 의미는 절대 변경하지 마십시오

[원본 텍스트]:
{text}

[출력]:
수정이 필요하면 수정된 버전을, 문제가 없으면 원본을 그대로 출력하십시오.
메타 설명 없이 오직 텍스트만 출력하십시오.
"""
    
    validated_text = generate_from_ollama_sync(prompt, model_name=MODEL_LIGHT)
    print("DEBUG: Quality control validation complete.")
    return validated_text
