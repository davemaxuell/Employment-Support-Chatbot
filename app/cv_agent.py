import os
from docling.document_converter import DocumentConverter
from .ollama_client import generate_from_ollama_stream, MODEL_STANDARD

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

def analyze_cv_vs_job(cv_text: str, job_description: str, model_name: str = MODEL_STANDARD):
    """
    Analyzes the CV against the job description using the LLM.
    Returns a stream of the analysis.
    """
    prompt = f"""
당신은 전문 커리어 코치이자 채용 담당자입니다.
다음은 지원자의 이력서(CV) 내용과 지원하려는 직무(Job Description)입니다.

[이력서 내용]:
{cv_text}

[직무 설명]:
{job_description}

[목표]:
이력서를 분석하여 해당 직무에 얼마나 적합한지 평가하고, 합격 확률을 높이기 위한 구체적인 조언을 제공하십시오.

[출력 형식]:
1. **<summary>** 섹션:
   반드시 응답의 맨 처음에 다음 XML 형식을 사용하여 4가지 핵심 요약을 작성하십시오.
   <summary>
   <fit>85%</fit>
   <skills>파이썬, 데이터 분석, 머신러닝, 커뮤니케이션</skills>
   <missing>클라우드 컴퓨팅 경험 부족, 대규모 트래픽 처리 경험 부재</missing>
   <improvement>AWS 자격증 취득 권장, 사이드 프로젝트를 통한 배포 경험 축적</improvement>
   </summary>

2. **상세 분석** (다음 마크다운 형식을 **정확히** 따르십시오. 번호를 생략하지 마십시오):

   ### 1. 강점 분석
   - (강점 1)
   - (강점 2)

   ### 2. 약점 및 보완점
   - (약점 1)
   - (약점 2)

   ### 3. 수정 제안
   1. (제안 1)
   2. (제안 2)

   ### 4. 면접 예상 질문
   1. (질문 1)
   2. (질문 2)
   3. (질문 3)

   ### 5. 종합 평가
   - (종합적인 평가 및 조언)

중요:
- **매우 중요**: 응답은 반드시 `<summary>` 태그로 시작해야 합니다. (단, 모델의 생각/추론 과정인 `<thought>` 태그가 먼저 나오는 것은 허용됩니다.)
- **매우 중요**: 상세 분석의 각 섹션 제목(### 1. 강점 분석 등)을 **절대 변경하지 마십시오**. "및 조언" 같은 단어를 추가하지 마십시오.
- **매우 중요**: 상세 분석 섹션 외에 "추가 조언", "결론" 같은 임의의 섹션을 추가하지 마십시오. 모든 내용은 위 5개 항목 안에 포함시키십시오.
- **주의**: `<fit>`, `<skills>` 등의 태그 내부에는 **오직 값만** 작성하십시오. "직무 적합도: 85%" 처럼 라벨을 포함하지 마십시오.
- **주의**: `<skills>`, `<missing>`, `<improvement>`의 내용은 **반드시 한국어**로 작성하십시오.
- **주의**: `<skills>` 내부에는 `<skill>` 같은 하위 태그를 절대 사용하지 마십시오. 쉼표(,)로 구분된 텍스트만 작성하십시오.
- **주의**: 상세 분석 섹션은 `<analysis>` 또는 `<answer>` 같은 태그로 감싸지 마십시오. 순수한 마크다운 헤더(###)로 시작하십시오.
- **주의**: 상세 분석 섹션 외에 "추가 조언" 같은 임의의 섹션을 추가하지 마십시오. 모든 조언은 위 5개 항목 안에 포함시키십시오.
"""
    return generate_from_ollama_stream(prompt, model_name=model_name)
