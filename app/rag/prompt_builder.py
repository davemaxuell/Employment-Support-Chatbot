from typing import List, Dict

def build_rag_prompt(query: str, chunks: List[Dict]) -> str:
    if chunks:
        context_text = ""
        for i, c in enumerate(chunks, start=1):
            src = c["metadata"].get("source", "")
            page = c["metadata"].get("page", "")
            context_text += f"[{i}] (source={src}, page={page})\n{c['content']}\n\n"
    else:
        context_text = "No relevant documents found."

    prompt = f"""
당신은 한국 취업 및 유학생 비자 관련 전문 지식을 갖춘 AI 비서입니다.

제공된 [CONTEXT]만을 사용하여 사용자의 [QUESTION]에 답변하십시오.
[CONTEXT]에 정보가 부족하다면 "제공된 문서에서 관련 정보를 찾을 수 없습니다."라고 말하십시오.

절대 사실이 아닌 내용을 지어내지 마십시오(Hallucination 방지).

[CONTEXT]:
{context_text}

[QUESTION]:
{query}

[ANSWER]:
"""

    return prompt.strip()

def build_planner_prompt(query: str, history: str="") -> str:
    return f"""
당신은 한국에서 취업을 준비하는 대학 졸업생(유학생 포함)을 돕는 지능형 취업 비서입니다. 사용자의 요청을 분석하고 실행 계획을 수립하는 것이 목표입니다.

사용자 질문:
{query}

대화 기록:
{history}

질문을 분석하여 최적의 행동 방침을 결정하십시오.
1. 사용자의 의도와 질문의 언어를 파악하십시오.
2. RAG(내부 지식 베이스), 웹 검색(외부 정보), 또는 둘 다 사용할지 결정하십시오.
   - 내부 지식 베이스: 비자(D-2, D-4, D-10 구직 비자), 기숙사, 국민건강보험, 대학 정보(부산외대 등), 장학금, 취업 지원 프로그램.
   - 웹 검색: 최신 채용 공고, 기업 뉴스, 취업 박람회 일정, 최신 비자 정책 변경 사항(2025년 등), 업계 동향.
3. RAG 및 웹 검색을 위한 구체적인 쿼리를 작성하십시오.
   - 중요: 사용자가 한국어로 질문하면 웹 검색 쿼리도 반드시 한국어로 작성하여 한국어 자료를 찾으십시오.
4. 필수 정보가 누락되었는지 확인하십시오.

반드시 다음 JSON 형식으로만 출력하십시오:

{{
  "intent": {{
    "label": "string (예: job_search, visa_info, interview_prep)",
    "thinking_confidence": float (0.0 ~ 1.0)
  }},
  "routing": {{
    "use_rag": boolean,
    "use_search": boolean,
    "reason": "string (결정 이유 설명)"
  }},
  "rag": {{
    "retrieval_query": "string (벡터 DB 검색을 위한 최적화된 쿼리)"
  }},
  "web_search": {{
    "search_query": "string (검색 엔진을 위한 최적화된 쿼리)",
    "expected_sources": ["string", "string"]
  }},
  "missing_information": [
    {{
      "field": "string",
      "ask_user": "string (사용자에게 물어볼 질문)"
    }}
  ]
}}
"""

def build_synthesis_prompt(query, chunks, history=""):
    ctx = ""
    for i, c in enumerate(chunks, 1):
        ctx += f"[{i}] {c['content']}\n\n"

    return f"""
당신은 논리적인 추론 전문가입니다. 아직 사용자에게 답변하지 마십시오.

[CONTEXT]:
{ctx}

[HISTORY]:
{history}

[QUESTION]:
{query}

[TASK]:
답변을 위해 단계별로 생각하십시오.
오직 당신의 내부 추론 계획(Reasoning Plan)만 출력하십시오. 최종 답변을 출력하지 마십시오.
"""

def build_selfcheck_prompt(query, chunks, draft):
    ctx = ""
    for i, c in enumerate(chunks, 1):
        ctx += f"[{i}] {c['content']}\n\n"

    return f"""
[CONTEXT]:
{ctx}

[DRAFT ANSWER]:
{draft}

[TASK]:
1. 초안 답변([DRAFT ANSWER])을 [CONTEXT]와 비교하십시오.
2. 사실이 아닌 내용(Hallucination)이 있다면 수정하십시오.
3. 오직 수정된 최종 답변만 출력하십시오.
"""
