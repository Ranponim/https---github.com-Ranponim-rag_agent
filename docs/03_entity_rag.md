# 3단계: Entity RAG (검색 품질 강화)

이 문서는 `03_entity_rag.py` 코드에 대한 설명입니다. 단순히 질문 전체를 검색 쿼리로 쓰는 것이 아니라, **핵심 키워드(Entity)를 추출**하여 검색 정확도를 높이는 기법입니다.

## 🎯 학습 목표
- **Query Pre-processing**: 검색 전에 질문을 다듬는 전처리 과정의 중요성
- **Entity Extraction**: LLM을 이용해 비정형 텍스트에서 정형 데이터(리스트) 뽑아내기

## 🔑 왜 Entity Extraction이 필요한가요?
사용자의 질문은 종종 길고 불필요한 수식어가 많습니다.
- **질문**: "혹시 LangGraph에서 에이전트가 무슨 생각을 하는지 알 수 있는 방법인 Self-reflection에 대해 좀 자세히 말해줄 수 있어?"
- **Naive 검색**: 위의 긴 문장 전체를 벡터화 → 불필요한 단어들 때문에 검색 노이즈 발생 가능.
- **Entity 검색**: `["LangGraph", "Agent", "Self-reflection"]` → 핵심 키워드만으로 명확하게 검색.

## 💻 주요 코드 로직

### 1. Entity 추출 노드
```python
def extract_entities(state: State):
    prompt = "핵심 단어(명사)만 콤마로 구분해서 추출해주세요..."
    response = llm.invoke(...)
    extracted = [e.strip() for e in response.content.split(",")]
    return {"entities": extracted}
```
- 별도의 LLM 호출을 통해 질문의 의도를 파악하고 검색어를 정제합니다.
- 복잡한 프롬프트 엔지니어링이 들어가는 시작점입니다.

### 2. 정제된 쿼리로 검색
```python
def retrieve(state: State):
    search_query = " ".join(state["entities"]) # 추출된 단어들을 조합
    documents = retriever.invoke(search_query)
```
- 원본 질문(`messages[-1]`) 대신, 추출된 `entities`를 사용하여 검색 품질을 제어합니다.

## 💡 실행 흐름
1. **Extract Entities**: 질문 분석 -> 핵심어 도출 ("LangGraph", "기억").
2. **Retrieve**: 핵심어로 문서 검색.
3. **Generate**: 검색 결과 기반 답변 생성.

---
[README로 돌아가기](../README.md)
