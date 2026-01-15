# 4단계: Advanced RAG (Self-Reflection & Loop)

이 문서는 `04_advanced_rag.py` 코드에 대한 설명입니다. LangGraph의 꽃이라고 할 수 있는 **순환(Cycle)** 과 **조건부 로직(Conditional Logic)** 을 활용하여, 스스로 품질을 검증하고 교정하는 고급 패턴입니다.

## 🎯 학습 목표
- **Conditional Edge**: 상태에 따라 흐름을 동적으로 바꾸기 (분기 처리)
- **Cycle (Loop)**: 만족스러운 결과가 나올 때까지 이전 단계로 되돌아가기
- **Self-Correction**: 평가자(Grader) 모델을 두어 검색 품질 판단하기

## 🔑 주요 아키텍처 (Corrective RAG 아이디어 차용)

이 구조는 **"검색된 문서가 질문에 답하기에 충분한가?"** 를 AI가 스스로 판단합니다.

### 1. 문서 평가 (Grader)
```python
def grade_documents(state: State) -> Literal["generate", "rewrite_query"]:
    ...
    if "YES" in score:
        return "generate"      # 통과! 답변 생성하러 가자
    else:
        return "rewrite_query" # 탈락! 질문 다시 써와
```
- **역할**: 검색 품질 관리자 (Gatekeeper).
- 문맥과 질문의 관련성을 평가하여 `YES/NO`를 내립니다.

### 2. 질문 재작성 (Query Example)
```python
def rewrite_query(state: State):
    # 모호한 질문을 명확한 검색용 키워드로 변경
    ...
```
- 문서가 불충분하다면, 질문이 이상했을 수 있다고 가정하고 질문을 더 검색하기 좋게 고칩니다.

### 3. 루프와 안전장치
```python
workflow.add_conditional_edges("retrieve", grade_documents, ...)
workflow.add_edge("rewrite_query", "retrieve") # 다시 검색으로!
```
- **Loop**: `Retrieve` -> `Grade` -> `Rewrite` -> `Retrieve` ...
- **Safety**: 무한 루프에 빠지지 않도록 `iteration` 카운터를 두어 일정 횟수 이상 실패하면 강제로 진행하거나 멈추는 로직이 필수입니다.

## 💡 실행 흐름
1. **Retrieve**: 일단 검색해봄.
2. **Grade**: "이 문서들 쓸만해?" 하고 물어봄.
    - **통과(YES)**: -> `Generate` (답변 생성).
    - **실패(NO)**: -> `Rewrite Query` (질문 고치기) -> 다시 **Retrieve** (재검색).
3. **Generate**: 최종 검증된 문서로 답변.

---
[README로 돌아가기](../README.md)
