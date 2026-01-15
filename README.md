# LangGraph RAG Learning Curriculum 🦜🕸️

LangGraph를 활용하여 기초적인 에이전트부터 고도화된 RAG(Retrieval-Augmented Generation) 시스템까지 단계별로 학습할 수 있는 커리큘럼입니다.
로컬 LLM(`Ollama`)과 `ChromaDB`를 사용하여 비용 부담 없이 실습할 수 있도록 구성되었습니다.

## 📚 학습 로드맵 (Curriculum)

| 단계 | 예제 코드 | 상세 문서 | 핵심 주제 |
| :--- | :--- | :--- | :--- |
| **01** | [01_basic_agent.py](./01_basic_agent.py) | [문서 보기](./docs/01_basic_agent.md) | **기본 에이전트**: StateGraph, Tool Calling 기초 |
| **02** | [02_naive_rag.py](./02_naive_rag.py) | [문서 보기](./docs/02_naive_rag.md) | **Naive RAG**: 벡터 DB 연동, 단순 지식 검색 |
| **03** | [03_entity_rag.py](./03_entity_rag.py) | [문서 보기](./docs/03_entity_rag.md) | **Entity RAG**: 질문 분석, 키워드 추출, 검색 품질 향상 |
| **04** | [04_advanced_rag.py](./04_advanced_rag.py) | [문서 보기](./docs/04_advanced_rag.md) | **Advanced RAG**: Self-Reflection, 재검색 루프, 조건부 분기 |

---

## 🛠️ 주요 LangGraph 라이브러리 설명

코드에서 자주 등장하는 핵심 컴포넌트에 대한 빠르게 훑어보기(Cheat Sheet)입니다.

### 1. 그래프 구성 요소
- **`StateGraph`**: 에이전트의 뇌 구조(상태 머신)를 정의하는 클래스입니다. `State`(메모리)를 기반으로 작동합니다.
- **`graph.add_node(name, func)`**: 작업 단위(함수)를 그래프에 등록합니다.
- **`graph.add_edge(from, to)`**: 노드와 노드 사이의 고속도로를 놓습니다. 순서대로 실행됩니다.
- **`graph.add_conditional_edges(from, condition_func)`**: 상황에 따라 갈림길을 만듭니다. (예: 문서가 좋으면 -> 답변, 나쁘면 -> 재검색)

### 2. 상태 관리 (State)
- **`TypedDict`**: 상태(State)의 설계도입니다. 어떤 변수들을 기억할지 정의합니다.
- **`add_messages`**: 리스트에 새로운 값을 덮어쓰지 않고 **추가(Append)** 하는 "Reducer" 함수입니다. 대화 히스토리 관리에 필수입니다.

### 3. 흐름 제어
- **`START` / `END`**: 그래프의 시작점과 끝점입니다. (최신 버전에서는 `set_entry_point`로 시작점을 지정하기도 합니다.)
- **`compile()`**: 설계한 그래프를 실제로 실행 가능한 앱(`Runnable`)으로 변환합니다.

---

## 🚀 시작하기 (Getting Started)

### 1. 환경 설정
이 프로젝트는 Python 3.9+ 환경에서 실행을 권장합니다.

```bash
# 필수 라이브러리 설치
pip install langchain-chroma langchain-ollama chromadb langgraph
```

### 2. Ollama 설치 및 모델 준비
로컬 LLM 구동을 위해 [Ollama](https://ollama.com/)가 필요합니다. 설치 후 아래 명령어로 `llama3` 모델을 다운로드하세요.

```bash
ollama pull llama3
```

### 3. 예제 실행
각 파일은 독립적으로 실행 가능합니다. 터미널에서 아래와 같이 실행해보세요.

```bash
# 2단계 Naive RAG 실행 예시
python 02_naive_rag.py
```

---

## 💡 추가 학습 제안 (Next Steps)

이 커리큘럼을 마친 후 더 깊이 공부하고 싶다면 다음 주제들을 추천합니다:

1.  **LangSmith 연동**:
    *   복잡한 그래프가 어떻게 돌아가는지 시각적으로 디버깅할 수 있습니다.
    *   환경변수 설정: `export LANGCHAIN_TRACING_V2=true`
2.  **Streamlit UI 구현**:
    *   터미널이 아닌 웹브라우저 채팅창에서 에이전트와 대화해보세요.
3.  **Human-in-the-loop**:
    *   AI가 중요한 결정을 내리기 전에 사람에게 승인을 요청하는 `interrupt_before` 기능을 사용해보세요.

---
*Happy Coding with LangGraph!* 🦜🕸️
