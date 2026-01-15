# 1단계: Basic Agent & LangGraph 기초

이 문서는 `01_basic_agent.py` (또는 `base_code.py`) 코드에 대한 상세 설명입니다. LangGraph의 가장 기초적인 "상태(State) 기반 에이전트"를 이해하는 것이 목표입니다.

## 🎯 학습 목표
- **StateGraph**: 상태를 정의하고 흐름을 만드는 법
- **ToolNode**: LLM이 도구(함수)를 호출하게 하는 법
- **Memory**: 대화 내용을 기억하는 원리 (`add_messages`)

## 🔑 주요 코드 설명

### 1. State (메모리)
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
```
- **`TypedDict`**: 파이썬의 딕셔너리에 타입을 강제하는 역할을 합니다.
- **`messages`**: 주고받은 대화 내용을 저장하는 리스트입니다.
- **`add_messages`**: **매우 중요!** 새로운 메시지가 들어올 때 기존 리스트를 덮어쓰지 않고 *뒤에 추가(Append)* 하도록 LangGraph에게 지시하는 함수입니다.

### 2. Tool (도구)
```python
@tool
def get_weather(location: str):
    ...
```
- **`@tool` 데코레이터**: 파이썬 함수를 LLM이 인식할 수 있는 JSON 스키마로 변환해줍니다. LLM은 이 정보를 보고 "아, 내가 `get_weather`라는 함수를 쓸 수 있고, `location`이라는 인자를 줘야 하는구나"라고 이해합니다.

### 3. Graph (워크플로우)
```python
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_conditional_edges("chatbot", tools_condition)
```
- **Node (노드)**: 실제로 작업을 수행하는 함수입니다. (예: LLM에게 질문하기, 도구 실행하기)
- **Conditional Edge (조건부 엣지)**: 상황에 따라 경로를 바꿉니다.
    - LLM이 답변을 완료했으면 → `END` (종료)
    - LLM이 도구를 쓰고 싶어 하면 → `tools` 노드로 이동

## 💡 실행 흐름 (Workflow)
1. **Entry**: 사용자의 질문(`HumanMessage`)이 들어옵니다.
2. **Chatbot Node**: LLM이 대화 기록을 보고 답변을 생성하거나, 도구 호출을 결정합니다.
3. **Condition**:
    - 도구 호출이 필요하면 → **Tools Node**로 이동.
    - 필요 없으면 → **END**로 종료.
4. **Tools Node** (실행된 경우): 실제 함수(`get_weather`)를 실행하고 결과를 `ToolMessage`로 만들어 다시 State에 추가합니다. -> 그리고 다시 **Chatbot Node**로 돌아가 최종 답변을 만듭니다.

---
[README로 돌아가기](../README.md)
