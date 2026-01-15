# 4. Advanced RAG (Self-Correction 및 루프 구조)
# 이 코드는 검색된 정보가 부적합할 경우, 질문을 고쳐서 다시 검색하는 '자기 교정' 루프를 보여줍니다.
# LangGraph의 상태 제어 능력을 가장 잘 보여주는 예제입니다.

import bs4
from typing import Annotated, List, Literal
from typing_extensions import TypedDict
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# 1. 문서 로드 및 벡터 스토어 준비 (이전 단계와 동일)
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("post-content", "post-title", "post-header"))),
)
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=OllamaEmbeddings(model="llama3"),
    collection_name="advanced-rag-chroma"
)
retriever = vectorstore.as_retriever()

# 2. State 정의
class State(TypedDict):
    messages: Annotated[list, add_messages]
    context: List[str]
    iteration: int  # 재시도 횟수를 추적하여 무한 루프 방지

# 3. LLM 설정
llm = ChatOllama(model="llama3")

# 4. 노드 함수 정의
def retrieve(state: State):
    """문서를 검색합니다."""
    # 만약 iteration이 없다면 0으로 초기화
    it = state.get("iteration", 0)
    last_query = state["messages"][-1].content
    print(f"--- [차수 {it}] 문서 검색 중: {last_query} ---")
    documents = retriever.invoke(last_query)
    return {"context": [doc.page_content for doc in documents], "iteration": it + 1}

def grade_documents(state: State) -> Literal["generate", "rewrite_query"]:
    """검색된 문서들이 질문과 관련 있는지 평가합니다 (Conditional Edge용)."""
    last_query = state["messages"][-1].content
    context_summary = "\n".join([c[:200] + "..." for c in state["context"]]) # 요약
    
    prompt = f"""당신은 평가관입니다. 검색된 문서들이 사용자의 질문에 답변하기에 충분한 정보를 담고 있는지 판단하세요.
질문: {last_query}
문서 요약: {context_summary}

관련성이 높다면 'YES', 낮다면 'NO'라고만 대답하세요."""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    score = response.content.strip().upper()
    
    if "YES" in score:
        print("--- 결정: 문서가 충분함 -> 답변 생성 ---")
        return "generate"
    else:
        print("--- 결정: 문서가 부족함 -> 질문 재작성 ---")
        # 단, 너무 많이 반복하면 강제로 답변 생성으로 보냄
        if state["iteration"] >= 2:
            print("--- 최대 재시도 횟수 도달. 답변 생성으로 강제 진행 ---")
            return "generate"
        return "rewrite_query"

def rewrite_query(state: State):
    """검색을 더 잘 할 수 있도록 질문을 다듬습니다."""
    last_query = state["messages"][-1].content
    prompt = f"""사용자의 질문을 웹 검색에 더 적합한 짧고 명확한 키워드 중심의 질문으로 재작성해주세요.
원래 질문: {last_query}
재작성된 질문:"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    print(f"--- 질문 재작성: {response.content} ---")
    return {"messages": [HumanMessage(content=response.content)]}

def generate(state: State):
    """최종 답변 생성."""
    context_text = "\n\n".join(state["context"])
    # 원래 질문을 찾기 위해 메시지 리스트의 첫 번째를 참조하거나 별도 저장이 필요할 수 있지만, 
    # 여기서는 단순화를 위해 현재의 마지막 메시지를 사용합니다.
    prompt = f"""문맥을 참고하여 질문에 답하세요.
문맥: {context_text}
질문: {state['messages'][-1].content}"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [response]}

# 5. 그래프 구성
workflow = StateGraph(State)

# 노드 등록
workflow.add_node("retrieve", retrieve)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate", generate)

# 경로 설정
workflow.set_entry_point("retrieve")

# 조건부 엣지: retrieve 후 결과에 따라 길을 나눔
workflow.add_conditional_edges(
    "retrieve",
    grade_documents, # 이 함수가 "generate" 혹은 "rewrite_query"를 반환함
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query"
    }
)

# 재작성 후 다시 검색으로 순환! (Loop)
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate", END)

# 컴파일
app = workflow.compile()

# --- 실행 테스트 ---
if __name__ == "__main__":
    inputs = {"messages": [HumanMessage(content="LLM 에이전트의 Reasoning 방식 중에서 ReAct에 대해 자세히 설명해줘.")], "iteration": 0}
    for event in app.stream(inputs):
        for node_name, value in event.items():
            print(f"--- 노드 {node_name} 완료 ---")
            if "messages" in value and node_name == "generate":
                print(f"최종 답변: {value['messages'][-1].content}")
