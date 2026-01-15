# 2. Naive RAG (기본적인 지식 검색형 챗봇)
# 이 코드는 base_code.py를 바탕으로, 외부 지식(문서)을 검색하여 답변하는 RAG의 가장 기초적인 단계를 보여줍니다.

import bs4
from typing import Annotated, List
from typing_extensions import TypedDict
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# 1. 문서 로드 및 벡터 스토어 준비 (외부 지식 창고 만들기)
# 예시로 LangGraph 공식 문서 일부를 가져와서 지식 베이스를 구축합니다.
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()

# 문서를 작은 단위로 쪼갭니다 (검색에 최적화된 크기)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 로컬 임베딩 모델(Ollama)을 사용하여 Chroma DB에 저장합니다.
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=OllamaEmbeddings(model="llama3"),
    collection_name="rag-chroma"
)
retriever = vectorstore.as_retriever()

# 2. State 정의
class State(TypedDict):
    # 대화 기록과 함께 검색된 문서들을 저장할 공간을 추가합니다.
    messages: Annotated[list, add_messages]
    context: List[str]  # 검색된 문서 내용을 들고 있을 주머니

# 3. LLM 설정
llm = ChatOllama(model="llama3")

# 4. 노드 함수 정의
def retrieve(state: State):
    """사용자 질문과 관련된 문서를 DB에서 찾아오는 노드입니다."""
    # 마지막 메시지(질문)를 가져옵니다.
    last_message = state["messages"][-1].content
    # 관련 문서를 검색합니다.
    documents = retriever.invoke(last_message)
    # 문서 내용만 추출하여 context에 담습니다.
    return {"context": [doc.page_content for doc in documents]}

def generate(state: State):
    """검색된 문서를 바탕으로 AI가 최종 답변을 생성하는 노드입니다."""
    # 확보한 문서 내용(context)과 대화 기록을 결합합니다.
    context_text = "\n\n".join(state["context"])
    # AI에게 줄 지침(Prompt)을 구성합니다.
    prompt = f"""당신은 질문-답변을 돕는 유능한 어시스턴트입니다. 
아래의 제공된 문맥(Context)을 사용하여 질문에 답하세요. 
답을 모른다면 모른다고 말하고, 억지로 답변을 꾸며내지 마세요.
최대한 한글로 친절하게 답변해주세요.

문맥: {context_text}

질문: {state['messages'][-1].content}
"""
    # AI에게 질문을 던집니다.
    response = llm.invoke([HumanMessage(content=prompt)])
    # 답변 메시지를 반환합니다.
    return {"messages": [response]}

# 5. 그래프 구성
workflow = StateGraph(State)

# 노드 추가
workflow.add_node("retrieve", retrieve)  # 검색 단계
workflow.add_node("generate", generate)  # 답변 생성 단계

# 흐름 연결 (Edge)
workflow.set_entry_point("retrieve")     # 시작은 검색부터!
workflow.add_edge("retrieve", "generate") # 검색이 끝나면 답변 생성으로
workflow.add_edge("generate", END)         # 답변이 끝나면 종료

# 6. 컴파일
app = workflow.compile()

# --- 실행 테스트 ---
if __name__ == "__main__":
    inputs = {"messages": [HumanMessage(content="에이전트 메모리의 종류에 대해 설명해줘.")]}
    for event in app.stream(inputs):
        for value in event.values():
            # 각 단계에서 일어나는 일을 출력합니다.
            if "messages" in value:
                print(f"Assistant: {value['messages'][-1].content}")
            else:
                print(f"Node: {list(event.keys())[0]} 실행 완료")
