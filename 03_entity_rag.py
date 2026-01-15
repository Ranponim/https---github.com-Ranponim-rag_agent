# 3. Entity RAG (핵심 용어 추출을 통한 검색 강화)
# 이 코드는 질문에서 주요 명사(Entity)를 뽑아내어, 검색 품질을 한 단계 올리는 방법을 보여줍니다.

import bs4
from typing import Annotated, List
from typing_extensions import TypedDict
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.pydantic_v1 import BaseModel, Field

# 1. 문서 로드 및 벡터 스토어 준비 (Naive RAG와 동일)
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
    collection_name="entity-rag-chroma"
)
retriever = vectorstore.as_retriever()

# 2. 추출할 Entity 구조 정의
class Entities(BaseModel):
    """질문에서 추출할 핵심 용어들의 리스트입니다."""
    important_terms: List[str] = Field(description="질문에서 검색의 단서가 될만한 주요 명사나 개념들")

# 3. State 정의
class State(TypedDict):
    messages: Annotated[list, add_messages]
    entities: List[str]  # 추출된 핵심 용어를 저장할 공간
    context: List[str]

# 4. LLM 설정 (구조화된 출력을 위해 설정)
llm = ChatOllama(model="llama3")
# 참고: 로컬 모델에서 with_structured_output이 불안정할 수 있으므로, 
# 여기서는 심플하게 프롬프트로 제어하는 방식을 사용합니다.

# 5. 노드 함수 정의
def extract_entities(state: State):
    """사용자의 질문에서 검색에 핵심이 되는 단어를 뽑아냅니다."""
    last_query = state["messages"][-1].content
    prompt = f"""사용자의 질문에서 검색 엔진에 입력할 만한 핵심 단어(명사)만 콤마(,)로 구분해서 추출해주세요.
질문: {last_query}
형식 예시: 단어1, 단어2, 단어3"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    # 결과가 "단어1, 단어2" 형태로 온다고 가정하고 리스트로 만듭니다.
    extracted = [e.strip() for e in response.content.split(",")]
    print(f"--- 추출된 엔티티: {extracted} ---")
    return {"entities": extracted}

def retrieve(state: State):
    """추출된 엔티티들을 사용하여 문서를 검색합니다."""
    # 추출된 엔티티들을 하나로 합쳐서 검색 쿼리로 사용합니다.
    search_query = " ".join(state["entities"])
    documents = retriever.invoke(search_query)
    return {"context": [doc.page_content for doc in documents]}

def generate(state: State):
    """검색된 내용을 바탕으로 최종 답변을 작성합니다 (Naive RAG와 유사)."""
    context_text = "\n\n".join(state["context"])
    prompt = f"""제공된 문맥(Context)을 참고하여 질문에 친절하게 답변하세요.
문맥: {context_text}
질문: {state['messages'][-1].content}"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [response]}

# 6. 그래프 구성
workflow = StateGraph(State)

# 노드 등록
workflow.add_node("extract_entities", extract_entities) # 1단계: 핵심어 뽑기
workflow.add_node("retrieve", retrieve)               # 2단계: 검색하기
workflow.add_node("generate", generate)               # 3단계: 답변하기

# 시작점 및 엣지 연결
workflow.set_entry_point("extract_entities")
workflow.add_edge("extract_entities", "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# 컴파일
app = workflow.compile()

# --- 실행 테스트 ---
if __name__ == "__main__":
    inputs = {"messages": [HumanMessage(content="Self-reflection이 에이전트 성능에 미치는 영향에 대해 알려줘.")]}
    for event in app.stream(inputs):
        for node_name, value in event.items():
            print(f"현재 단계: {node_name}")
            if "messages" in value:
                print(f"답변: {value['messages'][-1].content}")
