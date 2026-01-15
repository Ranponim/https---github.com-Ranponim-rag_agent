# 2단계: Naive RAG (지식 검색 기초)

이 문서는 `02_naive_rag.py` 코드에 대한 설명입니다. 외부 지식(문서)을 검색하여 LLM이 학습하지 않은 내용에도 답변할 수 있게 만드는 **RAG(Retrieval-Augmented Generation)** 의 기초를 다룹니다.

## 🎯 학습 목표
- **Vector Store**: 텍스트를 숫자로 변환하여 저장하는 원리 (ChromaDB)
- **Retrieval**: 질문과 가장 유사한 문서를 찾아오는 과정
- **Context**: 검색된 정보를 프롬프트에 넣어 LLM에게 전달하는 법

## 🔑 주요 개념 및 기술

### 1. Indexing (색인 과정)
```python
loader = WebBaseLoader(...)
docs = loader.load()
splits = text_splitter.split_documents(docs)
vectorstore = Chroma.from_documents(...)
```
- **Load**: 웹페이지나 파일에서 텍스트를 가져옵니다.
- **Split**: 긴 문서를 작은 단위(Chunk)로 쪼갭니다. 너무 길면 LLM이 읽기 힘들고 검색 정확도가 떨어집니다.
- **Embed & Store**: 텍스트를 벡터(숫자 배열)로 변환하여 ChromaDB에 저장합니다. 여기서 `OllamaEmbeddings`를 사용합니다.

### 2. Retrieval (검색 노드)
```python
def retrieve(state: State):
    last_message = state["messages"][-1].content
    documents = retriever.invoke(last_message)
    return {"context": [doc.page_content for doc in documents]}
```
- 사용자의 질문을 Query로 사용하여 DB에서 가장 관련성 높은 텍스트 조각들을 찾아옵니다.
- 찾아온 내용은 `state["context"]`에 저장하여 다음 단계로 넘깁니다.

### 3. Generation (답변 생성 노드)
```python
prompt = f"""문맥: {context_text}
질문: {state['messages'][-1].content}"""
```
- 검색된 `context`를 프롬프트에 직접 포함시킵니다.
- 이를 통해 LLM은 내장된 지식이 아니라, **우리가 제공한 문맥**을 근거로 답변하게 됩니다. (Hallucination 감소 효과)

## 💡 실행 흐름
1. **Retrieve**: 질문과 관련된 문서 조각들을 찾음.
2. **Generate**: 찾은 문서와 질문을 합쳐서 LLM에게 전달.
3. **End**: 최종 답변 반환.

---
[README로 돌아가기](../README.md)
