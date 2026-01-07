from retrieve import retrieve
from llm import llm_rag

def qa_rag(question):
    chunks = retrieve(question, k=3)
    answer = llm_rag(question, chunks)
    return answer, chunks
