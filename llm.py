from llama_cpp import Llama

llm_model = Llama(
    model_path="models/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=6
)

def llm_rag(question, contexts):
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context_text}

Question:
{question}

Answer:
"""

    output = llm_model(
        prompt,
        max_tokens=256,
        temperature=0.3,
        stop=["</s>"]
    )

    return output["choices"][0]["text"].strip()
