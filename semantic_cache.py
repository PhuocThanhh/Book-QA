import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

CACHE_DB_PATH = "semantic_cache_db"
COLLECTION_NAME = "qa_cache"
SIMILARITY_THRESHOLD = 0.85

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path=CACHE_DB_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)


def save_cache(file_name: str, question: str, answer: str, chunks: list):
    embedding = embeddings.embed_query(question)

    doc_id = f"{file_name}_{hash(question)}" #mỗi file có cache riêng

    collection.add(
        documents=[
            "\n\n".join(chunks)   #  LƯU CHUNKS DƯỚI DẠNG DOCUMENT
        ],
        embeddings=[embedding], #vector câu hỏi
        metadatas=[{
            "file": file_name, #lọc theo file
            "answer": answer
        }],
        ids=[doc_id]
    )


def get_cached_answer(file_name: str, question: str):
    embedding = embeddings.embed_query(question)

    results = collection.query(
        query_embeddings=[embedding],
        n_results=1,
        where={"file": file_name},
        include=["documents", "metadatas", "distances"]
    )

    if not results["metadatas"][0]:
        return None

    distance = results["distances"][0][0]
    similarity = 1 - distance

    if similarity >= SIMILARITY_THRESHOLD:
        meta = results["metadatas"][0][0]
        context = results["documents"][0][0]

        return {
            "answer": meta["answer"],
            "chunks": context.split("\n\n"),
            "similarity": similarity
        }

    return None
