import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "vector_db"
COLLECTION_NAME = "book_chunks"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def retrieve(query, k=3):
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    query_embedding = embeddings.embed_query(query) #chuyển câu hỏi thành vector

    results = collection.query( #hàm so sánh vector câu hỏi với vector dữ liệu bằng Cosine Similarity
        query_embeddings=[query_embedding],
        n_results=k, #trả về k đoạn gần nghĩa nhất
        include=["documents"] 
    )

    return results["documents"][0]
