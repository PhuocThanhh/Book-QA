import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "vector_db"
COLLECTION_NAME = "book_chunks"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def ingest_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_text(text)

    client = chromadb.PersistentClient(path=DB_PATH) 
    #Tạo client kết nối tới vector database trên ổ đĩa
    #dữ liệu được lưu vĩnh viễn

    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        documents=chunks, #lưu nội dung gốc
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=[embeddings.embed_query(c) for c in chunks]
    )

    print(f"✅ Ingested {len(chunks)} chunks into ChromaDB")
