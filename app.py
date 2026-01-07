import streamlit as st
import os

from utils import (
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_epub
)

from ingest import ingest_text
from agents import qa_rag

from semantic_cache import get_cached_answer, save_cache


# =====================
# Config
# =====================
st.set_page_config(
    page_title="Book QA System (RAG + Mistral 7B)",
    page_icon="📘",
    layout="centered"
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# =====================
# Title
# =====================
st.markdown("## 📘 Book Question Answering System")
st.caption("RAG-based QA using Mistral 7B (Local, Offline, Semantic Cache)")

# =====================
# File Upload
# =====================
uploaded_files = st.file_uploader(
    "📤 Upload documents",
    type=["txt", "pdf", "docx", "epub"],
    accept_multiple_files=True
)
# =====================
# Sync uploaded files with disk
# =====================

uploaded_names = set()
if uploaded_files:
    uploaded_names = {file.name for file in uploaded_files}

disk_files = set(os.listdir(UPLOAD_DIR))

# Files removed from uploader → delete from disk
files_to_delete = disk_files - uploaded_names

for filename in files_to_delete:
    file_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)

if uploaded_files:
    for file in uploaded_files:
        file_path = os.path.join(UPLOAD_DIR, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
    st.success("✅ File uploaded successfully!")

# =====================
# Uploaded File List
# =====================
st.markdown("### 📂 Uploaded Files")

files = sorted(os.listdir(UPLOAD_DIR)) #= uploads đồng bộ thời gian thực

if not files:
    st.info("No files uploaded yet.")
    selected_file = None
else:
    selected_file = st.selectbox(
        "Select a file",
        files
    )

# =====================
# Load & Ingest File
# =====================
text = ""

if selected_file:
    file_path = os.path.join(UPLOAD_DIR, selected_file)

    if selected_file.endswith(".pdf"):
        text = extract_text_from_pdf(file_path)
    elif selected_file.endswith(".docx"):
        text = extract_text_from_docx(file_path)
    elif selected_file.endswith(".epub"):
        text = extract_text_from_epub(file_path)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    if text.strip():
        ingest_text(text)

        st.markdown("#### 📄 File Content Preview")
        st.text_area(
            label="",
            value=text[:3000],
            height=200,
            disabled=True
        )

# =====================
# Question Input
# =====================
st.markdown("---")

question = st.text_input(
    "❓ Enter your question",
    placeholder="e.g. What is artificial intelligence?"
)

# =====================
# Ask Button
# =====================
if question and selected_file:
    with st.spinner("Processing question..."):

        # 1️⃣ CHECK SEMANTIC CACHE
        cached = get_cached_answer(selected_file, question)

        if cached:
            answer = cached["answer"]
            chunks = cached["chunks"]
            similarity = cached["similarity"]

            st.success(f"⚡ Loaded from semantic cache (similarity = {similarity:.2f})")

        else:
            # 2️⃣ RUN RAG PIPELINE
            answer, chunks = qa_rag(question)

            # 3️⃣ SAVE TO CACHE
            save_cache(
                file_name=selected_file,
                question=question,
                answer=answer,
                chunks=chunks
            )

        # 4️⃣ DISPLAY ANSWER
        st.markdown("### 📘 Answer")
        st.write(answer)

        # 5️⃣ DISPLAY SOURCES
        with st.expander("📄 Retrieved Chunks"):
            for i, c in enumerate(chunks):
                st.markdown(f"**Chunk {i+1}:** {c}")

