import streamlit as st
import os
import re

from utils import (
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_epub
)

from ingest import ingest_text
from agents import qa_rag
from semantic_cache import get_cached_answer, save_cache
import base64

def display_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")

    pdf_display = f"""
    <iframe
        src="data:application/pdf;base64,{base64_pdf}"
        width="100%"
        height="650px"
        type="application/pdf"
    ></iframe>
    """

    st.markdown(pdf_display, unsafe_allow_html=True)


# =====================
# Config
# =====================
st.set_page_config(
    page_title="Book QA System (RAG + Mistral 7B)",
    page_icon="📘",
    layout="wide"
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# =====================
# Helper: highlight chunks
# =====================
def highlight_chunks(full_text, chunks):
    highlighted = full_text

    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue

        escaped = re.escape(chunk)
        pattern = re.compile(escaped, re.IGNORECASE)

        highlighted = pattern.sub(
            r"<mark style='background-color:#ffe066;'>\g<0></mark>",
            highlighted
        )

    return highlighted


# =====================
# Layout: 2 columns
# =====================
left_col, right_col = st.columns(2)

# =====================
# LEFT COLUMN – Controls
# =====================
with left_col:
    st.markdown("## 📘 Book QA System")
    st.caption("RAG-based Question Answering using **Mistral 7B (Local, Offline)**")

    # ---------- Upload ----------
    uploaded_files = st.file_uploader(
        "📤 Upload documents",
        type=["txt", "pdf", "docx", "epub"],
        accept_multiple_files=True
    )

    # ---------- Sync uploaded files with disk ----------
    uploaded_names = set()
    if uploaded_files:
        uploaded_names = {file.name for file in uploaded_files}

    disk_files = set(os.listdir(UPLOAD_DIR))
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

    # ---------- File list ----------
    st.markdown("### 📂 Uploaded Files")

    files = sorted(os.listdir(UPLOAD_DIR))

    if not files:
        st.info("No files uploaded yet.")
        selected_file = None
    else:
        selected_file = st.selectbox("Select a file", files)

    # ---------- Question ----------
    st.markdown("---")
    question = st.text_input(
        "❓ Enter your question",
        placeholder="e.g. What is artificial intelligence?"
    )


# =====================
# Load selected file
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


# =====================
# Run QA + Cache
# =====================
answer = None
chunks = []

if question and selected_file and text.strip():
    with left_col:
        with st.spinner("Processing question..."):

            # 1️⃣ CHECK SEMANTIC CACHE
            cached = get_cached_answer(selected_file, question)

            if cached:
                answer = cached["answer"]
                chunks = cached["chunks"]
                similarity = cached["similarity"]
            else:
                # 2️⃣ RUN RAG
                answer, chunks = qa_rag(question)

                # 3️⃣ SAVE CACHE
                save_cache(
                    file_name=selected_file,
                    question=question,
                    answer=answer,
                    chunks=chunks
                )

        # ---------- Display Answer ----------
        st.markdown("### 📘 Answer")
        st.success(answer)

        with st.expander("📄 Retrieved Chunks (RAG)"):
            for i, c in enumerate(chunks):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(c)


# =====================
# RIGHT COLUMN – Document Viewer + Highlight
# =====================
with right_col:
    st.markdown("## 📄 Document Content")

    if selected_file:
        file_path = os.path.join(UPLOAD_DIR, selected_file)

        # ===== PDF =====
        if selected_file.endswith(".pdf"):
            display_pdf(file_path)

            if chunks:
                with st.expander("📌 Retrieved Text (from PDF)"):
                    for i, c in enumerate(chunks):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.write(c)

        # ===== NON-PDF =====
        elif text:
            if chunks:
                highlighted_text = highlight_chunks(text, chunks)
                st.markdown(
                    f"""
                    <div style="
                        height: 650px;
                        overflow-y: scroll;
                        white-space: pre-wrap;
                        padding: 12px;
                        border: 1px solid #ddd;
                        border-radius: 6px;
                    ">
                    {highlighted_text}
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.text_area(
                    "",
                    value=text,
                    height=650,
                    disabled=True
                )
        else:
            st.info("No document selected.")
