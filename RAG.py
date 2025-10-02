# rag_app_final.py
import streamlit as st
import ollama
import io
import numpy as np
import faiss
import pdfplumber
from sentence_transformers import SentenceTransformer
from pdf2image import convert_from_bytes
import pytesseract

# -----------------------------
# 🔹 Helper: Extract text from PDF with OCR fallback
# -----------------------------
def extract_text_from_pdf(file_bytes):
    text_chunks = []

    # 1️⃣ Try pdfplumber first
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text and text.strip():
                    text_chunks.append(text.strip())
    except Exception as e:
        st.warning(f"Failed to read PDF with pdfplumber: {e}")

    # 2️⃣ Fallback to OCR if pdfplumber fails
    if not text_chunks:
        try:
            images = convert_from_bytes(file_bytes)
            for img in images:
                ocr_text = pytesseract.image_to_string(img)
                if ocr_text.strip():
                    text_chunks.append(ocr_text.strip())
        except Exception as e:
            st.warning(f"OCR failed: {e}")

    return text_chunks

# -----------------------------
# 🔹 Chunking helper
# -----------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# -----------------------------
# 🔹 Streamlit UI
# -----------------------------
st.set_page_config(page_title="RAG Chat with Ollama", layout="wide")
st.title("📄 RAG Chat with Ollama LLaMA")

# 1️⃣ Upload files (PDF or TXT)
uploaded_files = st.file_uploader(
    "Upload PDF(s) or TXT(s)", 
    type=["pdf", "txt"], 
    accept_multiple_files=True
)

docs = []

if uploaded_files:
    for file in uploaded_files:
        try:
            file_bytes = file.read()
            if file.type == "application/pdf":
                extracted_texts = extract_text_from_pdf(file_bytes)
            else:  # txt file
                extracted_texts = [file_bytes.decode("utf-8")]

            for text in extracted_texts:
                chunks = chunk_text(text)
                docs.extend(chunks)

        except Exception as e:
            st.warning(f"Skipping {file.name}: {e}")

if docs:
    st.success(f"✅ Loaded {len(docs)} text chunks from {len(uploaded_files)} file(s)")

    # 2️⃣ Load embedding model
    with st.spinner("⏳ Loading embedding model..."):
        embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # 3️⃣ Convert docs to embeddings
    with st.spinner("⏳ Generating embeddings..."):
        doc_embeddings = embedder.encode(
            docs, 
            convert_to_numpy=True, 
            normalize_embeddings=True
        )
        doc_embeddings = np.array(doc_embeddings).astype("float32")

    # 4️⃣ Create FAISS index
    index = faiss.IndexFlatL2(doc_embeddings.shape[1])
    index.add(doc_embeddings)

    # 5️⃣ User input
    query = st.text_input("Ask a question about the documents:")

    if query:
        greetings = ["hi", "hello", "hey"]
        if query.lower() in greetings:
            st.write("Hello! How can I assist you with the documents?")
        else:
            st.write("Processing your query...")

            # 6️⃣ Query embedding
            query_vec = embedder.encode(
                [query], 
                convert_to_numpy=True, 
                normalize_embeddings=True
            )
            query_vec = np.array(query_vec).astype("float32").reshape(1, -1)

            # 7️⃣ Retrieve top 1 chunk for precise answer
            D, I = index.search(query_vec, k=1)
            retrieved = [docs[I[0][0]]]

            # 8️⃣ Build prompt for Ollama (concise, top chunk only)
            context = retrieved[0]
            prompt = f"""
Answer the question based ONLY on the context below. 
Do NOT use any outside knowledge. Give a concise answer.

Context:
{context}

Question: {query}
Answer:
"""

            # 9️⃣ Call Ollama LLaMA
            with st.spinner("🤖 Asking Ollama..."):
                response = ollama.chat(
                    model="llama3.2:latest",
                    messages=[{"role": "user", "content": prompt}]
                )

            # 🔟 Show Answer (no retrieved chunks)
            st.subheader("💡 Answer:")
            st.write(response["message"]["content"])

else:
    st.info("📁 Upload at least one valid PDF or TXT file to get started.")
