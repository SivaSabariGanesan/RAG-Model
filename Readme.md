# 📄 RAG Chat with Ollama LLaMA

This is a simple **RAG (Retrieval-Augmented Generation) app**.  
It can read your PDF or TXT documents and answer questions about them using an AI model.

---

## 🔹 What it does

1. You **upload PDF or TXT files**.  
2. The app **reads the documents** and breaks them into smaller pieces called **chunks**.  
3. Each chunk is converted into numbers (vectors) that the AI can understand.  
4. When you ask a question, the AI **finds the most relevant chunks**.  
5. The AI then **generates an answer** based only on your documents.  

> The AI **does not copy text**; it reads and **summarizes** to give you an answer.

---

## 🔹 Features

- Ask questions about your documents.  
- AI answers **based only on what’s in your documents**.  
- Works with **PDFs**, **scanned PDFs (OCR)**, and **TXT files**.  
- Fast search using **FAISS**.  
- Uses a **pretrained LLaMA model** for generating answers.

---

## 🔹 How it works (Simple Version)

1. **Upload document** → text is extracted.  
2. **Break text into chunks** → AI can understand each piece.  
3. **Convert text into numbers** → AI can compare your question to the document.  
4. **Find best matching chunks** → the most relevant parts of your document.  
5. **Generate answer** → AI uses only those chunks to answer you.

---

## 🔹 Tech used

- **Streamlit** – To create the web app  
- **Ollama LLaMA** – The AI model that generates answers  
- **FAISS** – Finds which chunks match your question best  
- **Sentence Transformers** – Turns text into numbers  
- **PyPDF2 / pdfplumber / pytesseract** – Reads PDF and scanned text  

---

## 🔹 How to run

1. Clone the repo:

```bash
git clone https://github.com/yourusername/rag-chat-ollama.git
pip install -r requirements.txt
sudo apt install tesseract-ocr poppler-utils
streamlit run rag.py

