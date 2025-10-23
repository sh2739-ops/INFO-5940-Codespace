# 📄 RAG Chatbot: Multi‑Document Q&A with LangChain + Streamlit

This app allows you to upload multiple `.txt` and `.pdf` documents and ask questions about their content through a conversational interface.  
It uses a Retrieval-Augmented Generation (RAG) pipeline with **LangChain**, **ChromaDB**, and **OpenAI GPT‑4o** via the Cornell proxy API.

---

## 🛠️ Features

- 📂 Upload and manage multiple documents
- ✅ Supports both `.txt` and `.pdf` files
- 🔍 Automatic chunking using `RecursiveCharacterTextSplitter`
- 🧠 Embeds documents using `openai.text-embedding-3-large`
- 📡 GPT‑4o streaming response from Cornell proxy (`https://api.ai.it.cornell.edu`)
- 💬 Chat interface powered by Streamlit with full conversation memory
- 📌 Shows exact document chunks used to generate each answer
- 🔄 "Clear All" button to reset uploaded files and chat history

---

## 🚀 How to Run the App

> 💡 This is designed to run in the provided **Codespace environment** using the class template.

### 1. Clone Your Assignment Repo

Fork the class repo and switch to your `assignment1` branch in the Codespace environment.

### 2. Install Dependencies

Make sure all packages are installed by running:

```bash
pip install -r requirements.txt

Then run API_KEY="Your_API_KEY" streamlit run chat_with_pdf.py
