import streamlit as st
import os
from openai import OpenAI
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Set up API key for Cornell proxy
os.environ["OPENAI_API_KEY"] = os.environ["API_KEY"]
client = OpenAI(
    api_key=os.environ["API_KEY"],
    base_url="https://api.ai.it.cornell.edu"
)

# -------- File Helpers --------
def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif file.name.endswith(".txt"):
        return file.read().decode("utf-8")
    return ""

def split_into_chunks(text, size=1000, overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_text(text)

def docs_to_vectorstore(doc_dict):
    all_docs = []
    for name, chunks in doc_dict.items():
        for chunk in chunks:
            all_docs.append(Document(page_content=chunk, metadata={"source": name}))
    if all_docs:
        return Chroma.from_documents(
            all_docs,
            embedding=OpenAIEmbeddings(
                model="openai.text-embedding-3-large",
                openai_api_key=os.environ["API_KEY"],
                openai_api_base="https://api.ai.it.cornell.edu"
            ),
            persist_directory=None
        )
    return None

# -------- UI State Setup --------
st.set_page_config(page_title="📝 File Q&A", layout="wide")
st.title("📚 RAG-narok: Chat with Your Docs")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Ask something about the uploaded files."}]
if "docs" not in st.session_state:
    st.session_state.docs = {}
if "index" not in st.session_state:
    st.session_state.index = None
if "files_seen" not in st.session_state:
    st.session_state.files_seen = set()
if "reset" not in st.session_state:
    st.session_state.reset = False

# -------- Reset Button --------
if st.session_state.reset:
    st.session_state.docs.clear()
    st.session_state.index = None
    st.session_state.messages = [{"role": "assistant", "content": "Ask something about the uploaded files."}]
    st.session_state.files_seen.clear()
    st.session_state.reset = False
    st.rerun()

# -------- Upload and Indexing --------
uploaded = st.file_uploader("Upload .txt or .pdf files", type=["txt", "pdf"], accept_multiple_files=True)

question = st.chat_input("Ask your question here", disabled=not uploaded)

if uploaded:
    current_files = {f.name for f in uploaded}
    new = current_files - st.session_state.files_seen
    removed = st.session_state.files_seen - current_files
    needs_update = False

    for f in uploaded:
        if f.name in new:
            text = extract_text(f)
            if text.strip():
                chunks = split_into_chunks(text)
                st.session_state.docs[f.name] = chunks
                st.success(f"{f.name} loaded ({len(chunks)} chunks)")
                needs_update = True
            else:
                st.warning(f"{f.name} is empty.")
    
    for f in removed:
        if f in st.session_state.docs:
            del st.session_state.docs[f]
            needs_update = True
    
    st.session_state.files_seen = current_files

    if needs_update:
        st.session_state.index = docs_to_vectorstore(st.session_state.docs)
        if st.session_state.index:
            st.success("Search index updated.")

# -------- Show Docs --------
with st.expander("📁 Uploaded Files", expanded=False):
    if st.session_state.docs:
        for name, chunks in st.session_state.docs.items():
            st.write(f"• {name} ({len(chunks)} chunks)")
    else:
        st.write("No files processed.")

# -------- Chat History --------
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# -------- Q&A --------
if question and st.session_state.index:
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)

    try:
        results = st.session_state.index.similarity_search(question, k=5)
        context = "\n\n---\n\n".join(d.page_content for d in results)
        system_prompt = (
            "You're a helpful assistant. Only use the context below to answer.\n"
            "Say you don't know if the context doesn't help.\n\n"
            f"Context:\n{context}"
        )

        with st.chat_message("assistant"):
            stream = client.chat.completions.create(
                model="openai.gpt-4o",
                messages=[{"role": "system", "content": system_prompt}] + st.session_state.messages,
                stream=True
            )
            reply = ""
            box = st.empty()
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    reply += chunk.choices[0].delta.content
                    box.write(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})

        with st.expander("🔍 Sources", expanded=False):
            for i, d in enumerate(results, 1):
                src = d.metadata.get("source", "unknown")
                st.markdown(f"**{i}. {src}**")
                st.text_area("Chunk", d.page_content, height=100, key=f"{i}_{src}")
    except Exception as e:
        st.error(f"Error: {e}")

elif question and not st.session_state.index:
    st.warning("Please wait for documents to process.")

# -------- Clear Button --------
if st.session_state.docs or uploaded:
    if st.button("Thanos Snap (Reset) 🫰"):
        st.session_state["clear_triggered"] = True
        st.rerun()

