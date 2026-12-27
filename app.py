import time
import psutil
import os
import chromadb
import ollama
import streamlit as st
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aicte_aids"
MODEL_NAME = "qwen2.5:3b"

st.set_page_config(page_title="AICTE AI&DS Curriculum Assistant", layout="wide")

@st.cache_resource
def load_resources():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    return embedder, collection

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def answer_question(query, embedder, collection, top_k=4):
    start_time = time.time()

    # Retrieve relevant passages
    q_emb = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=top_k)

    passages = results["documents"][0]
    pages = [m["page"] for m in results["metadatas"][0]]

    context_blocks = []
    for i, (text, page) in enumerate(zip(passages, pages), 1):
        context_blocks.append(f"[Source {i} | Page {page}]\n{text}")
    context = "\n\n".join(context_blocks)

    # prompt
    prompt = f"""You are a helpful, accurate assistant answering questions strictly from the AICTE B.Tech AI & Data Science Model Curriculum.
Use ONLY the provided context below. If the answer is not in the context, say exactly: "I cannot find the answer in the provided document."
Always cite the page number(s) inline like (Page 14).

Context:
{context}

Question: {query}
Answer:"""

    # Call model
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )

    elapsed = time.time() - start_time
    answer = response["message"]["content"]
    sources = list(zip(pages, passages))
    return answer, sources, elapsed

# UI 
st.title("On-Device AICTE AI&DS Curriculum Assistant")
st.caption(f"Model: `{MODEL_NAME}` | Vector DB: ChromaDB | Embeddings: `all-MiniLM-L6-v2`")

embedder, collection = load_resources()

with st.sidebar:
    st.header("Settings & Metrics")
    top_k = st.slider("Retrieved Passages (top_k)", 2, 8, 4)
    st.metric("Python App RAM", f"{get_memory_mb():.1f} MB")
    if "last_latency" in st.session_state:
        st.metric("Last Response Time", f"{st.session_state.last_latency:.2f} s")

query = st.text_input("Ask a question about the AICTE AI&DS curriculum:")

if st.button("Ask", type="primary") and query:
    with st.spinner("Searching document and generating answer locally..."):
        answer, sources, elapsed = answer_question(query, embedder, collection, top_k=top_k)
        st.session_state.last_latency = elapsed

    st.subheader("Answer")
    st.write(answer)
    st.caption(f"Generated in **{elapsed:.2f} seconds** | App RAM: **{get_memory_mb():.1f} MB**")

    st.subheader("Sources Used")
    for idx, (page, text) in enumerate(sources, 1):
        with st.expander(f"Source {idx} — Page {page}"):
            st.write(text)