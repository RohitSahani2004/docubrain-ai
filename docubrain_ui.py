import streamlit as st
import os
import time
from dotenv import load_dotenv

# ✅ .env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(
    page_title="DocuBrain | Enterprise Knowledge Search",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- PROFESSIONAL CUSTOM CSS ----------
st.markdown("""
<style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

    .db-header {margin-bottom: 1.2rem;}
    .db-title {
        font-size: 2.6rem; font-weight: 800; letter-spacing: -0.5px;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0 !important;
    }
    .db-subtitle {color: #9ca3af; font-size: 0.95rem; margin-top: 0.3rem;}
    .status-pill {
        display: inline-block; padding: 0.35rem 1rem; border-radius: 999px;
        background: rgba(34,197,94,0.12); color: #4ade80;
        border: 1px solid rgba(34,197,94,0.35);
        font-size: 0.85rem; font-weight: 600;
    }

    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.15);
        border-radius: 12px; padding: 0.9rem 1.1rem;
    }

    .source-badge {
        display: inline-block; padding: 0.25rem 0.75rem; margin: 0.15rem 0.2rem 0.15rem 0;
        border-radius: 6px; background: rgba(56,189,248,0.12);
        color: #38bdf8; border: 1px solid rgba(56,189,248,0.3);
        font-size: 0.8rem; font-weight: 600;
    }

    .db-footer {
        margin-top: 3rem; padding-top: 1rem;
        border-top: 1px solid rgba(128,128,128,0.15);
        color: #6b7280; font-size: 0.8rem; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ---------- 1. LOAD AI ENGINE (In-Memory = 100% Reliable) ----------
@st.cache_resource
def load_docubrain():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    docs_dir = os.path.join(BASE_DIR, "company_docs")
    if not os.path.exists(docs_dir):
        docs_dir = os.path.join(BASE_DIR, "..", "company_docs")

    if not os.path.exists(docs_dir):
        st.error("⚠️ company_docs folder nahi mila!")
        st.stop()

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = []
    doc_files = []
    for fname in sorted(os.listdir(docs_dir)):
        if fname.endswith(".txt"):
            doc_files.append(fname)
            with open(os.path.join(docs_dir, fname), "r", encoding="utf-8") as f:
                content = f.read()
            for chunk in splitter.split_text(content):
                docs.append(Document(page_content=chunk, metadata={"source": fname}))

    vectorstore = Chroma.from_documents(
        documents=docs, embedding=embeddings, collection_name="docubrain_live"
    )
    return vectorstore, llm, doc_files

vectorstore, llm, doc_files = load_docubrain()
chunk_count = vectorstore._collection.count()

# ---------- 2. SEARCH FUNCTION WITH CITATIONS ----------
def search_and_answer(query):
    start = time.time()
    docs = vectorstore.similarity_search(query, k=3)

    if not docs:
        return "I couldn't find any relevant information.", [], [], 0.0

    context_with_citations = ""
    sources_used = []
    retrieved_chunks = []

    for i, doc in enumerate(docs):
        source_file = doc.metadata.get('source', 'Unknown')
        context_with_citations += f"[Source {i+1}: {source_file}]\n{doc.page_content}\n\n"
        retrieved_chunks.append({"source": source_file, "content": doc.page_content})
        if source_file not in sources_used:
            sources_used.append(source_file)

    system_prompt = f"""You are DocuBrain, an expert Enterprise AI Assistant.
    Answer using ONLY the provided documents.

    RULES:
    1. If not found, say "I don't have information about that in the company policies."
    2. ALWAYS cite sources like: (Source: filename.txt)
    3. Be professional and concise.

    Documents:
    {context_with_citations}
    """

    ai_response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=query)
    ])
    elapsed = round(time.time() - start, 2)
    return ai_response.content, sources_used, retrieved_chunks, elapsed

# ---------- 3. PROFESSIONAL HEADER ----------
st.markdown("""
<div class="db-header">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
        <h1 class="db-title">🧠 DocuBrain</h1>
        <span class="status-pill">● System Operational</span>
    </div>
    <div class="db-subtitle">Enterprise Knowledge Search Platform &nbsp;•&nbsp; RAG &nbsp;•&nbsp; Llama-3 &nbsp;•&nbsp; Vector Search</div>
</div>
""", unsafe_allow_html=True)

# ---------- 4. LIVE METRICS ROW ----------
last_time = st.session_state.get("last_time", "—")
m1, m2, m3, m4 = st.columns(4)
m1.metric("📄 Documents Indexed", str(len(doc_files)))
m2.metric("🧩 Vector Chunks", str(chunk_count))
m3.metric("🤖 LLM Engine", "Llama-3 70B")
m4.metric("⚡ Last Response", f"{last_time}s" if last_time != "—" else "—")

st.markdown("<br>", unsafe_allow_html=True)

# ---------- 5. SIDEBAR: SYSTEM STATUS ----------
with st.sidebar:
    st.markdown("## 🧠 DocuBrain")
    st.caption("Enterprise Knowledge Search")
    st.divider()
    st.markdown("#### 🟢 System Status")
    st.markdown("- **LLM Engine:** Online")
    st.markdown("- **Vector DB:** Connected")
    st.markdown("- **Embeddings:** Loaded")
    st.divider()
    st.markdown("#### 📂 Knowledge Base")
    for f in doc_files:
        st.markdown(f"- 📄 `{f}`")
    st.divider()
    st.markdown("#### 🛠️ Tech Stack")
    st.markdown("- LangChain + ChromaDB")
    st.markdown("- Groq • Llama-3 70B")
    st.markdown("- Streamlit UI")
    st.divider()
    st.info("💡 Ask about HR policies, tech stack, or onboarding!")

# ---------- 6. CHAT INTERFACE ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("chunks"):
            badges = "".join([f'<span class="source-badge">📄 {c["source"]}</span>' for c in msg["chunks"]])
            st.markdown(f"**Retrieved Sources:**<br>{badges}", unsafe_allow_html=True)
            with st.expander("🔍 View Retrieved Chunks"):
                for chunk in msg["chunks"]:
                    st.markdown(f"**📄 {chunk['source']}**")
                    st.text(chunk['content'])
                    st.divider()

if prompt := st.chat_input("Ask a question about company policies, tech stack, or onboarding..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge base..."):
            answer, sources, chunks, elapsed = search_and_answer(prompt)
        st.session_state["last_time"] = elapsed
        st.markdown(answer)
        if chunks:
            badges = "".join([f'<span class="source-badge">📄 {c["source"]}</span>' for c in chunks])
            st.markdown(f"**Retrieved Sources:**<br>{badges}", unsafe_allow_html=True)
            with st.expander("🔍 View Retrieved Chunks"):
                for chunk in chunks:
                    st.markdown(f"**📄 {chunk['source']}**")
                    st.text(chunk['content'])
                    st.divider()
    st.session_state.messages.append({"role": "assistant", "content": answer, "chunks": chunks})

# ---------- 7. QUICK DEMO SCENARIOS ----------
st.divider()
st.markdown("#### 🚀 Quick Demo Scenarios")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("1️⃣ HR Policy Query", use_container_width=True):
        st.session_state.demo_query = "How many paid leaves do I get and when is Diwali holiday?"
        st.rerun()
with col2:
    if st.button("2️⃣ Tech Stack Query", use_container_width=True):
        st.session_state.demo_query = "What database should I use for logging analytics?"
        st.rerun()
with col3:
    if st.button("3️⃣ Hallucination Test", use_container_width=True):
        st.session_state.demo_query = "What is the CEO's home address?"
        st.rerun()

if hasattr(st.session_state, 'demo_query') and st.session_state.demo_query:
    query = st.session_state.demo_query
    st.session_state.demo_query = None
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge base..."):
            answer, sources, chunks, elapsed = search_and_answer(query)
        st.session_state["last_time"] = elapsed
        st.markdown(answer)
        if chunks:
            badges = "".join([f'<span class="source-badge">📄 {c["source"]}</span>' for c in chunks])
            st.markdown(f"**Retrieved Sources:**<br>{badges}", unsafe_allow_html=True)
            with st.expander("🔍 View Retrieved Chunks"):
                for chunk in chunks:
                    st.markdown(f"**📄 {chunk['source']}**")
                    st.text(chunk['content'])
                    st.divider()
    st.session_state.messages.append({"role": "assistant", "content": answer, "chunks": chunks})

# ---------- 8. PROFESSIONAL FOOTER ----------
st.markdown("""
<div class="db-footer">
    DocuBrain v1.0 &nbsp;•&nbsp; Built for Hackathon 2026 &nbsp;•&nbsp; Powered by LangChain, ChromaDB, Groq (Llama-3) & Streamlit
</div>
""", unsafe_allow_html=True)