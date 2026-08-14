import os
from dotenv import load_dotenv

# ✅ .env (100% reliable)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# In-Memory Knowledge Base (hamesha reliable)
print("🔄 Loading DocuBrain Knowledge Base...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
docs_dir = os.path.join(BASE_DIR, "company_docs")

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = []
for fname in sorted(os.listdir(docs_dir)):
    if fname.endswith(".txt"):
        with open(os.path.join(docs_dir, fname), "r", encoding="utf-8") as f:
            content = f.read()
        for chunk in splitter.split_text(content):
            docs.append(Document(page_content=chunk, metadata={"source": fname}))

vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings, collection_name="docubrain_live")
print("✅ Knowledge Base loaded successfully!\n")

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

def search_and_answer(query: str):
    print(f"🔍 Searching for: '{query}'")
    docs = vectorstore.similarity_search(query, k=3)

    if not docs:
        return "I couldn't find any relevant information in the company documents.", []

    context_with_citations = ""
    sources_used = []

    for i, doc in enumerate(docs):
        source_file = os.path.basename(doc.metadata.get('source', 'Unknown'))
        context_with_citations += f"[Source {i+1}: {source_file}]\n{doc.page_content}\n\n"
        if source_file not in sources_used:
            sources_used.append(source_file)

    system_prompt = f"""You are DocuBrain, an expert Enterprise AI Assistant for company employees.
    Answer the employee's question using ONLY the provided company documents.

    RULES:
    1. If the answer is not in the documents, politely say "I don't have information about that in the company policies." DO NOT make up answers.
    2. ALWAYS cite your sources at the end of your answer like this: (Source: filename.txt).
    3. Be professional, concise, and helpful.

    Company Documents:
    {context_with_citations}
    """

    ai_response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=query)
    ])
    return ai_response.content, sources_used

print("--- 🧠 DocuBrain Enterprise Search LIVE ---\n")

q1 = "How many paid leaves do I get and when is the Diwali holiday?"
print(f"👤 Employee: {q1}")
ans1, sources1 = search_and_answer(q1)
print(f"🤖 DocuBrain: {ans1}")
print(f"📚 Sources Used: {', '.join(sources1)}\n")

q2 = "What database should I use for logging analytics?"
print(f"👤 Employee: {q2}")
ans2, sources2 = search_and_answer(q2)
print(f"🤖 DocuBrain: {ans2}")
print(f"📚 Sources Used: {', '.join(sources2)}\n")

q3 = "What is the CEO's home address and phone number?"
print(f"👤 Employee: {q3}")
ans3, sources3 = search_and_answer(q3)
print(f"🤖 DocuBrain: {ans3}")
print(f"📚 Sources Used: {', '.join(sources3) if sources3 else 'None (Safe Fallback)'}\n")