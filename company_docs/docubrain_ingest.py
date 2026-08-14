import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

print("🔄 Initializing DocuBrain Ingestion Engine...")

# 1. Load all .txt files from the 'company_docs' folder
loader = DirectoryLoader(
    "company_docs", 
    glob="**/*.txt", 
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"✅ Loaded {len(documents)} documents from company_docs folder.")

# 2. Smart Chunking (Breaking docs into smaller pieces)
# chunk_size=200 means each piece will be roughly 200 characters
# chunk_overlap=20 means pieces will overlap slightly so context isn't lost
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, 
    chunk_overlap=20,
    length_function=len
)
chunks = text_splitter.split_documents(documents)
print(f"✂️ Split into {len(chunks)} smart chunks.")

# 3. Setup Embeddings & Vector DB
print("🧠 Loading Embedding Model (all-MiniLM-L6-v2)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Store in ChromaDB with Metadata
print("📦 Saving chunks to ChromaDB with Metadata (Source Tracking)...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="docubrain_knowledge_base",
    persist_directory="./docubrain_db" # Saves DB locally so we don't have to re-run this every time
)

print("🎉 Ingestion Complete! DocuBrain Memory is ready.")