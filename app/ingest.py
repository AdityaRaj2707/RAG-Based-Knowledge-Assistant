import os 
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# if not os.getenv("OPENAI_API_KEY"):
#     raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in your .env file.")

FAISS_INDEX_PATH ="faiss_index"
DATA_PATH = "../data/policies.txt"

def ingest_documents():
    print(f"Loading Documents from {DATA_PATH}...")
    loader = TextLoader(DATA_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks.")

    print("Creating embeddings using HuggingFace (this may take a moment)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = FAISS.from_documents(texts,embeddings)
    print("Embeddings created and stored in FAISS vector store.")

    db.save_local(FAISS_INDEX_PATH)
    print(f"FAISS index saved to {FAISS_INDEX_PATH}")

if __name__ == "__main__":
    ingest_documents()


