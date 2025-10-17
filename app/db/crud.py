# app/db/crud.py (REVISED)
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from app.core.embeddings import get_embedding_model
from app.core.llm import get_llm

load_dotenv()

CHROMA_DB_PATH = "chroma_db"
DATA_PATH = "data/policies.txt"

vector_store = None
rag_chain = None

def initialize_rag_components():
    """
    Initializes ChromaDB (ingests documents if not already present) and the RAG chain.
    This function should be called once at application startup.
    """
    global vector_store, rag_chain

    embeddings = get_embedding_model() # Uses HuggingFaceEmbeddings

    # Check if ChromaDB already exists
    if os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
        print(f"Loading existing ChromaDB from {CHROMA_DB_PATH}...")
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings
        )
        print("ChromaDB loaded.")
    else:
        print(f"ChromaDB not found or empty. Ingesting documents from {DATA_PATH}...")
        loader = TextLoader(DATA_PATH)
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s).")

        # **IMPORTANT**: Use the same chunk_size as you tested for local LLM context
        text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100) # Adjusted chunk_size
        texts = text_splitter.split_documents(documents)
        print(f"Split into {len(texts)} chunks.")

        print("Creating embeddings and storing in ChromaDB (this may take a moment)...")
        vector_store = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=CHROMA_DB_PATH
        )
        vector_store.persist() # Explicitly persist
        print(f"Documents ingested and ChromaDB saved to {CHROMA_DB_PATH}")

    
    llm = get_llm() 
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 2}) # Adjusted retriever 'k'

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following retrieved context to answer the user's question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n{context}"),
        ("human", "{input}"),
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    print("RAG chain initialized.")

async def get_rag_answer(query: str):
    """
    Retrieves an answer for a given query using the RAG chain.
    Ensures RAG components are initialized.
    """
    if rag_chain is None:
        # This path is generally only for testing crud.py directly,
        # in FastAPI the lifespan event handles it.
        print("RAG components not initialized. Attempting initialization now...")
        initialize_rag_components() # Synchronous call

    if rag_chain is None:
        raise Exception("RAG chain could not be initialized.")

    response = rag_chain.invoke({"input": query})
    return {
        "answer": response["answer"],
        "sources": [doc.metadata.get('source', 'N/A') for doc in response["context"]]
    }

if __name__ == "__main__":
    initialize_rag_components()
    print("\nChromaDB and RAG chain ready for testing!")
    while True:
        user_query = input("\nTest query (type 'exit' to quit): ")
        if user_query.lower() == 'exit':
            break
        # Note: get_rag_answer is async, but in __main__ it can be called synchronously for quick tests
        # In a real async context, you'd await it.
        import asyncio
        result = asyncio.run(get_rag_answer(user_query))
        print(f"Answer: {result['answer']}")
        print(f"Sources: {result['sources']}")