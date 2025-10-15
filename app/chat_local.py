import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import ctransformers
from langchain_community.vectorstores import FAISS
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


FAISS_INDEX_PATH = "./faiss_index"
LOCAL_LLM_PATH = "../models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

def setup_rag_chain():
    print("Loading FAISS index with HuggingFaceEmbeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(FAISS_INDEX_PATH, embeddings,allow_dangerous_deserialization= True)
    retriever = db.as_retriever()
    print("FAISS index loaded.")

    print(f"Initializing local LLM from {LOCAL_LLM_PATH} (this may take a while)...")
    if not os.path.exists(LOCAL_LLM_PATH):
        raise FileNotFoundError(f"Local LLM model not found at {LOCAL_LLM_PATH}. Please download a .gguf model.") 
    
    llm = ctransformers.CTransformers(
        model=LOCAL_LLM_PATH,
        model_type="mistral",
        config={'max_new_tokens':512, 'temperature':0.3, 'context_length':4096}
        )
    print("Local LLM initialized.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following retrieved context to answer the user's question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n{context}"),
        ("human", "{input}"),
    ])


    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain



if __name__ == "__main__":
    rag_chain = setup_rag_chain()
    print("\nKnowledge Assistant is ready! Type 'exit' to quit.")

    while True:
        user_query = input("\nYour question: ")
        if user_query.lower() == 'exit':
            break

        print("Thinkinng...")
        response = rag_chain.invoke({"input": user_query})
        print("\nAnswer:", response["answer"])