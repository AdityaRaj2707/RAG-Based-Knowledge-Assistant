from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.db.crud import initialize_rag_components, get_rag_answer
from app.models import QueryRequest, QueryResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("FastAPI app starting up. Initializing RAG components...")
    try:
        initialize_rag_components()
        print("RAG components initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize RAG components: {e}")
        raise RuntimeError(f"Startup failed due to RAG initialization error: {e}") # Prevent app startup if RAG fails
    yield
    print("FastAPI app shutting down.")



app = FastAPI(
    title="RAG knowledge Assistant API",
    description="API for a RAG-based knowledge assistant powered by LangChain and local LLMs.",
    version="0.1.0",
    lifespan=lifespan
)


origin = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


app.add_middleware(
    CORSMiddleware,
    allow_origins=origin,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/query", response_model=QueryResponse)
async def query_assistant(request: QueryRequest):
    """
    Endpoint to ask a question to the RAG knowledge assistant.
    """
    try:
        response_data = await get_rag_answer(request.query)
        return QueryResponse(answer=response_data["answer"], sources=response_data["sources"])
    except Exception as e:
        print(f"Error processing query: {e}") # Log the actual error for debugging
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}. Please check backend logs.")

@app.get("/health")
async def health_check():
    """
    Health check endpoint to ensure the API is running.
    """
    return {"status": "ok", "message": "RAG Knowledge Assistant API is operational"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
    