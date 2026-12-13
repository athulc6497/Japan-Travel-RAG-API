
print("RUNNING FILE:", __file__, flush=True)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.vectorstore import FaissVectorStore
import numpy as np


# --------------------------------------------------
# 1. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(title="Japan Travel RAG API")


# --------------------------------------------------
# 2. Request and Response Models
# --------------------------------------------------

class ChatRequest(BaseModel):
    query: str
    k: int = Field(default=3, ge=1, le=10)


class ChatResponse(BaseModel):
    query: str
    results: list


# --------------------------------------------------
# 3. Convert NumPy Types to Python Types
# --------------------------------------------------

def convert_numpy_types(obj):

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, dict):
        return {
            key: convert_numpy_types(value)
            for key, value in obj.items()
        }

    if isinstance(obj, list):
        return [
            convert_numpy_types(item)
            for item in obj
        ]

    return obj


# --------------------------------------------------
# 4. Initialize RAG / FAISS
# --------------------------------------------------

print("STEP 1: Initializing vector store", flush=True)

store = FaissVectorStore("faiss_store")

print("STEP 2: Loading existing FAISS index", flush=True)

store.load()

print("STEP 3: FAISS initialized successfully", flush=True)


# --------------------------------------------------
# 5. Chat Endpoint
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    print("CHAT ENDPOINT HIT", flush=True)

    try:
        query = request.query

        print("Received query:", query, flush=True)

        # Retrieve relevant documents from FAISS
        results = store.query(
            query,
            k=request.k
        )

        results = convert_numpy_types(results)

        return ChatResponse(
            query=query,
            results=results
        )

    except Exception as e:

        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 6. Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    print("HEALTH ENDPOINT HIT", flush=True)

    return {
        "status": "healthy",
        "message": "Japan Travel RAG API is running"
    }


# --------------------------------------------------
# 7. Local Development Entry Point
# --------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
