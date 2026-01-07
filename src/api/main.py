from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="RAG Chatbot Backend API",
    description="Backend API for RAG chatbot that ingests content and answers queries",
    version="1.0.0"
)

# Add CORS middleware to allow requests from frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:3001"],  # Frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "RAG Chatbot Backend API", "status": "running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "RAG Chatbot Backend"}

# Import and include routes after app is defined to avoid circular imports
def setup_routes():
    from .routes import ingest, query
    app.include_router(ingest.router, prefix="/api/v1", tags=["ingestion"])
    app.include_router(query.router, prefix="/api/v1", tags=["query"])

setup_routes()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)