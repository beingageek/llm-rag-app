from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api import routes
from src.core.logger import logger
from src.core.config import API_HOST, API_PORT, API_RELOAD


# Create FastAPI app
app = FastAPI(
    title="LLM RAG API",
    description="A learning-focused RAG (Retrieval-Augmented Generation) API using local LLM and Chroma",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(routes.router)


@app.on_event("startup")
async def startup_event():
    logger.info("=" * 50)
    logger.info("LLM RAG API Starting...")
    logger.info("=" * 50)
    logger.info("Available endpoints:")
    logger.info("  POST   /upload        - Upload PDF document")
    logger.info("  POST   /query         - Query RAG system")
    logger.info("  GET    /documents     - List all documents")
    logger.info("  GET    /documents/{doc_id} - Get document details")
    logger.info("  DELETE /documents/{doc_id} - Delete document")
    logger.info("  GET    /health        - Health check")
    logger.info("  GET    /docs          - Interactive API documentation")
    logger.info("=" * 50)


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("LLM RAG API Shutting down...")


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting server on {API_HOST}:{API_PORT}")
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=API_RELOAD
    )
