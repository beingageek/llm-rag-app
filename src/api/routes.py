from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import shutil
import os
import time
from pathlib import Path

from src.core.logger import logger
from src.core.config import UPLOADS_DIR
from src.services.pdf_processor import PDFProcessor
from src.services.rag_service import RAGService
from src.schemas.models import (
    UploadResponse, QueryRequest, QueryResponse, DocumentListResponse, DocumentInfo
)

router = APIRouter()

# Initialize services (in production, use dependency injection)
pdf_processor = PDFProcessor()
rag_service = RAGService()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document, parse it, generate embeddings, and store in Chroma
    
    This endpoint demonstrates the document ingestion phase of RAG:
    1. Parse PDF and extract text
    2. Split into chunks (learning: chunking strategy)
    3. Generate embeddings (learning: vector representation)
    4. Store in Chroma with metadata (learning: indexed retrieval)
    """
    try:
        # Validate file type
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        logger.info(f"Uploading document: {file.filename}")
        
        # Save uploaded file temporarily
        uploads_dir = Path(UPLOADS_DIR)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        
        temp_path = uploads_dir / file.filename
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"File saved to {temp_path}")
        
        # Process PDF
        doc_id, chunks = pdf_processor.process_pdf(str(temp_path), custom_doc_name=file.filename)
        
        # Add to RAG system
        num_chunks_added = rag_service.add_documents(chunks)
        
        # Clean up temp file
        os.remove(temp_path)
        
        logger.info(f"Document {doc_id} uploaded successfully with {num_chunks_added} chunks")
        
        return UploadResponse(
            doc_id=doc_id,
            doc_name=file.filename,
            num_chunks=num_chunks_added,
            message=f"Document uploaded successfully. Created {num_chunks_added} chunks."
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        # Clean up on error
        if temp_path.exists():
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with a question
    
    This endpoint demonstrates the complete RAG pipeline:
    1. Retrieve relevant chunks based on semantic similarity
    2. Construct a prompt with retrieved context
    3. Query the LLM with context-injected prompt
    4. Return answer with full transparency (retrieved chunks + prompt)
    """
    try:
        start_time = time.time()
        logger.info(f"Query received: {request.question}")
        logger.info(f"  Model: {request.model or 'default (neural-chat)'}, Top-K: {request.top_k or 5}")
        
        # Get collection size first
        all_docs = rag_service.get_all_documents()
        if not all_docs:
            logger.warning("No documents available in Chroma")
            return QueryResponse(
                answer="No documents uploaded yet. Please upload a PDF document first.",
                retrieved_chunks=[],
                context_used="No documents available",
                model_used=request.model or "neural-chat"
            )
        
        logger.info(f"Found {len(all_docs)} documents in collection")
        
        # Perform RAG query with timing
        logger.info("Starting RAG pipeline...")
        rag_start = time.time()
        response = rag_service.query_rag(
            query=request.question,
            top_k=request.top_k or 5,
            model=request.model or "neural-chat"
        )
        rag_duration = time.time() - rag_start
        total_duration = time.time() - start_time
        
        # Log timing breakdown
        logger.info(f"✅ Query completed successfully")
        logger.info(f"Timing Breakdown:")
        logger.info(f"  • RAG pipeline: {rag_duration:.2f}s")
        logger.info(f"  • Total request: {total_duration:.2f}s")
        logger.info(f"Response Details:")
        logger.info(f"  • Retrieved chunks: {len(response.retrieved_chunks)}")
        logger.info(f"  • Answer length: {len(response.answer)} characters")
        logger.info(f"  • Context length: {len(response.context_used)} characters")
        
        return response
    
    except Exception as e:
        logger.error(f"❌ Error processing query: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """
    List all uploaded documents with their metadata
    """
    try:
        docs = rag_service.get_all_documents()
        
        return DocumentListResponse(
            documents=[
                DocumentInfo(
                    doc_id=doc["doc_id"],
                    doc_name=doc["doc_name"],
                    num_chunks=doc["num_chunks"]
                )
                for doc in docs
            ],
            total_documents=len(docs)
        )
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error listing documents: {str(e)}")


@router.get("/documents/{doc_id}")
async def get_document_details(doc_id: str):
    """
    Get detailed information about a specific document including all its chunks
    """
    try:
        chunks = rag_service.get_document_chunks(doc_id)
        
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
        
        return {
            "doc_id": doc_id,
            "num_chunks": len(chunks),
            "chunks": [
                {
                    "idx": chunk["metadata"]["chunk_idx"],
                    "text": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
                    "full_text": chunk["text"],
                    "page_num": chunk["metadata"].get("page_num")
                }
                for chunk in chunks
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document details: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting document details: {str(e)}")


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """
    Delete a document and all its chunks from the vector database
    """
    try:
        success = rag_service.delete_documents(doc_id)
        
        if success:
            return {"message": f"Document {doc_id} deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")


@router.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    try:
        # Try to query Ollama
        import requests
        from src.core.config import OLLAMA_BASE_URL
        
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        ollama_status = "OK" if response.status_code == 200 else "OFFLINE"
    except:
        ollama_status = "OFFLINE"
    
    # Get Chroma status
    try:
        all_docs = rag_service.get_all_documents()
        chroma_status = "OK"
        num_documents = len(all_docs)
    except:
        chroma_status = "ERROR"
        num_documents = 0
    
    return {
        "status": "OK" if ollama_status == "OK" and chroma_status == "OK" else "DEGRADED",
        "components": {
            "ollama": ollama_status,
            "chroma": chroma_status
        },
        "documents": num_documents
    }
