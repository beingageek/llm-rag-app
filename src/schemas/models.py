from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class ChunkMetadata(BaseModel):
    """Metadata associated with a chunk"""
    doc_id: str
    doc_name: str
    chunk_idx: int
    page_num: Optional[int] = None
    total_chunks: Optional[int] = None


class Chunk(BaseModel):
    """Represents a single text chunk with metadata"""
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """Chunk returned from retrieval with similarity score"""
    text: str
    doc_name: str
    chunk_idx: int
    page_num: Optional[int] = None
    similarity: float = Field(..., description="Cosine similarity score (0-1)")


class UploadResponse(BaseModel):
    """Response from PDF upload"""
    doc_id: str
    doc_name: str
    num_chunks: int
    message: str


class QueryRequest(BaseModel):
    """Request for querying the RAG system"""
    question: str
    top_k: Optional[int] = 5
    model: Optional[str] = None


class QueryResponse(BaseModel):
    """Response from RAG query"""
    model_config = {"protected_namespaces": ()}
    
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    context_used: str = Field(..., description="The exact prompt sent to the LLM")
    model_used: str
    tokens_used: Optional[Dict[str, Any]] = None


class DocumentInfo(BaseModel):
    """Information about stored document"""
    doc_id: str
    doc_name: str
    num_chunks: int
    created_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    """List of all stored documents"""
    documents: List[DocumentInfo]
    total_documents: int
