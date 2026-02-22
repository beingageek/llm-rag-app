import pytest
from unittest.mock import Mock, patch, MagicMock
from src.services.rag_service import RAGService
from src.schemas.models import Chunk, ChunkMetadata, RetrievedChunk


class TestRAGService:
    """Test RAG pipeline components"""
    
    @pytest.fixture
    def rag_service(self):
        """Create RAG service instance"""
        return RAGService()
    
    def test_rag_prompt_construction(self, rag_service):
        """
        Test RAG prompt construction
        
        Learning point: verify how context is formatted into the prompt
        """
        query = "What is the warranty period?"
        retrieved_chunks = [
            RetrievedChunk(
                text="The warranty covers defects for 2 years from purchase.",
                doc_name="appliance_manual.pdf",
                chunk_idx=0,
                similarity=0.95
            ),
            RetrievedChunk(
                text="Extended warranty options are available for up to 5 years.",
                doc_name="warranty_guide.pdf",
                chunk_idx=2,
                similarity=0.87
            )
        ]
        
        prompt = rag_service.build_rag_prompt(query, retrieved_chunks)
        
        # Verify prompt structure
        assert query in prompt
        assert "CONTEXT:" in prompt
        assert "QUESTION:" in prompt
        assert "ANSWER:" in prompt
        
        # Verify context is included
        for chunk in retrieved_chunks:
            assert chunk.text in prompt
            assert chunk.doc_name in prompt
    
    def test_retrieve_relevant_chunks(self, rag_service):
        """
        Test chunk retrieval via similarity search
        
        Learning point: how semantic similarity finds relevant documents
        """
        # First, add some test chunks
        test_chunks = [
            Chunk(
                text="This appliance comes with a 2-year manufacturing warranty.",
                metadata=ChunkMetadata(
                    doc_id="doc1",
                    doc_name="warranty.pdf",
                    chunk_idx=0,
                    total_chunks=2
                )
            ),
            Chunk(
                text="The warranty does not cover accidental damage or misuse.",
                metadata=ChunkMetadata(
                    doc_id="doc1",
                    doc_name="warranty.pdf",
                    chunk_idx=1,
                    total_chunks=2
                )
            )
        ]
        
        # Add to collection
        rag_service.add_documents(test_chunks)
        
        # Query with relevant question
        query = "How long is the warranty?"
        retrieved = rag_service.retrieve_relevant_chunks(query, top_k=2)
        
        # Verify retrieval
        assert len(retrieved) > 0
        assert all(isinstance(chunk, RetrievedChunk) for chunk in retrieved)
        assert all(0 <= chunk.similarity <= 1 for chunk in retrieved)
    
    def test_add_documents(self, rag_service):
        """
        Test document addition to Chroma
        
        Learning point: verify embedding storage in vector DB
        """
        test_chunks = [
            Chunk(
                text="Chapter 1: Basic operation of the washing machine.",
                metadata=ChunkMetadata(
                    doc_id="manual_001",
                    doc_name="washer_manual.pdf",
                    chunk_idx=0,
                    total_chunks=3,
                    page_num=1
                )
            ),
            Chunk(
                text="Chapter 2: Maintenance and troubleshooting guide.",
                metadata=ChunkMetadata(
                    doc_id="manual_001",
                    doc_name="washer_manual.pdf",
                    chunk_idx=1,
                    total_chunks=3,
                    page_num=5
                )
            )
        ]
        
        num_added = rag_service.add_documents(test_chunks)
        
        # Verify
        assert num_added == len(test_chunks)
        
        # Verify chunks are searchable
        retrieved = rag_service.retrieve_relevant_chunks("washing machine operation", top_k=2)
        assert len(retrieved) > 0
    
    def test_get_all_documents(self, rag_service):
        """
        Test retrieval of all documents metadata
        """
        # Add test documents
        chunks = [
            Chunk(
                text="Sample text 1",
                metadata=ChunkMetadata(
                    doc_id="doc_test_1",
                    doc_name="test1.pdf",
                    chunk_idx=0,
                    total_chunks=1
                )
            )
        ]
        rag_service.add_documents(chunks)
        
        # Get all documents
        all_docs = rag_service.get_all_documents()
        
        # Verify
        assert len(all_docs) > 0
        assert any(doc["doc_name"] == "test1.pdf" for doc in all_docs)
    
    def test_delete_documents(self, rag_service):
        """
        Test document deletion from Chroma
        """
        # Add a test document
        chunks = [
            Chunk(
                text="Document to delete",
                metadata=ChunkMetadata(
                    doc_id="doc_to_delete",
                    doc_name="delete_me.pdf",
                    chunk_idx=0,
                    total_chunks=1
                )
            )
        ]
        rag_service.add_documents(chunks)
        
        # Verify it's there
        docs_before = rag_service.get_all_documents()
        doc_ids_before = [d["doc_id"] for d in docs_before]
        assert "doc_to_delete" in doc_ids_before
        
        # Delete it
        success = rag_service.delete_documents("doc_to_delete")
        assert success
        
        # Verify it's gone
        docs_after = rag_service.get_all_documents()
        doc_ids_after = [d["doc_id"] for d in docs_after]
        assert "doc_to_delete" not in doc_ids_after
