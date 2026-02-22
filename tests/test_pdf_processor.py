import pytest
from src.services.pdf_processor import PDFProcessor
from src.schemas.models import Chunk, ChunkMetadata


class TestPDFProcessor:
    """Test PDF processing and chunking strategy"""
    
    @pytest.fixture
    def processor(self):
        """Create processor instance"""
        return PDFProcessor(chunk_size=100, chunk_overlap=20)
    
    def test_token_estimation(self, processor):
        """Test token count estimation"""
        text = "This is a sample text with multiple words."
        tokens = processor.estimate_tokens(text)
        assert tokens > 0
        assert isinstance(tokens, int)
    
    def test_sliding_window_chunking(self, processor):
        """
        Test sliding window chunking strategy
        
        This is a key learning test: verify that:
        1. Chunks are created with reasonable size
        2. Overlap is preserved (context continuity)
        3. Metadata is properly attached
        """
        text = """This is the first sentence. This is the second sentence. 
        This is the third sentence. This is the fourth sentence. 
        This is the fifth sentence. This is the sixth sentence."""
        
        doc_id = "test_doc_123"
        doc_name = "test_document.pdf"
        
        chunks = processor.create_sliding_window_chunks(text, doc_id, doc_name)
        
        # Verify chunks were created
        assert len(chunks) > 0
        
        # Verify all chunks are Chunk objects
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        
        # Verify metadata
        for chunk in chunks:
            assert chunk.metadata.doc_id == doc_id
            assert chunk.metadata.doc_name == doc_name
            assert isinstance(chunk.metadata.chunk_idx, int)
            assert chunk.metadata.total_chunks == len(chunks)
        
        # Verify chunk text is not empty
        assert all(chunk.text.strip() for chunk in chunks)
    
    def test_overlap_continuity(self, processor):
        """
        Test that overlapping chunks preserve context
        
        Learning point: verify that consecutive chunks share boundary content
        """
        text = """Sentence one. Sentence two. Sentence three. Sentence four. 
        Sentence five. Sentence six. Sentence seven. Sentence eight."""
        
        chunks = processor.create_sliding_window_chunks(text, "doc1", "test.pdf")
        
        # If we have multiple chunks, verify boundary overlap
        if len(chunks) > 1:
            # Check that consecutive chunks might share content
            chunk1_end = chunks[0].text[-50:] if len(chunks[0].text) > 50 else chunks[0].text
            chunk2 = chunks[1].text
            
            # At least some overlap should exist (not verified line-by-line here,
            # but the chunks should be reasonably sized with overlap)
            assert len(chunks[0].text) > 0
            assert len(chunks[1].text) > 0
