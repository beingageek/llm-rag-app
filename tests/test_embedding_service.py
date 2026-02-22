import pytest
import numpy as np
from src.services.embedding_service import EmbeddingService
from src.core.config import EMBEDDING_DIMENSION


class TestEmbeddingService:
    """Test embedding generation and similarity"""
    
    @pytest.fixture
    def service(self):
        """Create embedding service instance"""
        return EmbeddingService()
    
    def test_embed_single_text(self, service):
        """
        Test single text embedding
        
        Learning point: verify that texts are converted to fixed-dimension vectors
        """
        text = "This is a sample document about appliances and warranties."
        embedding = service.embed_text(text)
        
        # Verify embedding properties
        assert isinstance(embedding, list)
        assert len(embedding) == EMBEDDING_DIMENSION
        assert all(isinstance(x, float) for x in embedding)
    
    def test_embed_batch(self, service):
        """
        Test batch embedding generation
        
        Learning point: verify batch processing for efficiency
        """
        texts = [
            "This is a manual for a washing machine.",
            "The warranty covers defects for 2 years.",
            "How to use the dishwasher safely?"
        ]
        embeddings = service.embed_batch(texts)
        
        # Verify batch properties
        assert len(embeddings) == len(texts)
        assert all(len(emb) == EMBEDDING_DIMENSION for emb in embeddings)
        assert all(all(isinstance(x, float) for x in emb) for emb in embeddings)
    
    def test_similarity_calculation(self, service):
        """
        Test cosine similarity calculation
        
        Learning point: verify that similar texts have higher similarity scores
        """
        text1 = "The washing machine manual covers operation instructions."
        text2 = "Instructions for operating the washing machine."
        text3 = "How to prepare food with a microwave oven?"
        
        emb1 = service.embed_text(text1)
        emb2 = service.embed_text(text2)
        emb3 = service.embed_text(text3)
        
        # Calculate similarities
        sim_similar = service.calculate_similarity(emb1, emb2)
        sim_dissimilar = service.calculate_similarity(emb1, emb3)
        
        # Similar texts should have higher similarity
        assert 0 <= sim_similar <= 1
        assert 0 <= sim_dissimilar <= 1
        assert sim_similar > sim_dissimilar, "Similar texts should have higher similarity"
    
    def test_embedding_consistency(self, service):
        """
        Test that embedding the same text twice gives the same result
        
        Learning point: embeddings should be deterministic
        """
        text = "This is a test text for embedding."
        
        emb1 = service.embed_text(text)
        emb2 = service.embed_text(text)
        
        # Convert to numpy for comparison
        emb1_np = np.array(emb1)
        emb2_np = np.array(emb2)
        
        # Should be identical
        assert np.allclose(emb1_np, emb2_np, rtol=1e-5)
    
    def test_empty_text_handling(self, service):
        """
        Test handling of empty text
        """
        embedding = service.embed_text("")
        
        # Should return zero vector or handle gracefully
        assert len(embedding) == EMBEDDING_DIMENSION
        assert all(isinstance(x, float) for x in embedding)
