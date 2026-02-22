from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
from src.core.logger import logger
from src.core.config import EMBEDDING_MODEL, EMBEDDING_DIMENSION


class EmbeddingService:
    """Generate embeddings for text using sentence-transformers"""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Initialize embedding service with a model
        
        Args:
            model_name: HuggingFace model name for sentence-transformers
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        logger.info(f"Embedding model loaded. Dimension: {EMBEDDING_DIMENSION}")

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return [0.0] * EMBEDDING_DIMENSION
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for encoding
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            logger.warning("Empty list provided for batch embedding")
            return []
        
        logger.info(f"Generating embeddings for {len(texts)} texts with batch_size={batch_size}")
        embeddings = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)
        
        # Convert to list of lists
        result = embeddings.tolist()
        logger.info(f"Generated {len(result)} embeddings successfully")
        return result

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a query (same as embed_text but semantically clear)
        
        Args:
            query: Query text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        return self.embed_text(query)

    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score (0-1)
        """
        # Convert to numpy arrays
        emb1 = np.array(embedding1)
        emb2 = np.array(embedding2)
        
        # Cosine similarity
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
