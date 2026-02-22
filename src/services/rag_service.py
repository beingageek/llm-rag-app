import chromadb
import requests
import json
from typing import List, Dict, Any, Tuple, Optional
from src.core.logger import logger
from src.core.config import (
    CHROMA_DB_PATH, CHROMA_COLLECTION_NAME, EMBEDDING_MODEL,
    OLLAMA_BASE_URL, OLLAMA_MODEL, RETRIEVAL_TOP_K
)
from src.services.embedding_service import EmbeddingService
from src.schemas.models import Chunk, RetrievedChunk, QueryResponse


class RAGService:
    """
    Orchestrates the complete RAG pipeline:
    1. Store embeddings in Chroma
    2. Retrieve relevant chunks based on similarity
    3. Construct context-aware prompt
    4. Query Ollama LLM with context
    """

    def __init__(self):
        """Initialize RAG service with Chroma and embedding model"""
        # Initialize Chroma client with persistent storage (new API)
        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
        
        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Cosine similarity
        )
        
        # Initialize embedding service
        self.embedding_service = EmbeddingService(EMBEDDING_MODEL)
        
        logger.info("RAG service initialized")

    def add_documents(self, chunks: List[Chunk]) -> int:
        """
        Add chunks to Chroma vector database
        
        This demonstrates the first critical RAG step: indexing documents
        by storing their embeddings with metadata for later retrieval.
        
        Args:
            chunks: List of Chunk objects to store
            
        Returns:
            Number of chunks added
        """
        if not chunks:
            logger.warning("No chunks to add")
            return 0
        
        logger.info(f"Adding {len(chunks)} chunks to Chroma")
        
        # Extract texts for batch embedding
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings in batch
        logger.info(f"Generating {len(texts)} embeddings...")
        embeddings = self.embedding_service.embed_batch(texts)
        logger.info(f"Generated {len(embeddings)} embeddings successfully")
        
        # Prepare data for Chroma
        ids = [f"{chunk.metadata.doc_id}_{chunk.metadata.chunk_idx}" for chunk in chunks]
        metadatas = [
            {
                "doc_id": chunk.metadata.doc_id,
                "doc_name": chunk.metadata.doc_name,
                "chunk_idx": chunk.metadata.chunk_idx,
                "page_num": chunk.metadata.page_num or 0,
                "total_chunks": chunk.metadata.total_chunks or 0,
            }
            for chunk in chunks
        ]
        
        # Add to collection in batches to avoid memory issues
        batch_size = 100
        logger.info(f"Adding {len(chunks)} chunks to Chroma in batches of {batch_size}")
        
        for i in range(0, len(chunks), batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_embeddings = embeddings[i:i+batch_size]
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            
            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas
            )
            
            logger.info(f"Added {min(i+batch_size, len(chunks))}/{len(chunks)} chunks to Chroma")
        
        logger.info(f"Successfully added all {len(chunks)} chunks to Chroma")
        return len(chunks)

    def retrieve_relevant_chunks(self, query: str, top_k: int = RETRIEVAL_TOP_K) -> List[RetrievedChunk]:
        """
        Retrieve most relevant chunks based on query similarity
        
        This demonstrates the core RAG retrieval step: using embeddings
        to find semantically similar documents without relying on keywords.
        
        Args:
            query: User question/query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of RetrievedChunk objects with similarity scores
        """
        logger.info(f"Retrieving top {top_k} chunks for query: {query[:100]}...")
        
        # Generate query embedding
        logger.info("Generating query embedding...")
        query_embedding = self.embedding_service.embed_query(query)
        logger.info(f"Query embedding generated: {len(query_embedding)} dimensions")
        
        # Query Chroma
        logger.info(f"Querying Chroma collection for top {top_k} similar documents...")
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        logger.info(f"Chroma query returned {len(results.get('documents', [[]])[0] if results.get('documents') else [])} results")
        
        retrieved_chunks = []
        
        if results["documents"] and len(results["documents"]) > 0:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            
            logger.info(f"Processing {len(docs)} retrieved documents...")
            
            for i, (doc_text, meta, distance) in enumerate(zip(docs, metas, distances)):
                # Chroma returns distance (we want similarity: 1 - distance for cosine)
                similarity = 1 - distance if distance is not None else 0.0
                
                chunk = RetrievedChunk(
                    text=doc_text,
                    doc_name=meta.get("doc_name", "Unknown"),
                    chunk_idx=meta.get("chunk_idx", 0),
                    page_num=meta.get("page_num"),
                    similarity=max(0, min(1, similarity))  # Clamp to 0-1
                )
                retrieved_chunks.append(chunk)
                logger.debug(f"Chunk {i+1}: {chunk.doc_name} (similarity: {chunk.similarity:.3f})")
        
        logger.info(f"✅ Retrieved {len(retrieved_chunks)} relevant chunks")
        return retrieved_chunks

    def build_rag_prompt(self, query: str, retrieved_chunks: List[RetrievedChunk]) -> str:
        """
        Construct the RAG prompt by combining context with user query
        
        This is a critical learning step: demonstrating how retrieved context
        is injected into the prompt to guide the LLM's response.
        
        Args:
            query: Original user query
            retrieved_chunks: List of relevant chunks to use as context
            
        Returns:
            Formatted prompt string
        """
        logger.info(f"Building RAG prompt with {len(retrieved_chunks)} chunks")
        
        # Format context
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_part = f"[Document {i}: {chunk.doc_name} (Chunk {chunk.chunk_idx}), Similarity: {chunk.similarity:.2f}]\n{chunk.text}"
            context_parts.append(context_part)
            logger.debug(f"Added context chunk {i}: {chunk.doc_name} ({len(chunk.text)} chars)")
        
        context = "\n\n---\n\n".join(context_parts)
        logger.info(f"Context prepared: {len(context)} characters total")
        
        # Build prompt
        prompt = f"""You are a helpful assistant. Use the provided context to answer the question accurately and concisely.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
        logger.info(f"✅ Prompt built successfully: {len(prompt)} characters total")
        return prompt

    def query_ollama(self, prompt: str, model: str = OLLAMA_MODEL) -> str:
        """
        Send prompt to Ollama and get generated response
        
        Args:
            prompt: Full prompt with context and query
            model: Ollama model to use
            
        Returns:
            Generated answer text
        """
        logger.info(f"Querying Ollama model: {model}")
        logger.info(f"Ollama URL: {OLLAMA_BASE_URL}/api/generate")
        logger.info(f"Prompt length: {len(prompt)} characters")
        
        try:
            logger.info("Sending request to Ollama...")
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.7,
                },
                timeout=300  # 5 minute timeout for large contexts
            )
            
            logger.info(f"Received response status: {response.status_code}")
            
            if response.status_code != 200:
                logger.error(f"Ollama returned error: {response.status_code}")
                logger.error(f"Response: {response.text}")
                raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
            
            result = response.json()
            answer = result.get("response", "").strip()
            
            logger.info(f"Successfully parsed response from Ollama, answer length: {len(answer)} characters")
            return answer
            
        except requests.exceptions.Timeout:
            logger.error(f"Ollama request timed out after 300 seconds")
            raise Exception("Ollama request timed out - the model may be taking too long to generate a response")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Cannot connect to Ollama at {OLLAMA_BASE_URL}: {str(e)}")
            raise Exception(f"Ollama service not available at {OLLAMA_BASE_URL}. Is Ollama running?")
        except Exception as e:
            logger.error(f"Error querying Ollama: {str(e)}", exc_info=True)
            raise

    def query_rag(self, query: str, top_k: int = RETRIEVAL_TOP_K, model: str = OLLAMA_MODEL) -> QueryResponse:
        """
        Complete RAG pipeline: retrieve -> construct -> generate
        
        This is the main entry point for RAG queries, demonstrating
        the full end-to-end flow from question to answer with explicit context.
        
        Args:
            query: User question
            top_k: Number of chunks to retrieve
            model: Ollama model to use
            
        Returns:
            QueryResponse with answer and retrieved context
        """
        logger.info(f"Starting RAG query with top_k={top_k}, model={model}")
        
        # Step 1: Retrieve relevant chunks
        logger.info("Step 1: Retrieving relevant chunks...")
        retrieved_chunks = self.retrieve_relevant_chunks(query, top_k)
        logger.info(f"Step 1 ✅: Retrieved {len(retrieved_chunks)} chunks")
        
        if not retrieved_chunks:
            logger.warning("No relevant chunks found")
            return QueryResponse(
                answer="I couldn't find relevant documents to answer your question.",
                retrieved_chunks=[],
                context_used="No context available",
                model_used=model
            )
        
        # Step 2: Build RAG prompt
        logger.info("Step 2: Constructing RAG prompt...")
        rag_prompt = self.build_rag_prompt(query, retrieved_chunks)
        logger.info(f"Step 2 ✅: Prompt constructed ({len(rag_prompt)} characters)")
        
        # Step 3: Query Ollama
        logger.info(f"Step 3: Querying Ollama (model={model})...")
        try:
            answer = self.query_ollama(rag_prompt, model)
            logger.info(f"Step 3 ✅: Received answer from Ollama ({len(answer)} characters)")
        except Exception as e:
            logger.error(f"Step 3 ❌: Ollama query failed: {str(e)}")
            raise
        
        # Step 4: Return response with full transparency
        logger.info("Step 4: Assembling response...")
        response = QueryResponse(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            context_used=rag_prompt,
            model_used=model
        )
        logger.info("Step 4 ✅: Response assembled")
        logger.info("✅ RAG query pipeline complete")
        
        return response

    def delete_documents(self, doc_id: str) -> bool:
        """
        Delete all chunks belonging to a specific document
        
        Args:
            doc_id: Document ID to delete
            
        Returns:
            True if deletion successful
        """
        try:
            # Get all chunk IDs for this document
            results = self.collection.get(
                where={"doc_id": {"$eq": doc_id}},
                include=[]
            )
            
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks from document {doc_id}")
                return True
            else:
                logger.warning(f"No chunks found for document {doc_id}")
                return False
        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {str(e)}")
            raise

    def get_document_chunks(self, doc_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks for a specific document
        
        Args:
            doc_id: Document ID
            
        Returns:
            List of chunks with metadata
        """
        try:
            results = self.collection.get(
                where={"doc_id": {"$eq": doc_id}},
                include=["documents", "metadatas"]
            )
            
            chunks = []
            if results["documents"]:
                for doc, meta in zip(results["documents"], results["metadatas"]):
                    chunks.append({
                        "text": doc,
                        "metadata": meta
                    })
            
            logger.info(f"Retrieved {len(chunks)} chunks for document {doc_id}")
            return chunks
        except Exception as e:
            logger.error(f"Error retrieving chunks for document {doc_id}: {str(e)}")
            raise

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Get metadata for all documents in the collection
        
        Returns:
            List of unique documents with metadata
        """
        try:
            results = self.collection.get(include=["metadatas"])
            
            # Extract unique documents
            docs_dict = {}
            if results["metadatas"]:
                for meta in results["metadatas"]:
                    doc_id = meta.get("doc_id")
                    if doc_id and doc_id not in docs_dict:
                        docs_dict[doc_id] = {
                            "doc_id": doc_id,
                            "doc_name": meta.get("doc_name"),
                            "num_chunks": 0
                        }
                    if doc_id:
                        docs_dict[doc_id]["num_chunks"] += 1
            
            return list(docs_dict.values())
        except Exception as e:
            logger.error(f"Error retrieving all documents: {str(e)}")
            raise
