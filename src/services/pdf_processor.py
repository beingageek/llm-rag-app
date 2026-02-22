import pdfplumber
import uuid
from pathlib import Path
from typing import List
from src.schemas.models import Chunk, ChunkMetadata
from src.core.logger import logger


class PDFProcessor:
    """Process PDF files and chunk them intelligently"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        """
        Initialize PDF processor with chunking strategy
        
        Args:
            chunk_size: Target size in tokens per chunk
            chunk_overlap: Overlap tokens between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def estimate_tokens(self, text: str) -> int:
        """
        Rough estimation of token count (1 token ≈ 4 characters)
        In production, use tiktoken, but this is sufficient for learning
        """
        return len(text) // 4

    def create_sliding_window_chunks(self, text: str, doc_id: str, doc_name: str) -> List[Chunk]:
        """
        Create chunks using simple fixed-size strategy
        
        Splits text into roughly equal-sized chunks for reliable, predictable behavior.
        
        Args:
            text: Full document text
            doc_id: Unique document identifier
            doc_name: User-friendly document name
            
        Returns:
            List of Chunk objects with metadata
        """
        logger.info(f"Starting chunking process for {doc_name} ({len(text)} characters)")
        
        chunks = []
        
        # Use character-based chunking for predictability
        # 512 tokens ≈ 2000 characters (rough estimate: 1 token ≈ 4 chars)
        chunk_size_chars = self.chunk_size * 4  # 512 * 4 = 2048 chars per chunk
        overlap_chars = self.chunk_overlap * 4  # 128 * 4 = 512 chars overlap
        
        logger.info(f"Chunking: {chunk_size_chars} chars per chunk, {overlap_chars} chars overlap")
        logger.info(f"Total text length: {len(text)} characters")
        
        chunk_idx = 0
        i = 0
        
        while i < len(text):
            # Get chunk
            chunk_end = min(i + chunk_size_chars, len(text))
            chunk_text = text[i:chunk_end].strip()
            
            if chunk_text:
                metadata = ChunkMetadata(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    chunk_idx=chunk_idx,
                    total_chunks=0  # Will be updated later
                )
                chunks.append(Chunk(text=chunk_text, metadata=metadata))
                chunk_idx += 1
                
                if chunk_idx % 10 == 0:
                    logger.info(f"Created {chunk_idx} chunks (covering {chunk_end} of {len(text)} characters)")
            
            # Move forward with overlap
            next_i = chunk_end - overlap_chars
            
            # If we reached the end, break to avoid infinite loops
            if chunk_end == len(text):
                logger.info(f"Reached end of document at position {chunk_end}")
                break
            
            # Prevent infinite loops: if not making progress, force move ahead
            if next_i <= i:
                next_i = i + chunk_size_chars
            
            i = next_i
        
        # Update total_chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total
        
        logger.info(f"✅ Chunking complete: Created {len(chunks)} chunks from {doc_name}")
        
        # Sanity check
        if len(chunks) > 10000:
            logger.warning(f"⚠️  WARNING: Created {len(chunks)} chunks - this seems like a lot!")
        
        return chunks

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF using pdfplumber
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Extracted text as string
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                total_pages = len(pdf.pages)
                logger.info(f"PDF has {total_pages} pages")
                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        # Add page marker for debugging/traceability
                        text += f"\n[PAGE {page_num}]\n{page_text}\n"
                    
                    if page_num % 50 == 0 or page_num == total_pages:
                        logger.info(f"Extracted {page_num}/{total_pages} pages...")
                
                if not text.strip():
                    raise ValueError("No text extracted from PDF")
                
                logger.info(f"Extracted text from {pdf_path}: {len(text)} characters")
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            raise

    def process_pdf(self, pdf_path: str, custom_doc_name: str = None) -> tuple[str, List[Chunk]]:
        """
        Complete pipeline: extract text from PDF and create chunks
        
        Args:
            pdf_path: Path to PDF file
            custom_doc_name: Optional custom name for document
            
        Returns:
            Tuple of (doc_id, chunks_list)
        """
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)
        
        # Generate unique document ID
        doc_id = str(uuid.uuid4())
        
        # Use provided name or extract from path
        doc_name = custom_doc_name or Path(pdf_path).stem
        
        # Create chunks
        chunks = self.create_sliding_window_chunks(text, doc_id, doc_name)
        
        logger.info(f"Processed PDF {doc_name}: generated {len(chunks)} chunks with ID {doc_id}")
        return doc_id, chunks
