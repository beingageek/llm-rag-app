# LLM RAG API - Learning-Focused Implementation

A complete, educational implementation of **Retrieval-Augmented Generation (RAG)** using Python, FastAPI, local embeddings, Chroma vector database, and Ollama LLM.

## 🎯 Purpose

This project is designed to **teach RAG concepts** through a fully functional, transparent implementation. You'll see exactly how each component works:
- Document parsing and chunking strategies
- Embedding generation and similarity search
- Context retrieval and prompt construction
- LLM querying with injected context

Every API response includes retrieved chunks and the exact prompt sent to the LLM, so you understand how RAG works end-to-end.

---

## 🏗️ Architecture

### RAG Pipeline (Complete Flow)

```
1. Document Ingestion
   ├─ PDF Parsing → Extract text from PDF files
   ├─ Chunking → Split into overlapping chunks (sliding window)
   └─ Metadata Tagging → Add doc_name, chunk_idx, page_num

2. Embedding Generation
   ├─ Load sentence-transformers model (all-MiniLM-L6-v2)
   └─ Convert each chunk to 384-dim vector

3. Vector Storage (Chroma)
   ├─ Store embeddings with metadata
   ├─ Index for fast similarity search
   └─ Persistent storage in data/chroma_db/

4. Retrieval
   ├─ Generate query embedding
   ├─ Find top-5 similar chunks (cosine similarity)
   └─ Return with similarity scores

5. Context Assembly
   ├─ Format chunks as context
   ├─ Build RAG prompt: "Context: [chunks] Question: [query]"
   └─ Include document metadata

6. Generation
   ├─ Send prompt to Ollama
   └─ Get LLM response

7. Response (Transparent)
   ├─ Answer
   ├─ Retrieved chunks (with scores)
   ├─ Full prompt sent to LLM
   └─ Model name (for auditing)
```

---

## 📁 Project Structure

```
llm-rag-app/
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py              # FastAPI endpoints (upload, query, etc.)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py              # Settings, paths, model configs
│   │   └── logger.py              # Logging setup
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py       # PDF parsing + chunking strategy
│   │   ├── embedding_service.py   # Embedding generation
│   │   └── rag_service.py         # RAG orchestration
│   └── schemas/
│       ├── __init__.py
│       └── models.py              # Pydantic data models
├── data/
│   ├── chroma_db/                 # Vector store (auto-created)
│   └── uploads/                   # Temp PDF storage
├── tests/
│   ├── __init__.py
│   ├── test_pdf_processor.py      # Test chunking strategy
│   ├── test_embedding_service.py  # Test embeddings
│   └── test_rag_service.py        # Test RAG pipeline
├── main.py                         # FastAPI application entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
└── .gitignore                      # Git ignore rules
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Ollama** installed: https://ollama.ai
  - Download and install Ollama
  - Pull a model: `ollama pull mistral` (or `ollama pull llama2`)

> **⚠️ Windows ARM System?** If you're on ARM and having dependency issues, see [DOCKER.md](DOCKER.md) for containerized setup instead!

### Installation

1. **Clone and navigate to project:**
   ```bash
   cd c:\Dev\github-repos-beingageek\llm-rag-app
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Mac/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment (optional):**
   ```bash
   cp .env.example .env
   # Edit .env if needed (defaults work for local Ollama)
   ```

### Running the Application

1. **Start Ollama (if not already running):**
   ```bash
   ollama serve
   ```
   This runs on `http://localhost:11434`

2. **Ensure model is available:**
   ```bash
   ollama pull mistral  # Download if needed (~4GB, one-time)
   ```

3. **Start the API:**
   ```bash
   python main.py
   ```
   Or with uvicorn directly:
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

4. **Access API documentation:**
   - Interactive docs: http://localhost:8000/docs
   - Alternative docs: http://localhost:8000/redoc

### Running with Docker *(Recommended for ARM systems)*

If you're on Windows ARM or prefer containerization:

```bash
# Make sure Ollama is running first
ollama serve

# In another terminal, run with Docker Compose:
docker-compose up --build

# Access at http://localhost:8000/docs
```

See [DOCKER.md](DOCKER.md) for detailed Docker setup, troubleshooting, and production considerations.

---

## 💻 API Endpoints

### 1. Upload Document
```bash
POST /upload
```
Upload a PDF document for RAG.

**Implementation Details:**
- Parses PDF and extracts text
- Applies chunking strategy (512 tokens, 128 overlap)
- Generates embeddings for each chunk
- Stores in Chroma with metadata

**Response includes:**
- `doc_id` - Unique document ID for reference
- `num_chunks` - Total chunks created from PDF

**Example (using cURL):**
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@appliance_manual.pdf"
```

---

### 2. Query RAG System
```bash
POST /query
```
Ask a question; RAG retrieves relevant context and generates answer.

**Learning Point:** This endpoint shows the complete RAG pipeline in action.

**Request:**
```json
{
  "question": "What is the warranty period?",
  "top_k": 5,
  "model": "mistral"
}
```

**Response includes:**
- `answer` - Generated response from LLM
- `retrieved_chunks` - Ranked list of similar chunks (with similarity scores)
- `context_used` - **The exact prompt sent to Ollama** (see how RAG works!)
- `model_used` - Which model was used

**Example:**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I operate this appliance?", "top_k": 5}'
```

---

### 3. List All Documents
```bash
GET /documents
```
Returns all uploaded documents with metadata.

**Response:**
```json
{
  "documents": [
    {
      "doc_id": "abc-123",
      "doc_name": "washer_manual.pdf",
      "num_chunks": 15
    }
  ],
  "total_documents": 1
}
```

---

### 4. Get Document Details
```bash
GET /documents/{doc_id}
```
Retrieve all chunks of a specific document.

**Response includes:**
- `num_chunks` - Total chunks
- `chunks` - Array of chunk text with metadata (page number, index)

---

### 5. Delete Document
```bash
DELETE /documents/{doc_id}
```
Remove a document and all its chunks from vector database.

---

### 6. Health Check
```bash
GET /health
```
Check Ollama and Chroma connectivity.

---

## 📚 Key Learning Concepts

### 1. **Chunking Strategy** (src/services/pdf_processor.py)

**Why it matters:** How you split documents affects retrieval quality.

**Implementation:** Sliding window with overlap
- **Chunk Size:** 512 tokens (~2000 characters)
- **Overlap:** 128 tokens (~512 characters)
- **Benefit:** Preserves context across boundaries

**Learn:** Experiment with different chunk sizes and see how it affects query results.

### 2. **Embeddings** (src/services/embedding_service.py)

**Why it matters:** Embeddings capture semantic meaning, enabling similarity search.

**Implementation:** 
- Model: `all-MiniLM-L6-v2` (384 dimensions)
- ~384MB model size
- All-local, no API calls
- Deterministic (same text = same embedding)

**Learn:** 
```python
# Similar texts get high similarity
"washing machine operation" vs "how to use the washer" → ~0.95 similarity
"washing machine operation" vs "cooking pasta" → ~0.15 similarity
```

### 3. **Vector Storage** (Chroma)

**Why it matters:** Enables fast similarity search across thousands of chunks.

**Implementation:**
- Persistent storage in `data/chroma_db/`
- Metadata tags: `doc_id`, `doc_name`, `chunk_idx`, `page_num`
- Cosine distance for similarity
- Survives API restarts

**Learn:** See how metadata enables filtering and document tracking.

### 4. **Retrieval** (RAGService.retrieve_relevant_chunks)

**Why it matters:** Finds context without keyword matching.

**Process:**
1. Embed query
2. Find top-k similar embeddings (cosine similarity)
3. Return with scores (0-1, higher = more similar)

**Learn:** Compare answers with different `top_k` values:
```python
top_k=3   # Fewer chunks, faster, less context
top_k=10  # More chunks, slower, richer context
```

### 5. **Prompt Construction** (RAGService.build_rag_prompt)

**Why it matters:** How context is formatted affects LLM output quality.

**Template:**
```
You are a helpful assistant. Use the provided context to answer accurately.

CONTEXT:
[Document 1: filename.pdf]
[Chunk text with similarity score]

[Document 2: another_file.pdf]
[Chunk text with similarity score]

QUESTION:
{user_question}

ANSWER:
```

**Learn:** See the exact prompt in the response! Modify and test different templates.

### 6. **Complete RAG Pipeline** (RAGService.query_rag)

**Full flow visible in response:**
1. Which chunks were retrieved (and why - similarity score)
2. How they were formatted into the prompt
3. What answer the LLM generated
4. Which model was used

**Learn:** Experiment with:
- Different documents
- Various questions
- Different LLM models
- Modified chunk sizes
- Different retrieval counts

---

## 🧪 Testing

Run the test suite to verify each component:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_pdf_processor.py -v

# Run with coverage
pytest --cov=src
```

**Tests cover:**
- ✅ Chunking strategy and token estimation
- ✅ Embedding generation and similarity
- ✅ RAG pipeline orchestration
- ✅ Document storage/retrieval
- ✅ Prompt construction

---

## 🔧 Configuration

Edit `src/core/config.py` to experiment:

```python
CHUNK_SIZE = 512           # Increase for longer context, decrease for granularity
CHUNK_OVERLAP = 128        # Increase to preserve more boundary context
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Other options below
RETRIEVAL_TOP_K = 5        # Increase for richer context
OLLAMA_MODEL = "mistral"   # Change to "llama2", "neural-chat", etc.
```

**Other embedding models** (slower but better accuracy):
```python
EMBEDDING_MODEL = "all-mpnet-base-v2"     # Larger (420MB), more accurate
EMBEDDING_MODEL = "all-mini-lm-l6-v2"    # Tiny (22MB), faster, less accurate
```

---

## 🎓 Learning Exercises

1. **Chunking Impact:**
   - Upload same PDF with different `CHUNK_SIZE` values
   - Run same query, compare results
   - Observe how chunk boundaries affect answer quality

2. **Embedding Quality:**
   - Look at similarity scores in responses
   - Are high-scored chunks actually relevant?
   - Try different models: `all-MiniLM-L6-v2` vs `all-mpnet-base-v2`

3. **Retrieval Strategy:**
   - Query with `top_k=2` (minimal context)
   - Query with `top_k=10` (rich context)
   - Observe how context count affects LLM quality

4. **Different LLM Models:**
   - Compare responses from `mistral` vs `llama2`
   - Change temperature for creativity: `"temperature": 0.1` vs `0.9`
   - See how different LLMs interpret the same context

5. **Edge Cases:**
   - Query before uploading documents
   - Upload malformed PDFs
   - Very long documents (>100 pages)
   - Queries in different languages

---

## 🐛 Troubleshooting

### "Ollama service not available"
```
Error: Cannot connect to Ollama at http://localhost:11434
```
**Solution:**
- Ensure Ollama is running: `ollama serve`
- Check it's accessible: `curl http://localhost:11434/api/tags`

### "No relevant chunks found"
**Possible causes:**
- Document not uploaded yet
- Query too different from document content
- Embedding model not capturing semantics

**Solutions:**
- Verify document uploaded: `GET /documents`
- Try different queries
- Check chunk content: `GET /documents/{doc_id}`

### Large memory usage
**Solution:**
- Reduce `CHUNK_SIZE` (fewer tokens kept in memory)
- Reduce `RETRIEVAL_TOP_K` (fewer chunks retrieved)
- Use smaller embedding model

### Slow first request
**Reason:** Models are downloaded on first use (~400MB for embeddings).  
**Solution:** Just the first request is slow; subsequent requests are fast.

---

## 📖 Resources

- **RAG Paper:** https://arxiv.org/abs/2005.11401 (original RAG concept)
- **Ollama:** https://ollama.ai
- **Chroma:** https://www.trychroma.com
- **Sentence Transformers:** https://www.sbert.net
- **FastAPI:** https://fastapi.tiangolo.com

---

## 📝 Next Steps

After learning the basics:

1. **Production Hardening:**
   - Add authentication/authorization
   - Implement rate limiting
   - Add monitoring/logging

2. **Advanced Features:**
   - Multi-document queries
   - Query result reranking
   - Streaming responses
   - Feedback loop (user ratings)

3. **Optimization:**
   - Larger embedding models for better retrieval
   - GPT-3.5/4 APIs for better generation
   - Hybrid keyword + semantic search
   - Document summarization before embedding

---

## 📄 License

Educational use.

---

**Happy Learning! 🎓**

This project is designed to teach RAG from first principles—every line is transparent, and the API responses show exactly how RAG works.
