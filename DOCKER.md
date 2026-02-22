# Docker Setup & Troubleshooting

## 🐳 Running with Docker

This project can run in a Docker container, which is especially useful for Windows ARM systems where some dependencies may have installation issues.

### Prerequisites

1. **Docker Desktop** installed: https://www.docker.com/products/docker-desktop
   - Should automatically detect and support your ARM system
   - Version 4.0+

2. **Ollama** still running on host:
   ```bash
   ollama serve
   ```

### Option 1: Using Docker Compose (Recommended)

**Simplest approach - one command:**

```bash
cd c:\Dev\github-repos-beingageek\llm-rag-app

# Build and run
docker-compose up --build

# Or just run if already built
docker-compose up

# Stop with Ctrl+C
# Clean up containers
docker-compose down
```

**What happens:**
- Builds Docker image from Dockerfile
- Starts container on port 8000
- Mounts `data/` directory for persistence
- Connects to Ollama on your host machine
- Auto-restarts on failure

**Access the API:**
- http://localhost:8000/docs (Swagger UI)
- http://localhost:8000/redoc (ReDoc)

### Option 2: Manual Docker Commands

**Build image:**
```bash
docker build -t llm-rag-api .
```

**Run container:**
```bash
docker run -d `
  --name llm-rag-api `
  -p 8000:8000 `
  -v $(pwd)/data/chroma_db:/app/data/chroma_db `
  -v $(pwd)/data/uploads:/app/data/uploads `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -e OLLAMA_MODEL=mistral `
  llm-rag-api
```

**View logs:**
```bash
docker logs llm-rag-api -f
```

**Stop container:**
```bash
docker stop llm-rag-api
docker rm llm-rag-api
```

---

## 🔌 Connecting to Ollama

### Key Configuration

The Docker container needs to connect to Ollama on your host machine:

```yaml
environment:
  - OLLAMA_BASE_URL=http://host.docker.internal:11434
```

**Why `host.docker.internal`?**
- On Windows and Mac, Docker Desktop provides this special hostname
- Points from container to host machine (where Ollama runs)
- On Linux, this may not work—use `OLLAMA_BASE_URL=http://172.17.0.1:11434` instead

### Verify Connection

Inside the container:
```bash
docker exec llm-rag-api curl http://host.docker.internal:11434/api/tags
```

Should return list of available Ollama models.

---

## 💾 Data Persistence

The `docker-compose.yml` mounts volumes so data survives container restarts:

```yaml
volumes:
  - ./data/chroma_db:/app/data/chroma_db    # Vector database
  - ./data/uploads:/app/data/uploads        # Uploaded PDFs
```

**What this means:**
- Documents uploaded to the API are saved on your host
- Chroma database persists between container restarts
- You can delete and recreate container without losing data
- Data is in `./data/` directory on your host

---

## 🛠️ Troubleshooting

### "Cannot connect to Ollama"

**Check if Ollama is running:**
```bash
ollama ps
# or
curl http://localhost:11434/api/tags
```

**Known Issues:**
1. **Windows Firewall** - May block container → host communication
   - Solution: Add Docker to Windows Firewall exceptions
   
2. **Ollama on non-standard port** - If you changed Ollama port:
   ```bash
   docker-compose down
   # Edit docker-compose.yml: change OLLAMA_BASE_URL
   docker-compose up
   ```

3. **WSL2 networking** - Ensure WSL2 is enabled in Docker Desktop settings

### Container keeps restarting

**Check logs:**
```bash
docker logs llm-rag-api
```

**Common causes:**
- Missing Ollama connection
- Port 8000 already in use
- Insufficient disk space for Chroma

### Cannot access API on http://localhost:8000

**Verify container is running:**
```bash
docker ps | grep llm-rag-api
```

**Force rebuild:**
```bash
docker-compose down
docker-compose up --build
```

---

## 📦 Docker Image Details

**Base image:** `python:3.11-slim`
- Small (~140MB), works well on ARM
- Includes essential build tools

**Installed packages:** (from requirements.txt)
- FastAPI & Uvicorn
- pdfplumber (PDF parsing)
- chromadb (Vector store)
- sentence-transformers (Embeddings)
- requests (HTTP client)

**Size:**
- Base image: ~140MB
- Final image: ~1.5GB (includes ML models downloaded at runtime)

---

## 🚀 Production Considerations

For production deployment:

1. **Environment file:**
   ```bash
   # Create .env
   OLLAMA_BASE_URL=http://ollama-service:11434  # If using docker service
   OLLAMA_MODEL=mistral
   API_PORT=8000
   API_RELOAD=False
   ```

2. **Multi-container setup:**
   ```yaml
   services:
     rag-api:
       # ... RAG API config
     ollama:
       image: ollama/ollama:latest
       # ... Ollama service
   ```

3. **Resource limits:**
   ```yaml
   services:
     rag-api:
       deploy:
         resources:
           limits:
             cpus: '2'
             memory: 4G
           reservations:
             cpus: '1'
             memory: 2G
   ```

4. **Logging:**
   ```yaml
   services:
     rag-api:
       logging:
         driver: "json-file"
         options:
           max-size: "10m"
           max-file: "3"
   ```

---

## 📝 Tips

1. **Fast startup (for testing):**
   ```bash
   docker-compose up --no-build
   ```

2. **Rebuild without cache:**
   ```bash
   docker-compose up --build --no-cache
   ```

3. **Run single command in container:**
   ```bash
   docker-compose exec rag-api python -m pytest
   ```

4. **Interactive shell in container:**
   ```bash
   docker-compose exec rag-api /bin/bash
   ```

5. **View real-time logs:**
   ```bash
   docker-compose logs -f rag-api
   ```

---

## ✨ Summary

**For Windows ARM system, Docker is ideal because:**
- ✅ Avoids ARM-specific dependency issues
- ✅ Consistent environment across restarts
- ✅ Easy to manage (one command to start/stop)
- ✅ Data persists via volumes
- ✅ Simple to scale if needed

**Quick start:**
```bash
docker-compose up --build
# Then: http://localhost:8000/docs
```

That's it! Docker handles everything.
