#!/bin/bash
# Quick start script for LLM RAG API

echo "================================"
echo "LLM RAG API - Quick Start"
echo "================================"

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python not found. Please install Python 3.10+"
    exit 1
fi

echo "✅ Python found"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt -q

# Check Ollama connection
echo ""
echo "🔍 Checking Ollama connection..."
if curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "✅ Ollama is running at http://localhost:11434"
else
    echo "⚠️  Ollama not detected at http://localhost:11434"
    echo "   Please start Ollama in another terminal: ollama serve"
    echo "   And pull a model: ollama pull mistral"
fi

# Run tests
echo ""
read -p "Run tests? (y/n) " -n 1 -r
echo 
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🧪 Running tests..."
    pytest -v
fi

# Start API
echo ""
echo "🚀 Starting LLM RAG API..."
echo "📖 API docs available at: http://localhost:8000/docs"
echo ""
python main.py
