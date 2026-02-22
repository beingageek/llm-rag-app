@echo off
REM Quick start script for LLM RAG API (Windows)

echo.
echo ================================
echo LLM RAG API - Quick Start
echo ================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo X Python not found. Please install Python 3.10+
    exit /b 1
)

echo + Python found
echo.

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo + Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo + Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo + Installing dependencies...
pip install -r requirements.txt -q

REM Check Ollama connection
echo.
echo + Checking Ollama connection...
curl -s http://localhost:11434/api/tags >nul 2>&1
if %errorlevel% equ 0 (
    echo + Ollama is running at http://localhost:11434
) else (
    echo ! Ollama not detected at http://localhost:11434
    echo   Please start Ollama in another terminal: ollama serve
    echo   And pull a model: ollama pull mistral
)

echo.
echo === Starting LLM RAG API ===
echo ! API docs available at: http://localhost:8000/docs
echo.

python main.py
