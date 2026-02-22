"""
Example usage of the LLM RAG API for learning purposes.

This script demonstrates how to:
1. Upload a PDF document
2. Query the RAG system
3. Inspect the retrieval results
4. Understand the prompt construction
"""

import requests
import json
from pathlib import Path

# Configuration
API_BASE_URL = "http://localhost:8000"

# Color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.HEADER}{text}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.HEADER}{'='*60}{Colors.END}\n")


def print_section(text):
    print(f"\n{Colors.BOLD}{Colors.CYAN}➜ {text}{Colors.END}")
    print(f"{Colors.CYAN}{'-'*40}{Colors.END}")


def check_health():
    """Check if API and Ollama are running"""
    print_header("Health Check")
    
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        if response.status_code == 200:
            health = response.json()
            print(f"{Colors.GREEN}✓ API Status: {health['status']}{Colors.END}")
            print(f"  • Ollama: {health['components']['ollama']}")
            print(f"  • Chroma: {health['components']['chroma']}")
            print(f"  • Documents: {health['documents']}")
            return True
        else:
            print(f"{Colors.RED}✗ API returned status {response.status_code}{Colors.END}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"{Colors.RED}✗ Cannot connect to API at {API_BASE_URL}{Colors.END}")
        print("   Make sure the API is running: python main.py")
        return False
    except Exception as e:
        print(f"{Colors.RED}✗ Error: {str(e)}{Colors.END}")
        return False


def upload_document_example():
    """Example: Upload a test PDF"""
    print_header("Example 1: Upload Document")
    
    # For this example, we'll create a simple text file to demonstrate
    # In real use, you'd upload an actual PDF
    
    print("This example would upload a PDF like:")
    print(f"{Colors.BLUE}curl -X POST 'http://localhost:8000/upload' -F 'file=@appliance_manual.pdf'{Colors.END}")
    
    print("\nDocuments are processed as follows:")
    print(" 1. Extract text from PDF")
    print(" 2. Split into chunks (512 tokens, 128 overlap)")
    print(" 3. Generate embedding for each chunk")
    print(" 4. Store in Chroma with metadata tags")
    
    print(f"\n{Colors.YELLOW}To test this, prepare a PDF and use the API docs:{Colors.END}")
    print(f"  → http://localhost:8000/docs")
    print(f"  → Click 'Try it out' on /upload endpoint")


def query_documents_example():
    """Example: Query the RAG system"""
    print_header("Example 2: Query RAG System")
    
    # Check if documents exist
    try:
        docs_response = requests.get(f"{API_BASE_URL}/documents")
        docs = docs_response.json()
        
        if docs['total_documents'] == 0:
            print(f"{Colors.RED}No documents uploaded yet.{Colors.END}")
            print("\nTo test queries:")
            print("1. Upload a PDF via /upload endpoint")
            print("2. Come back to /query endpoint")
            return
        
        print(f"✓ {docs['total_documents']} document(s) available")
        print_section("Available Documents")
        for doc in docs['documents']:
            print(f"  • {doc['doc_name']}: {doc['num_chunks']} chunks")
        
        # Example query
        print_section("Example Query")
        query = "How do I use this appliance?"
        print(f"Question: {Colors.BLUE}{query}{Colors.END}")
        
        print("\nThis will:")
        print(" 1. Convert question to embedding")
        print(" 2. Find top-5 similar chunks from documents")
        print(" 3. Build RAG prompt with context")
        print(" 4. Query Ollama with the prompt")
        print(" 5. Return answer with retrieved context")
        
        print(f"\n{Colors.YELLOW}Try it via API:{Colors.END}")
        print("POST /query")
        print(json.dumps({"question": query, "top_k": 5}, indent=2))
        
    except Exception as e:
        print(f"{Colors.RED}Error: {str(e)}{Colors.END}")


def list_documents():
    """Example: List all documents"""
    print_header("Example 3: List Documents")
    
    try:
        response = requests.get(f"{API_BASE_URL}/documents")
        docs = response.json()
        
        if docs['total_documents'] == 0:
            print(f"{Colors.YELLOW}No documents uploaded yet.{Colors.END}")
            return
        
        print(f"Total documents: {Colors.BOLD}{docs['total_documents']}{Colors.END}\n")
        
        for doc in docs['documents']:
            print(f"{Colors.GREEN}✓{Colors.END} {doc['doc_name']}")
            print(f"   ID: {doc['doc_id']}")
            print(f"   Chunks: {doc['num_chunks']}")
            print()
    
    except Exception as e:
        print(f"{Colors.RED}Error: {str(e)}{Colors.END}")


def get_document_details(doc_id):
    """Example: Get specific document chunks"""
    print_header(f"Example 4: Document Details ({doc_id[:8]}...)")
    
    try:
        response = requests.get(f"{API_BASE_URL}/documents/{doc_id}")
        
        if response.status_code == 404:
            print(f"{Colors.RED}Document not found{Colors.END}")
            return
        
        doc = response.json()
        print(f"Total chunks: {Colors.BOLD}{doc['num_chunks']}{Colors.END}\n")
        
        print("First 3 chunks:")
        for i, chunk in enumerate(doc['chunks'][:3]):
            print(f"\n{Colors.CYAN}Chunk {chunk['idx']}{Colors.END} (page {chunk['page_num']}):")
            print(f"  {chunk['text'][:150]}...")
    
    except Exception as e:
        print(f"{Colors.RED}Error: {str(e)}{Colors.END}")


def demonstrate_rag_concepts():
    """Explain RAG concepts with learning points"""
    print_header("Understanding RAG Concepts")
    
    concepts = [
        ("1. Chunking", 
         "How documents are split for indexing\n"
         "   • Improves retrieval granularity\n"
         "   • Overlap preserves context\n"
         "   • Current: 512 tokens, 128 token overlap"),
        
        ("2. Embeddings",
         "Convert chunks to semantic vectors\n"
         "   • 384-dimensional vectors\n"
         "   • Enables similarity search\n"
         "   • No API calls, runs locally"),
        
        ("3. Retrieval",
         "Find most relevant chunks for a query\n"
         "   • Cosine similarity search\n"
         "   • Returns top-k chunks with scores\n"
         "   • Query embedding compared to stored embeddings"),
        
        ("4. Context Assembly",
         "Format chunks into the LLM prompt\n"
         "   • Template: Context + Question\n"
         "   • Includes document metadata\n"
         "   • Transparency: you see the exact prompt"),
        
        ("5. Generation",
         "LLM generates answer using context\n"
         "   • Uses Ollama locally\n"
         "   • No external API calls\n"
         "   • Context guides the answer"),
    ]
    
    for title, description in concepts:
        print(f"\n{Colors.BOLD}{Colors.BLUE}{title}{Colors.END}")
        print(description)


def main():
    """Main example runner"""
    print(f"\n{Colors.BOLD}{Colors.GREEN}")
    print("╔════════════════════════════════════════════════════════╗")
    print("║         LLM RAG API - Learning Examples                ║")
    print("╚════════════════════════════════════════════════════════╝")
    print(Colors.END)
    
    # Check API health
    if not check_health():
        print(f"\n{Colors.RED}API is not accessible. Please start it with: python main.py{Colors.END}")
        return
    
    # Run examples
    demonstrate_rag_concepts()
    upload_document_example()
    query_documents_example()
    list_documents()
    
    # Try to get first document's details if available
    try:
        response = requests.get(f"{API_BASE_URL}/documents")
        docs = response.json()
        if docs['total_documents'] > 0:
            get_document_details(docs['documents'][0]['doc_id'])
    except:
        pass
    
    print_header("Next Steps")
    print("1. Open http://localhost:8000/docs in your browser")
    print("2. Upload a PDF document (try with appliance manuals or warranty docs)")
    print("3. Make queries and observe:")
    print("   • Which chunks were retrieved (similarity scores)")
    print("   • The exact prompt sent to the LLM")
    print("   • How RAG improves answer quality")
    print("\nHappy learning! 📚")


if __name__ == "__main__":
    main()
