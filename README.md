# Advanced RAG with SQL and Web Search

An advanced document processing system that can handle both structured (CSV, Excel, SQL) and unstructured (PDF, TXT, DOCX) documents. The system uses RAG (Retrieval-Augmented Generation) for unstructured documents, SQL for structured data, and falls back to web search when needed.

## Features

- **Document Processing**: Supports multiple document types (CSV, Excel, SQL, PDF, TXT, DOCX)
- **Structured Data Handling**: SQL querying for structured data
- **Unstructured Data Handling**: RAG pipeline for PDFs, TXT, and DOCX files
- **Web Search Fallback**: Automatically falls back to web search when needed
- **Source Attribution**: Shows sources for all answers
- **RESTful API**: Easy integration with any frontend

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- Groq API key (for LLM)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ADVRAG
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   cd Demo/backend
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   Create a `.env` file in the `backend` directory with your API key:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Running the Application

1. Start the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```

2. The API will be available at `http://localhost:8000`

3. Access the API documentation at `http://localhost:8000/docs`

## API Endpoints

### Upload a Document
- **POST** `/upload`
  - Upload a document (structured or unstructured)
  - Returns document ID and metadata

### Query a Document
- **POST** `/query`
  - Query a document or use web search
  - Request body:
    ```json
    {
      "query": "Your question here",
      "document_id": "optional-document-id",
      "use_web_search": false
    }
    ```

### List All Documents
- **GET** `/documents`
  - List all uploaded documents

### Get Document Details
- **GET** `/documents/{document_id}`
  - Get information about a specific document

## Project Structure

```
ADVRAG/
├── Demo/
│   ├── backend/
│   │   ├── app.py               # Main FastAPI application
│   │   ├── document_processor.py # Document processing utilities
│   │   ├── rag_service.py       # RAG implementation
│   │   ├── web_search.py        # Web search functionality
│   │   └── requirements.txt     # Python dependencies
│   └── frontend/                # Frontend code (to be implemented)
└── README.md
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
