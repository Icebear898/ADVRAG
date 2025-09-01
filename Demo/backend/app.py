import os
import sqlite3
import pandas as pd
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from textwrap import dedent
from typing import Any, Dict, List, Optional
import tempfile
import base64
import uuid

from fastapi import FastAPI, UploadFile, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# CrewAI & LangChain imports
from crewai import Agent, Crew, Process, Task
from crewai_tools import tool
from langchain.schema.output import LLMResult
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.tools.sql_database.tool import (
    InfoSQLDatabaseTool,
    ListSQLDatabaseTool,
    QuerySQLCheckerTool,
    QuerySQLDataBaseTool,
)
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# For data profiling
from ydata_profiling import ProfileReport

# Custom modules
from document_processor import DocumentProcessor, DocumentType
from rag_service import RAGService, RAGConfig
from web_search import WebSearchService

from dotenv import load_dotenv
load_dotenv()

# ==========================
# Global state and configurations
# ==========================
CURRENT_DB_PATH = None
db = None
DOCUMENT_STORE = {}

# Initialize services
rag_service = RAGService()
web_search_service = WebSearchService()
document_processor = DocumentProcessor()

# LLM for general question answering
llm = ChatGroq(
    temperature=0,
    model_name="llama3-70b-8192"
)

# Prompt templates
RAG_PROMPT_TEMPLATE = """
You are a helpful AI assistant. Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}
Answer:
"""

GENERAL_QA_PROMPT = """
You are a helpful AI assistant. Answer the following question based on your knowledge.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Question: {question}
Answer:
"""

# ==========================
# Pydantic Models
# ==========================
class QueryRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    use_web_search: bool = False

class DocumentResponse(BaseModel):
    document_id: str
    document_type: str
    metadata: dict = Field(default_factory=dict)

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]] = Field(default_factory=list)
    source_type: str = "document"  # document, web, or knowledge

# ==========================
# FastAPI setup
# ==========================
app = FastAPI(
    title="Advanced RAG with SQL and Web Search API",
    description="An API that handles both structured (SQL) and unstructured (RAG) document queries with web search fallback"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# Logging handler
# ==========================
@dataclass
class Event:
    event: str
    timestamp: str
    text: str

def _current_time() -> str:
    return datetime.now(timezone.utc).isoformat()

class LLMCallbackHandler(BaseCallbackHandler):
    def __init__(self, log_path: Path):
        self.log_path = log_path

    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any):
        assert len(prompts) == 1
        event = Event(event="llm_start", timestamp=_current_time(), text=prompts[0])
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event)) + "\n")

    def on_llm_end(self, response: LLMResult, **kwargs: Any):
        generation = response.generations[-1][-1].message.content
        event = Event(event="llm_end", timestamp=_current_time(), text=generation)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event)) + "\n")

# ==========================
# Helper Functions
# ==========================
def generate_document_id() -> str:
    """Generate a unique document ID"""
    return str(uuid.uuid4())

def get_answer_from_llm(prompt_template: str, **kwargs) -> str:
    """Get answer from LLM using the provided prompt template"""
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=list(kwargs.keys())
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(**kwargs)

def process_structured_query(query: str, db_path: str) -> QueryResponse:
    """Process query against a structured database"""
    # This is a simplified version - you would integrate with your existing SQL agent
    try:
        # Your existing SQL query processing logic here
        answer = "Answer from SQL agent"  # Replace with actual SQL agent call
        return QueryResponse(answer=answer, source_type="document")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing SQL query: {str(e)}")

def process_unstructured_query(query: str, document_id: str) -> QueryResponse:
    """Process query against an unstructured document using RAG"""
    if document_id not in DOCUMENT_STORE:
        raise HTTPException(status_code=404, detail="Document not found")
    
    document_info = DOCUMENT_STORE[document_id]
    if document_info["type"] != "unstructured":
        raise HTTPException(status_code=400, detail="Document is not an unstructured document")
    
    # Get relevant context from RAG
    context = rag_service.get_relevant_context(query, document_info["vector_store_path"])
    
    # Generate answer using LLM
    answer = get_answer_from_llm(
        RAG_PROMPT_TEMPLATE,
        context=context,
        question=query
    )
    
    return QueryResponse(
        answer=answer,
        sources=[{"content": context, "type": "document_chunk"}],
        source_type="document"
    )

def process_web_search(query: str) -> QueryResponse:
    """Process query using web search"""
    search_results = web_search_service.search(query)
    formatted_results = web_search_service.format_search_results(search_results)
    
    # Generate answer using LLM with web results as context
    answer = get_answer_from_llm(
        RAG_PROMPT_TEMPLATE if search_results else GENERAL_QA_PROMPT,
        context=formatted_results if search_results else "No web results found.",
        question=query
    )
    
    return QueryResponse(
        answer=answer,
        sources=[{"title": r.title, "url": r.link, "snippet": r.snippet} for r in search_results],
        source_type="web"
    )

# ==========================
# Tools (dynamic db binding)
# ==========================
def build_tools():
    global db
    @tool("list_tables")
    def list_tables() -> str:
        """List all tables in the database."""
        return ListSQLDatabaseTool(db=db).invoke("")

    @tool("tables_schema")
    def tables_schema(tables: str) -> str:
        """Get the schema of specified tables."""
        tool = InfoSQLDatabaseTool(db=db)
        return tool.invoke(tables)

    @tool("execute_sql")
    def execute_sql(sql_query: str) -> str:
        """Execute a SQL query against the database and return results."""
        return QuerySQLDataBaseTool(db=db).invoke(sql_query)

    @tool("check_sql")
    def check_sql(sql_query: str) -> str:
        """Check if a SQL query is valid and safe to execute."""
        return QuerySQLCheckerTool(db=db, llm=llm).invoke({"query": sql_query})

    return [list_tables, tables_schema, execute_sql, check_sql]

# ==========================
# Helper Functions
# ==========================
def is_data_extraction_query(query: str) -> bool:
    """Detect if the query is asking for raw data extraction."""
    data_extraction_keywords = [
        "show", "display", "list", "get", "select", 
        "rows", "columns", "table", "data", "dataset",
        "top", "first", "last", "sample", "example"
    ]
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in data_extraction_keywords)

# ==========================
# Agents setup
# ==========================
def build_data_extraction_crew():
    """Build a crew specifically for data extraction queries."""
    tools = build_tools()
    
    sql_dev = Agent(
        role="Senior Database Developer",
        goal="Construct and execute SQL queries based on a request and return structured data",
        backstory="You are an experienced SQL expert who specializes in data extraction and formatting.",
        llm=llm,
        tools=tools,
        allow_delegation=False,
    )
    
    extract_data = Task(
        description="Extract data that is required for the query {query}. Return the raw data in a structured format.",
        expected_output="A structured representation of the data with column names and values",
        agent=sql_dev,
    )
    
    crew = Crew(
        agents=[sql_dev],
        tasks=[extract_data],
        process=Process.sequential,
        verbose=2,
        memory=False,
        output_log_file="crew.log",
    )
    
    return crew

def build_analysis_crew():
    """Build a crew for analytical queries."""
    tools = build_tools()

    sql_dev = Agent(
        role="Senior Database Developer",
        goal="Construct and execute SQL queries based on a request",
        backstory="You are an experienced SQL expert.",
        llm=llm,
        tools=tools,
        allow_delegation=False,
    )

    data_analyst = Agent(
        role="Senior Data Analyst",
        goal="Analyze the data returned from SQL queries",
        backstory="You analyze datasets and explain insights.",
        llm=llm,
        allow_delegation=False,
    )

    report_writer = Agent(
        role="Senior Report Editor",
        goal="Summarize the analysis into a clear executive summary",
        backstory="Your writing is concise and impactful.",
        llm=llm,
        allow_delegation=False,
    )

    extract_data = Task(
        description="Extract data that is required for the query {query}.",
        expected_output="Database result for the query",
        agent=sql_dev,
    )

    analyze_data = Task(
        description="Analyze the data from the database and write an analysis for {query}.",
        expected_output="Detailed analysis text",
        agent=data_analyst,
        context=[extract_data],
    )

    write_report = Task(
        description="Write an executive summary of the report from the analysis (under 100 words).",
        expected_output="Markdown report",
        agent=report_writer,
        context=[analyze_data],
    )

    crew = Crew(
        agents=[sql_dev, data_analyst, report_writer],
        tasks=[extract_data, analyze_data, write_report],
        process=Process.sequential,
        verbose=2,
        memory=False,
        output_log_file="crew.log",
    )

    return crew

# ==========================
# API Endpoints
# ==========================
@app.post("/upload", response_model=DocumentResponse)
async def upload_file(file: UploadFile):
    """Upload a document (structured or unstructured)"""
    try:
        # Save the uploaded file
        file_path, file_type = await document_processor.save_uploaded_file(file)
        
        # Generate a unique document ID
        doc_id = generate_document_id()
        
        # Process based on document type
        if file_type in [DocumentType.CSV, DocumentType.EXCEL, DocumentType.SQL]:
            # Process structured data
            doc_info = document_processor.process_structured_data(file_path, file_type)
            doc_info["type"] = "structured"
            doc_info["path"] = file_path
            
        else:  # Unstructured data (PDF, TXT, DOCX)
            # Process unstructured data
            text = document_processor.process_unstructured_data(file_path, file_type)
            doc_info = {
                "type": "unstructured",
                "path": file_path,
                "text": text,
                "file_type": file_type.value,
                "original_filename": file.filename
            }
            
            # Create vector store for the document
            store_name = f"doc_{doc_id}"
            documents = rag_service.chunk_document(text, {"source": file.filename})
            vector_store_path = rag_service.create_vector_store(documents, store_name)
            doc_info["vector_store_path"] = store_name
        
        # Store document info
        DOCUMENT_STORE[doc_id] = doc_info
        
        return {
            "document_id": doc_id,
            "document_type": doc_info["type"],
            "metadata": {k: v for k, v in doc_info.items() if k not in ["type", "path", "vector_store_path"]}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """Query a document or use web search"""
    try:
        # If document_id is provided, use it
        if request.document_id:
            if request.document_id not in DOCUMENT_STORE:
                raise HTTPException(status_code=404, detail="Document not found")
                
            doc_info = DOCUMENT_STORE[request.document_id]
            
            # Route to appropriate processor based on document type
            if doc_info["type"] == "structured":
                return process_structured_query(request.query, doc_info["path"])
            else:
                # For unstructured documents, ensure vector store exists
                if "vector_store_path" not in doc_info:
                    # Try to create vector store if it doesn't exist
                    if "text" in doc_info:
                        store_name = f"doc_{request.document_id}"
                        documents = rag_service.chunk_document(
                            doc_info["text"], 
                            {"source": doc_info.get("original_filename", "unknown")}
                        )
                        vector_store_path = rag_service.create_vector_store(documents, store_name)
                        doc_info["vector_store_path"] = store_name
                        DOCUMENT_STORE[request.document_id] = doc_info
                    else:
                        raise HTTPException(status_code=400, detail="Document text not found")
                
                return process_unstructured_query(request.query, request.document_id)
                
        # If no document_id but web search is enabled
        elif request.use_web_search:
            return process_web_search(request.query)
            
        # Otherwise, just use the LLM with its general knowledge
        else:
            answer = get_answer_from_llm(GENERAL_QA_PROMPT, question=request.query)
            return QueryResponse(answer=answer, source_type="knowledge")
            
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()  # This will print the full traceback to the console
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/documents", response_model=List[Dict[str, Any]])
async def list_documents():
    """List all uploaded documents"""
    return [
        {"document_id": doc_id, **doc_info}
        for doc_id, doc_info in DOCUMENT_STORE.items()
    ]

@app.get("/documents/{document_id}", response_model=Dict[str, Any])
async def get_document(document_id: str):
    """Get information about a specific document"""
    if document_id not in DOCUMENT_STORE:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return {"document_id": document_id, **DOCUMENT_STORE[document_id]}

# Keep existing endpoints for backward compatibility
@app.post("/dataset-info")
async def get_dataset_info():
    # Your existing implementation
    pass

@app.post("/dataset-profile")
async def get_dataset_profile():
    # Your existing implementation
    pass

@app.post("/dataset-sample")
async def get_dataset_sample(rows: int = 10):
    # Your existing implementation
    pass

@app.post("/upload")
async def upload_file(file: UploadFile):
    """Upload a CSV, Excel, SQL, or SQLite DB file"""
    global CURRENT_DB_PATH, db

    file_ext = file.filename.split(".")[-1].lower()
    save_path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)

    with open(save_path, "wb") as f:
        f.write(await file.read())

    if file_ext == "csv":
        # Convert CSV to SQLite
        df = pd.read_csv(save_path)
        sqlite_path = save_path.replace(".csv", ".db")
        conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        df.to_sql("data", conn, if_exists="replace", index=False)
        conn.close()
        CURRENT_DB_PATH = sqlite_path
    elif file_ext in ["xlsx", "xls"]:
        # Convert Excel to SQLite
        df = pd.read_excel(save_path)
        sqlite_path = save_path.rsplit('.', 1)[0] + ".db"
        conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        df.to_sql("data", conn, if_exists="replace", index=False)
        conn.close()
        CURRENT_DB_PATH = sqlite_path
    elif file_ext == "sql":
        # Execute SQL file to create database
        sqlite_path = save_path.replace(".sql", ".db")
        conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        
        # Read and execute SQL file
        with open(save_path, 'r') as sql_file:
            sql_script = sql_file.read()
        
        # Split script into individual statements
        sql_commands = sql_script.split(';')
        
        for command in sql_commands:
            if command.strip():
                try:
                    conn.execute(command)
                except sqlite3.Error as e:
                    print(f"Error executing command: {e}")
        
        conn.commit()
        conn.close()
        CURRENT_DB_PATH = sqlite_path
    elif file_ext in ["db", "sqlite"]:
        CURRENT_DB_PATH = save_path
    else:
        return {"error": "Only CSV, Excel, SQL, or SQLite (.db) files are supported"}

    db = SQLDatabase.from_uri(f"sqlite:///{CURRENT_DB_PATH}")
    return {"message": f"Database loaded from {file.filename}", "db_path": CURRENT_DB_PATH}

class QueryRequest(BaseModel):
    query: str

import json
import ast
import re

# ... (previous imports and code)

@app.post("/query")
async def run_query(request: QueryRequest):
    """Run natural language query over uploaded DB"""
    global db
    if not db:
        return {"error": "No database uploaded yet. Please upload a CSV or DB first."}

    # Determine if this is a data extraction query
    if is_data_extraction_query(request.query):
        crew = build_data_extraction_crew()
    else:
        crew = build_analysis_crew()
    
    try:
        result = crew.kickoff(inputs={"query": request.query})
        
        # Try to parse any JSON in the result
        json_data = None
        
        # First, try to find JSON-like structures in the result
        try:
            # Look for array pattern
            array_match = re.search(r'\[.*\]', result, re.DOTALL)
            if array_match:
                array_str = array_match.group()
                # Try to parse as JSON first
                try:
                    json_data = json.loads(array_str)
                except json.JSONDecodeError:
                    # If JSON parsing fails, try to convert single quotes to double quotes
                    array_str = array_str.replace("'", '"')
                    try:
                        json_data = json.loads(array_str)
                    except json.JSONDecodeError:
                        # If that still fails, try using ast.literal_eval
                        try:
                            json_data = ast.literal_eval(array_str)
                        except (SyntaxError, ValueError):
                            pass
        except (AttributeError, Exception):
            pass
            
        response_data = {
            "query": request.query, 
            "result": str(result),
            "type": "data_extraction" if is_data_extraction_query(request.query) else "analysis"
        }
        
        if json_data:
            response_data["structured_data"] = json_data
            
        return response_data
        
    except Exception as e:
        return {"error": f"Error processing query: {str(e)}", "query": request.query}

@app.get("/dataset-info")
async def get_dataset_info():
    """Get information about the current dataset"""
    global db
    if not db:
        return {"error": "No database uploaded yet."}
    
    try:
        # Get table names
        tables = db.run("SELECT name FROM sqlite_master WHERE type='table';")
        
        # Get schema information for the first table
        table_name = tables.split('\n')[1] if '\n' in tables else "data"
        schema = db.run(f"PRAGMA table_info({table_name});")
        
        # Get row count
        row_count = db.run(f"SELECT COUNT(*) FROM {table_name};")
        
        return {
            "tables": tables,
            "schema": schema,
            "row_count": row_count,
            "table_name": table_name
        }
    except Exception as e:
        return {"error": f"Error getting dataset info: {str(e)}"}

@app.get("/dataset-profile")
async def get_dataset_profile():
    """Generate a pandas profile report for the dataset"""
    global db, CURRENT_DB_PATH
    if not db or not CURRENT_DB_PATH:
        return {"error": "No database uploaded yet."}
    
    try:
        # Connect to the SQLite database
        conn = sqlite3.connect(CURRENT_DB_PATH)
        
        # Get table names
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        if not tables:
            return {"error": "No tables found in the database."}
        
        # Use the first table
        table_name = tables[0][0]
        
        # Read data into pandas
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        
        # Generate profile report
        profile = ProfileReport(df, title="Dataset Profile Report", explorative=True)
        
        # Save to a temporary file
        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as tmp_file:
            profile.to_file(tmp_file.name)
            with open(tmp_file.name, 'r') as f:
                html_content = f.read()
        
        # Clean up
        os.unlink(tmp_file.name)
        conn.close()
        
        return {
            "profile_html": html_content,
            "table_name": table_name,
            "row_count": len(df),
            "column_count": len(df.columns)
        }
    except Exception as e:
        return {"error": f"Error generating profile: {str(e)}"}

@app.get("/dataset-sample/{rows}")
async def get_dataset_sample(rows: int = 10):
    """Get a sample of rows from the dataset"""
    global db, CURRENT_DB_PATH
    if not db or not CURRENT_DB_PATH:
        return {"error": "No database uploaded yet."}
    
    try:
        # Connect to the SQLite database
        conn = sqlite3.connect(CURRENT_DB_PATH)
        
        # Get table names
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        if not tables:
            return {"error": "No tables found in the database."}
        
        # Use the first table
        table_name = tables[0][0]
        
        # Get sample data
        df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT {rows}", conn)
        
        # Convert to JSON format
        data = {
            "columns": df.columns.tolist(),
            "rows": df.values.tolist()
        }
        
        conn.close()
        
        return data
    except Exception as e:
        return {"error": f"Error getting sample data: {str(e)}"}