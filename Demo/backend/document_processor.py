import os
import sqlite3
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
from enum import Enum
import tempfile
import pandas as pd
from PyPDF2 import PdfReader
from docx import Document

class DocumentType(Enum):
    CSV = "csv"
    EXCEL = "excel"
    SQL = "sql"
    PDF = "pdf"
    TXT = "txt"
    DOCX = "docx"
    UNKNOWN = "unknown"

class DocumentProcessor:
    def __init__(self, upload_dir: str = "uploads"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(exist_ok=True, parents=True)
        self.vector_stores_dir = Path("vector_stores")
        self.vector_stores_dir.mkdir(exist_ok=True, parents=True)
    
    def get_document_type(self, filename: str) -> DocumentType:
        """Determine the type of document based on file extension"""
        ext = Path(filename).suffix.lower()[1:]  # Remove the dot
        for doc_type in DocumentType:
            if ext == doc_type.value:
                return doc_type
        return DocumentType.UNKNOWN
    
    async def save_uploaded_file(self, file) -> Tuple[str, DocumentType]:
        """Save uploaded file and return its path and type"""
        file_path = self.upload_dir / file.filename
        file_type = self.get_document_type(file.filename)
        
        # Save the file
        with open(file_path, "wb") as f:
            f.write(await file.read())
            
        return str(file_path), file_type
    
    def process_structured_data(self, file_path: str, file_type: DocumentType) -> Dict[str, Any]:
        """Process structured data files (CSV, Excel, SQL)"""
        if file_type == DocumentType.CSV:
            df = pd.read_csv(file_path)
        elif file_type == DocumentType.EXCEL:
            df = pd.read_excel(file_path)
        else:  # SQL
            # For SQL files, we'll handle them differently
            # This is a placeholder - actual implementation will depend on your needs
            return {"type": "sql", "path": file_path}
        
        # Convert to SQLite for querying
        db_path = f"{file_path}.db"
        with sqlite3.connect(db_path) as conn:
            df.to_sql("data", conn, if_exists='replace', index=False)
        
        return {"type": "dataframe", "df": df, "db_path": db_path}
    
    def process_unstructured_data(self, file_path: str, file_type: DocumentType) -> Dict[str, Any]:
        """Process unstructured documents (PDF, TXT, DOCX) and extract text with metadata"""
        text = ""
        metadata = {
            "source": str(file_path),
            "file_type": file_type.value,
            "file_name": os.path.basename(file_path)
        }
        
        try:
            if file_type == DocumentType.PDF:
                reader = PdfReader(file_path)
                text_pages = []
                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    text_pages.append(page_text)
                    
                    # Add page-level metadata
                    metadata[f"page_{i+1}"] = {
                        "page_num": i + 1,
                        "char_count": len(page_text)
                    }
                text = "\n\n".join(text_pages)
                
            elif file_type == DocumentType.TXT:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    
            elif file_type == DocumentType.DOCX:
                doc = Document(file_path)
                text = "\n".join([para.text for para in doc.paragraphs])
                
            return {
                "text": text.strip(),
                "metadata": metadata
            }
            
        except Exception as e:
            print(f"Error processing {file_type.value} file {file_path}: {str(e)}")
            raise
        
    def extract_text_from_unstructured(self, file_path: str, file_type: DocumentType) -> str:
        """Deprecated: Use process_unstructured_data instead"""
        import warnings
        warnings.warn(
            "extract_text_from_unstructured is deprecated, use process_unstructured_data instead",
            DeprecationWarning,
            stacklevel=2
        )
        return self.process_unstructured_data(file_path, file_type)
    
    def create_vector_store(self, text: str, filename: str, metadata: Optional[Dict] = None) -> str:
        """Create a vector store from the extracted text"""
        try:
            from rag_service import RAGService
            
            # Initialize RAG service
            rag_service = RAGService()
            
            # Create document with metadata
            doc_metadata = metadata or {}
            doc_metadata["source"] = filename
            
            # Create vector store name from filename (remove special chars)
            import re
            safe_name = re.sub(r'[^\w\-]', '_', os.path.splitext(filename)[0])
            store_name = f"{safe_name}_store"
            
            # Process the text through the RAG pipeline
            store_path = rag_service.process_text(
                text=text,
                metadata=doc_metadata,
                store_name=store_name
            )
            
            return store_path
            
        except Exception as e:
            print(f"Error creating vector store: {str(e)}")
            raise
    
    async def process_document(self, file) -> Dict[str, Any]:
        """Main method to process any uploaded document"""
        try:
            file_path, file_type = await self.save_uploaded_file(file)
            
            if file_type in [DocumentType.CSV, DocumentType.EXCEL, DocumentType.SQL]:
                result = self.process_structured_data(file_path, file_type)
                result["document_type"] = file_type.value
                return result
                
            elif file_type in [DocumentType.PDF, DocumentType.TXT, DocumentType.DOCX]:
                # Process the document and get text with metadata
                processed = self.process_unstructured_data(file_path, file_type)
                
                # Create vector store
                vector_store_path = self.create_vector_store(
                    text=processed["text"],
                    filename=file.filename,
                    metadata=processed.get("metadata", {})
                )
                
                return {
                    "type": "unstructured",
                    "text": processed["text"],
                    "metadata": processed.get("metadata", {}),
                    "vector_store_path": vector_store_path,
                    "document_type": file_type.value
                }
                
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
                
        except Exception as e:
            print(f"Error processing document {getattr(file, 'filename', 'unknown')}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
            
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
