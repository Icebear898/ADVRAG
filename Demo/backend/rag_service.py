from typing import List, Dict, Any, Optional
from pathlib import Path
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from pydantic import BaseModel, Field
import numpy as np

from dotenv import load_dotenv
load_dotenv()

class RAGConfig(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 200
    model_name: str = Field(
        default="models/embedding-001",
        description="Gemini embedding model name"
    )
    vector_store_dir: str = "vector_stores"

class RAGService:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.config.model_name,
            google_api_key=google_api_key
        )
        
        # Initialize LLM for generation
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=google_api_key,
            temperature=0.3
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        
        # Create vector store directory if it doesn't exist
        os.makedirs(self.config.vector_store_dir, exist_ok=True)
    
    def chunk_document(self, text: Union[str, Dict[str, Any]], metadata: Optional[Dict] = None) -> List[Document]:
        """Split text into chunks and create Document objects
        
        Args:
            text: Either a string or a dictionary containing 'text' and 'metadata'
            metadata: Additional metadata to include with each chunk
            
        Returns:
            List of Document objects with chunked text and combined metadata
        """
        # Handle case where text is a dict with 'text' and 'metadata'
        if isinstance(text, dict):
            if 'text' not in text:
                raise ValueError("Input dictionary must contain 'text' key")
            doc_metadata = text.get('metadata', {})
            text_content = text['text']
        else:
            doc_metadata = {}
            text_content = text
            
        # Merge provided metadata with document metadata
        if not metadata:
            metadata = {}
        combined_metadata = {**doc_metadata, **metadata}
            
        # Split text into chunks
        chunks = self.text_splitter.split_text(text_content)
        
        # Create document objects with metadata
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    **combined_metadata,
                    "chunk_num": i + 1,
                    "total_chunks": len(chunks),
                    "chunk_id": f"{combined_metadata.get('file_name', 'chunk')}_{i+1}"
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        
        print(f"Split document into {len(documents)} chunks")
        return documents
    
    def create_vector_store(self, documents: List[Document], store_name: str) -> str:
        """Create a FAISS vector store from documents"""
        try:
            if not documents:
                raise ValueError("No documents provided for vector store creation")
                
            # Create vector store
            vector_store = FAISS.from_documents(documents, self.embeddings)
            
            # Ensure vector store directory exists
            os.makedirs(self.config.vector_store_dir, exist_ok=True)
            
            # Save to disk
            store_path = os.path.join(self.config.vector_store_dir, store_name)
            vector_store.save_local(store_path)
            
            print(f"Vector store created successfully at: {store_path}")
            return store_path
            
        except Exception as e:
            print(f"Error creating vector store: {str(e)}")
            raise
    
    def load_vector_store(self, store_path: str) -> FAISS:
        """Load a FAISS vector store from disk"""
        return FAISS.load_local(store_path, self.embeddings)
    
    def search_documents(self, query: str, store_name: str, k: int = 4) -> List[Document]:
        """Search for relevant documents in the vector store"""
        try:
            store_path = os.path.join(self.config.vector_store_dir, store_name)
            
            # Check if the store exists and has the required files
            if not os.path.exists(store_path) or \
               not all(os.path.exists(os.path.join(store_path, f)) for f in ["index.faiss", "index.pkl"]):
                print(f"Vector store not found or incomplete at: {store_path}")
                return []
                
            print(f"Loading vector store from: {store_path}")
            vector_store = self.load_vector_store(store_path)
            
            # Get the most similar documents
            results = vector_store.similarity_search_with_score(query, k=k)
            
            # Log search results for debugging
            for i, (doc, score) in enumerate(results):
                print(f"Result {i+1} (Score: {score:.4f}): {doc.page_content[:100]}...")
                
            return [doc for doc, _ in results]
            
        except Exception as e:
            print(f"Error searching documents: {str(e)}")
            import traceback
            traceback.print_exc()
            return []
    
    def get_relevant_context(self, query: str, store_name: str, k: int = 4) -> str:
        """Get relevant context from the vector store for a query"""
        print(f"Getting relevant context for query: {query}")
        documents = self.search_documents(query, store_name, k)
        
        if not documents:
            print("No relevant documents found in vector store")
            return ""
            
        context = "\n\n".join([
            f"[Document {i+1}]\n{doc.page_content}" 
            for i, doc in enumerate(documents)
        ])
        
        print(f"Retrieved {len(documents)} relevant document chunks")
        return context
    
    def process_text(self, text: Union[str, Dict[str, Any]], metadata: Optional[Dict] = None, store_name: str = "default") -> str:
        """Process text through the full RAG pipeline
        
        Args:
            text: Input text as string or dict with 'text' and 'metadata'
            metadata: Additional metadata for the document
            store_name: Name for the vector store
            
        Returns:
            Path to the created vector store
        """
        print(f"Processing text for store: {store_name}")
        
        # Chunk the document (handles both string and dict inputs)
        documents = self.chunk_document(text, metadata)
        
        if not documents:
            raise ValueError("No valid documents were created from the input text")
            
        print(f"Created {len(documents)} document chunks")
        
        # Create and save vector store
        store_path = self.create_vector_store(documents, store_name)
        
        print(f"Vector store created at: {store_path}")
        return store_path
