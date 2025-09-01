import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './App.css';
import { FiUpload, FiDatabase, FiSearch, FiFileText, FiGlobe } from 'react-icons/fi';

function App() {
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [activeDocument, setActiveDocument] = useState(null);
  const [uploadStatus, setUploadStatus] = useState('');
  const [activeTab, setActiveTab] = useState('chat');
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const API_URL = 'http://localhost:8000';

  // Auto-scroll to bottom of chat
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Load all documents on component mount
  useEffect(() => {
    loadDocuments();
  }, []);

  // Load all documents from the server
  const loadDocuments = async () => {
    try {
      const response = await axios.get(`${API_URL}/documents`);
      setDocuments(response.data);
      if (response.data.length > 0 && !activeDocument) {
        setActiveDocument(response.data[0].document_id);
      }
    } catch (error) {
      console.error('Error loading documents:', error);
    }
  };

  // Handle file upload
  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      setIsUploading(true);
      setUploadStatus('Uploading file...');
      
      const response = await axios.post(`${API_URL}/upload`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      
      setUploadStatus('File uploaded successfully!');
      addMessage('system', `Document uploaded: ${file.name} (${response.data.document_type})`);
      
      // Reload documents
      await loadDocuments();
      setActiveDocument(response.data.document_id);
      
      // Clear the file input
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    } catch (error) {
      console.error('Upload error:', error);
      setUploadStatus(`Error: ${error.response?.data?.detail || 'Failed to upload file'}`);
    } finally {
      setIsUploading(false);
    }
  };

  // Load dataset information
  const loadDatasetInfo = async () => {
    try {
      const response = await axios.get('http://localhost:8000/dataset-info');
      setDatasetInfo(response.data);
    } catch (error) {
      console.error('Error loading dataset info:', error);
    }
  };

  // Generate dataset profile
  const generateDatasetProfile = async () => {
    try {
      const response = await axios.get('http://localhost:8000/dataset-profile');
      setDatasetProfile(response.data);
      setActiveTab('profile');
    } catch (error) {
      console.error('Error generating profile:', error);
    }
  };

  // Load sample data
  const loadSampleData = async (rows = 10) => {
    try {
      const response = await axios.get(`http://localhost:8000/dataset-sample/${rows}`);
      setSampleData(response.data);
      setActiveTab('sample');
    } catch (error) {
      console.error('Error loading sample data:', error);
    }
  };

  // Add a message to the chat
  const addMessage = (sender, text, structuredData = null, metadata = {}) => {
    const newMessage = {
      id: Date.now(),
      sender,
      text,
      structuredData,
      timestamp: new Date().toLocaleTimeString(),
      metadata: {
        source_type: 'system',
        sources: [],
        ...metadata
      }
    };
    setMessages(prevMessages => [...prevMessages, newMessage]);
  };

  // Format source information
  const renderSource = (source, index) => {
    if (source.url) {
      return (
        <div key={index} className="source-item">
          <a href={source.url} target="_blank" rel="noopener noreferrer">
            {source.title || 'Source'} {index + 1}
          </a>
          {source.snippet && <p className="source-snippet">{source.snippet}</p>}
        </div>
      );
    } else if (source.content) {
      return (
        <div key={index} className="source-item">
          <p className="source-content">{source.content}</p>
        </div>
      );
    }
    return null;
  };

  // Send query to the server
const sendQuery = async () => {
  if (!inputMessage.trim() || isLoading) return;

  const query = inputMessage.trim();
  setInputMessage('');
  addMessage('user', query);
  setIsLoading(true);

  const requestBody = {
    query: query,
    document_id: activeDocument,
    use_web_search: useWebSearch && !activeDocument // Only use web search if enabled and no document is selected
  };

  // Set a timeout for the query
  const timeoutId = setTimeout(() => {
    if (isLoading) {
      setIsLoading(false);
      addMessage('system', 'Query is taking longer than expected. The server might be processing a large dataset or encountering issues.');
    }
  }, 30000); // 30 second timeout

  try {
    const response = await axios.post(`${API_URL}/query`, requestBody);
    clearTimeout(timeoutId);

    // Add assistant message with sources if available
    addMessage('assistant', response.data.answer, null, {
      source_type: response.data.source_type,
      sources: response.data.sources || []
    });
  } catch (error) {
    clearTimeout(timeoutId);
    console.error('Query error:', error);
    
    let errorMessage = 'Error processing your query. Please try again.';
    if (error.response?.data?.detail) {
      errorMessage = error.response.data.detail;
    } else if (error.code === 'ECONNABORTED') {
      errorMessage = 'Request timeout. The query took too long to process.';
    }
    
    addMessage('system', errorMessage);
  } finally {
    setIsLoading(false);
  }
};

const handleKeyPress = (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendQuery();
  }
};

// Update the renderStructuredData function to handle errors
const renderStructuredData = (data) => {
  if (!data) return null;

  // If data is a string that looks like an error message, display it as text
  if (typeof data === 'string' && (
    data.toLowerCase().includes('error') || 
    data.toLowerCase().includes('not found') ||
    data.toLowerCase().includes('no such table')
  )) {
    return <div className="error-message">{data}</div>;
  }

  // If data is a string, try to parse it as JSON
  if (typeof data === 'string') {
    try {
      // First, try to parse directly
      data = JSON.parse(data);
    } catch (e) {
      try {
        // If that fails, try replacing single quotes with double quotes
        const formattedData = data.replace(/'/g, '"');
        data = JSON.parse(formattedData);
      } catch (e2) {
        // If parsing still fails, display as raw text
        return <pre className="json-display">{data}</pre>;
      }
    }
  }

  // Handle array of objects format (from JSON response)
  if (Array.isArray(data) && data.length > 0 && typeof data[0] === 'object') {
    const columns = Object.keys(data[0]);
    
    return (
      <div className="data-table-container">
        <div className="table-header">
          <h4>Query Results ({data.length} rows)</h4>
        </div>
        <table className="data-table">
          <thead>
            <tr>
              {columns.map((col, index) => (
                <th key={index}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {columns.map((col, colIndex) => (
                  <td key={colIndex}>
                    {typeof row[col] === 'object' 
                      ? JSON.stringify(row[col]) 
                      : row[col]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  // Check if data is in the format {columns: [], rows: []}
  if (data.columns && data.rows) {
    return (
      <div className="data-table-container">
        <div className="table-header">
          <h4>Query Results ({data.rows.length} rows)</h4>
        </div>
        <table className="data-table">
          <thead>
            <tr>
              {data.columns.map((col, index) => (
                <th key={index}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((cell, cellIndex) => (
                  <td key={cellIndex}>{cell}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return <pre className="json-display">{JSON.stringify(data, null, 2)}</pre>;
};

  return (
    <div className="app">
      <header className="app-header">
        <h1>SQL Agent</h1>
        <p>Natural language interface for your databases</p>
      </header>

      <div className="app-container">
        {/* Sidebar */}
        <div className="sidebar">
          <div className="upload-section">
            <h3>Upload Document</h3>
            <div className="upload-area">
              <input
                type="file"
                id="file-upload"
                ref={fileInputRef}
                onChange={handleFileUpload}
                disabled={isUploading}
                style={{ display: 'none' }}
                accept=".csv,.xlsx,.xls,.pdf,.txt,.docx"
              />
              <label htmlFor="file-upload" className="upload-button">
                <FiUpload /> Choose File
              </label>
              {uploadStatus && (
                <div className={`upload-status ${isUploading ? 'info' : 'success'}`}>
                  {uploadStatus}
                </div>
              )}
              <p className="upload-hint">
                Supported formats: CSV, Excel, PDF, TXT, DOCX
              </p>
            </div>
          </div>

          <div className="documents-section">
            <h3>Documents</h3>
            {documents.length > 0 ? (
              <div className="document-list">
                {documents.map((doc) => (
                  <div
                    key={doc.document_id}
                    className={`document-item ${activeDocument === doc.document_id ? 'active' : ''}`}
                    onClick={() => setActiveDocument(doc.document_id)}
                  >
                    <FiFileText className="document-icon" />
                    <span className="document-name">{doc.filename}</span>
                    <span className="document-type">{doc.document_type}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p>No documents uploaded yet</p>
            )}
          </div>

          <div className="search-options">
            <h3>Search Options</h3>
            <div className="toggle-switch">
              <input
                type="checkbox"
                id="web-search-toggle"
                checked={useWebSearch}
                onChange={(e) => setUseWebSearch(e.target.checked)}
                disabled={!activeDocument && documents.length > 0}
              />
              <label htmlFor="web-search-toggle" className="toggle-slider"></label>
              <span>Use Web Search</span>
            </div>
            <p className="search-hint">
              {useWebSearch
                ? 'Web search is enabled. The system will search the web if no relevant information is found in documents.'
                : 'Web search is disabled. The system will only use uploaded documents.'}
            </p>
          </div>
        </div>

        {/* Main Chat Area */}
        <div className="chat-container">
          <div className="messages">
            {messages.length === 0 ? (
              <div className="welcome-message">
                <h2>Welcome to SQL Agent</h2>
                <p>Ask questions about your data in natural language or upload a document to get started.</p>
                <p>Try asking: "Show me the top 10 customers by sales" or "What's the average order value?"</p>
              </div>
            ) : (
              messages.map((message) => (
                <div key={message.id} className={`message ${message.sender}`}>
                  <div className="message-header">
                    <strong>
                      {message.sender === 'assistant' ? 'Assistant' : 
                       message.sender === 'user' ? 'You' : 'System'}
                    </strong>
                    <span className="timestamp">{message.timestamp}</span>
                    {message.metadata?.source_type === 'web' && (
                      <span className="source-badge">Web Search</span>
                    )}
                    {message.metadata?.source_type === 'document' && (
                      <span className="source-badge document">Document</span>
                    )}
                  </div>
                  <div className="message-content">
                    {message.structuredData ? (
                      renderStructuredData(message.structuredData)
                    ) : (
                      <p>{message.text}</p>
                    )}
                    
                    {message.sender === 'assistant' && message.metadata?.sources?.length > 0 && (
                      <div className="sources">
                        <div className="sources-header">
                          Sources:
                        </div>
                        {message.metadata.sources.map((source, index) => (
                          renderSource(source, index)
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
            {isLoading && (
              <div className="message assistant">
                <div className="typing-indicator">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <div className="input-area">
            <div className="input-wrapper">
              <textarea
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                onKeyPress={handleKeyPress}
                placeholder="Ask a question about your data..."
                disabled={isLoading}
                rows="1"
              />
              <button
                className="send-button"
                onClick={sendQuery}
                disabled={isLoading || !inputMessage.trim()}
              >
                <FiSearch /> Send
              </button>
            </div>
            
            <div className="input-footer">
              {activeDocument ? (
                <span className="active-document">
                  <FiDatabase /> 
                  {documents.find(d => d.document_id === activeDocument)?.filename || 'Active Document'}
                </span>
              ) : (
                <span className="no-document">
                  <FiFileText /> No document selected
                </span>
              )}
              
              {useWebSearch && (
                <span className="web-search-active">
                  <FiGlobe /> Web Search Enabled
                </span>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;