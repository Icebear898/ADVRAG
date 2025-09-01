import os
from typing import List, Dict, Any, Optional
from duckduckgo_search import DDGS
from pydantic import BaseModel
import json

from dotenv import load_dotenv
load_dotenv()

class SearchResult(BaseModel):
    title: str
    link: str
    snippet: str
    source: str = "web"

class WebSearchService:
    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self.search_client = DDGS()
    
    def search(self, query: str, max_results: Optional[int] = None) -> List[SearchResult]:
        """Search the web for the given query"""
        if max_results is None:
            max_results = self.max_results
            
        try:
            # Search using DuckDuckGo
            results = self.search_client.text(query, max_results=max_results)
            
            # Convert to SearchResult objects
            search_results = []
            for result in results:
                search_results.append(SearchResult(
                    title=result.get('title', ''),
                    link=result.get('link', ''),
                    snippet=result.get('body', '')
                ))
                
            return search_results
            
        except Exception as e:
            print(f"Error performing web search: {str(e)}")
            return []
    
    def format_search_results(self, results: List[SearchResult]) -> str:
        """Format search results into a readable string"""
        if not results:
            return "No relevant information found on the web."
            
        formatted = ["Web search results:"]
        for i, result in enumerate(results, 1):
            formatted.append(f"{i}. [{result.title}]({result.link})\n   {result.snippet}")
            
        return "\n\n".join(formatted)
    
    def search_and_format(self, query: str, max_results: Optional[int] = None) -> str:
        """Search the web and return formatted results"""
        results = self.search(query, max_results)
        return self.format_search_results(results)

# Example usage
if __name__ == "__main__":
    search_service = WebSearchService()
    query = "What is the capital of France?"
    results = search_service.search_and_format(query)
    print(results)
