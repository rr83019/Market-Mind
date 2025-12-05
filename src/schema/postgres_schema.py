from dataclasses import dataclass, asdict
from enum import Enum
from typing import List, Optional, Dict, Any, TypedDict
from src.config import config
from pydantic import BaseModel


class QueryType(Enum):
    """Types of queries supported"""
    SEMANTIC = "semantic"  # Vector similarity search
    KEYWORD = "keyword"  # Full-text search in PostgreSQL
    STRUCTURED = "structured"  # SQL queries
    HYBRID = "hybrid"  # Combined semantic + keyword
    AGGREGATION = "aggregation"  # Analytics queries


class Article(BaseModel):
    """Article data model"""
    article_id: str
    title: str
    description: str
    content: str
    url: str
    source_name: Optional[str] = None
    source_domain: Optional[str] = None
    authors: List[str] = []
    published_date: Optional[str] = None
    scraped_date: str
    categories: List[str] = []
    tags: List[str] = []
    image_url: Optional[str] = None
    language: Optional[str] = None
    word_count: Optional[int] = 0
    reading_time_minutes: Optional[int] = 0
    is_duplicate: bool = False
    duplicate_cluster_id: Optional[str] = None

    def get_searchable_text(self) -> str:
        """Get combined text for search and embedding"""
        return f"{self.title} {self.description} {self.content}"


class SearchQuery(BaseModel):
    """Search query model"""
    query_text: str
    query_type: QueryType
    filters: Optional[Dict[str, Any]] = None
    limit: int = config.DEFAULT_LIMIT
    offset: int = 0
    include_embeddings: bool = False


class SearchResult(BaseModel):
    """Search result model"""
    article: Article
    score: float
    match_type: str  # 'semantic', 'keyword', 'hybrid'
    highlights: Optional[List[str]] = None


class StorageQueryState(BaseModel):
    """State for the LangGraph agent"""
    # Input
    operation: str  # 'store', 'query', 'index', 'analyze'
    data: Optional[Any]
    query: Optional[str]

    # Processing
    parsed_query: Optional[SearchQuery]
    articles_to_store: List[Article]
    storage_results: Dict[str, Any]

    # Output
    query_results: List[SearchResult]
    statistics: Dict[str, Any]
    status: str
    error_message: Optional[str]