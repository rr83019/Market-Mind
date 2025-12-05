from typing import List, Dict, Optional, Any, TypedDict
from dataclasses import dataclass, field
from pydantic import BaseModel


class ArticleSource(BaseModel):
    """Article source information"""
    name: str
    domain: str


class ArticleMetadata(BaseModel):
    """Article metadata"""
    word_count: int
    reading_time_minutes: int


class CanonicalArticle(BaseModel):
    """Canonical article data model"""
    article_id: str
    title: str
    description: str
    content: str
    url: str
    source: ArticleSource
    authors: List[str]
    published_date: str
    scraped_date: str
    categories: List[str]
    tags: List[str]
    image_url: Optional[str]
    language: str
    metadata: ArticleMetadata


class ArticleState(BaseModel):
    """State for the news ingestion agent"""
    rss_feeds: List[str]
    raw_articles: List[Dict[str, Any]]
    normalized_articles: List[Dict[str, Any]]
    failed_feeds: List[Dict[str, str]]
    processing_status: str
    error_message: Optional[str]
