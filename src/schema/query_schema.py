from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class QueryIntent(BaseModel):
    """LLM-analyzed query intent"""
    original_query: str
    intent_type: str
    confidence: float
    reasoning: str

    # Extracted entities (dynamic)
    companies: List[str] = Field(default_factory=list)
    sectors: List[str] = Field(default_factory=list)
    regulators: List[str] = Field(default_factory=list)
    people: List[str] = Field(default_factory=list)
    themes: List[str] = Field(default_factory=list)
    events: List[str] = Field(default_factory=list)

    # LLM-inferred relationships
    company_sector_mappings: Dict[str, str] = Field(default_factory=dict)
    sector_regulator_mappings: Dict[str, List[str]] = Field(default_factory=dict)
    theme_implications: List[str] = Field(default_factory=list)

    # Temporal context
    time_context: Optional[str] = None


class ExpandedContext(BaseModel):
    """LLM-expanded query context"""
    original_entities: Dict[str, List[str]]
    expanded_entities: Dict[str, List[str]]
    relationships: Dict[str, Any]
    search_strategy: str
    reasoning: str
    # Structured query for storage agent
    structured_queries: List[Dict[str, Any]] = Field(default_factory=list)


class LLMQueryResult(BaseModel):
    """Final LLM-processed query result"""
    query_intent: QueryIntent
    expanded_context: ExpandedContext
    storage_agent_queries: List[Dict[str, Any]]
    execution_plan: str
    confidence: float


class LLMQueryState(BaseModel):
    """State for LLM-driven query agent"""
    # Input
    user_query: str
    documents: Optional[List[Dict[str, Any]]]

    # LLM Processing
    query_intent: Optional[QueryIntent]
    expanded_context: Optional[ExpandedContext]
    storage_queries: List[Dict[str, Any]]

    # Execution
    query_results: Dict[str, List[Any]]  # Results per query
    fused_results: List[Dict[str, Any]]

    # Output
    final_results: List[Dict[str, Any]]
    execution_summary: Dict[str, Any]
    status: str
    error_message: Optional[str]
