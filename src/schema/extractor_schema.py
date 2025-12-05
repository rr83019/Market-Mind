from enum import Enum
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import datetime


class EntityType(Enum):
    """Types of entities to extract"""
    COMPANY = "company"
    PERSON = "person"
    SECTOR = "sector"
    REGULATOR = "regulator"
    EVENT = "event"
    LOCATION = "location"
    FINANCIAL_METRIC = "financial_metric"


class ImpactType(Enum):
    """Types of impact on stocks"""
    DIRECT = "direct"  # Company directly mentioned
    SECTOR_WIDE = "sector_wide"  # Sector-level impact
    REGULATORY = "regulatory"  # Regulatory impact
    SUPPLY_CHAIN = "supply_chain"  # Supply chain impact
    COMPETITIVE = "competitive"  # Competitive impact
    MARKET_WIDE = "market_wide"  # Overall market impact


class SentimentPolarity(Enum):
    """Sentiment of the news"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class Entity(BaseModel):
    """Extracted entity with metadata"""
    text: str
    entity_type: EntityType
    start_pos: int
    end_pos: int
    confidence: float = 1.0
    normalized_name: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StockImpact(BaseModel):
    """Impact on a specific stock"""
    symbol: str
    company_name: str
    confidence: float
    impact_type: ImpactType
    sentiment: Optional[SentimentPolarity] = None
    reasoning: Optional[str] = None
    sector: Optional[str] = None


class ExtractedEntities(BaseModel):
    """Complete entity extraction result"""
    article_id: str
    title: str
    content: str
    companies: List[Entity] = Field(default_factory=list)
    people: List[Entity] = Field(default_factory=list)
    sectors: List[Entity] = Field(default_factory=list)
    regulators: List[Entity] = Field(default_factory=list)
    events: List[Entity] = Field(default_factory=list)
    locations: List[Entity] = Field(default_factory=list)
    financial_metrics: List[Entity] = Field(default_factory=list)
    impacted_stocks: List[StockImpact] = Field(default_factory=list)
    overall_sentiment: Optional[SentimentPolarity] = None
    extraction_timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat())


class EntityExtractionState(BaseModel):
    """State for the entity extraction agent"""
    # Input
    article_id: str
    title: str
    content: str

    # Processing
    extracted_entities: List[Entity]
    companies: List[Entity]
    people: List[Entity]
    sectors: List[Entity]
    regulators: List[Entity]
    events: List[Entity]
    financial_metrics: List[Entity]

    # Impact Analysis
    impacted_stocks: List[StockImpact]
    sentiment: Optional[SentimentPolarity]

    # Output
    final_result: Optional[ExtractedEntities]
    status: str
    error_message: Optional[str]