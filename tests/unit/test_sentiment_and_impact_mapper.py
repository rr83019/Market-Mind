import pytest
from src.agents.extractor.sentiment_analyzer import SentimentAnalyzer
from src.agents.extractor.impact_mapper import ImpactMapper
from src.agents.extractor.entity_extractor import IndianStockKnowledgeBase
from src.schema.extractor_schema import Entity, EntityType, StockImpact, SentimentPolarity, ImpactType

def test_sentiment_keyword_positive():
    sa = SentimentAnalyzer()
    text = "The company reported strong profit and growth with a dividend boost."
    polarity = sa.analyze(text)
    assert polarity == SentimentPolarity.POSITIVE

def test_sentiment_keyword_negative():
    sa = SentimentAnalyzer()
    text = "Company reported a large loss and potential default concerns."
    polarity = sa.analyze(text)
    assert polarity == SentimentPolarity.NEGATIVE

def test_impact_mapper_direct_and_sector(monkeypatch):
    """
    Test that direct company mentions produce DIRECT impacts with confidence 1.0
    and sector mentions produce sector impacts with calibrated confidence.
    """
    im = ImpactMapper()

    # Create fake company entity
    company_entity = Entity(
        text="TCS",
        entity_type=EntityType.COMPANY,
        start_pos=0,
        end_pos=3,
        confidence=1.0,
        normalized_name="TCS"
    )

    # Create fake sector entity
    sector_entity = Entity(
        text="IT",
        entity_type=EntityType.SECTOR,
        start_pos=10,
        end_pos=12,
        confidence=0.8,
        normalized_name="IT"
    )

    # Use a text that contains "industry-wide" to bump sector confidence
    text = "There are industry-wide challenges in IT but TCS reported growth."

    impacts, sentiment = im.map_impacts([company_entity], [sector_entity], [], [], text)

    # We expect at least one direct impact for TCS and sector impacts for IT
    symbols = {imp.symbol for imp in impacts}
    assert "TCS" in symbols

    # Direct impact should have confidence 1.0
    direct_impacts = [imp for imp in impacts if imp.impact_type == ImpactType.DIRECT]
    assert any(abs(imp.confidence - 1.0) < 1e-6 for imp in direct_impacts)

    # Sector impacts should have confidence <= 0.8 and >= 0.6
    sector_impacts = [imp for imp in impacts if imp.impact_type == ImpactType.SECTOR_WIDE]
    assert all(0.6 <= imp.confidence <= 0.8 for imp in sector_impacts)

def test_impact_mapper_regulatory(monkeypatch):
    im = ImpactMapper()

    # regulator entity - RBI
    regulator_entity = Entity(text="RBI", entity_type=EntityType.REGULATOR, start_pos=0, end_pos=3, confidence=1.0)
    # empty sectors means 'All' will be used -> test it doesn't crash
    impacts, sentiment = im.map_impacts([], [], [regulator_entity], [], "RBI tightened rules")

    # Should produce impacts (applied to banking etc.)
    assert isinstance(impacts, list)
    # each impact should have a confidence less than or equal to 1.0
    assert all(0.0 <= imp.confidence <= 1.0 for imp in impacts)

def test_merge_impacts_keeps_highest_confidence():
    im = ImpactMapper()
    from src.schema.extractor_schema import StockImpact, SentimentPolarity, ImpactType
    a = StockImpact(symbol="TCS", company_name="TCS", confidence=0.5, impact_type=ImpactType.SECTOR_WIDE, sentiment=SentimentPolarity.POSITIVE, reasoning="sector")
    b = StockImpact(symbol="TCS", company_name="TCS", confidence=0.9, impact_type=ImpactType.DIRECT, sentiment=SentimentPolarity.POSITIVE, reasoning="direct")
    merged = im._merge_impacts([a, b])
    assert len(merged) == 1
    assert merged[0].confidence == 0.9
    assert "direct" in merged[0].reasoning or "sector" in merged[0].reasoning
