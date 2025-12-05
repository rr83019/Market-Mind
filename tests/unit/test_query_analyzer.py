import pytest
import json
from unittest.mock import MagicMock, patch

from src.agents.query.query_analyzer import QueryAnalyzer
from src.schema.query_schema import QueryIntent


@pytest.fixture
def analyzer():
    with patch("src.agents.query.query_analyzer.get_chat_model") as mock_llm:
        mock_client = MagicMock()
        mock_llm.return_value = mock_client
        return QueryAnalyzer()


def test_analyze_with_llm_success(analyzer):
    response_json = {
        "intent_type": "company_specific",
        "confidence": 0.9,
        "reasoning": "test",
        "companies": ["Reliance"],
        "sectors": ["Energy"],
        "regulators": [],
        "people": [],
        "themes": [],
        "events": [],
        "company_sector_mappings": {"Reliance": "Energy"},
        "sector_regulator_mappings": {},
        "theme_implications": [],
        "time_context": "recent",
        "search_strategy": "direct"
    }

    analyzer.client.invoke.return_value.content = json.dumps(response_json)

    result = analyzer.analyze_with_llm("Reliance updates")

    assert isinstance(result, QueryIntent)
    assert result.intent_type == "company_specific"
    assert "Reliance" in result.companies


def test_analyze_fallback(analyzer):
    analyzer.client.invoke.side_effect = Exception("LLM fail")

    result = analyzer.analyze_with_llm("RBI policy impact on banks")

    assert result.intent_type in ["regulatory", "thematic"]
    assert "Banking" in result.sectors or "RBI" in result.regulators
