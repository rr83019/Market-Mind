import pytest
import json
from unittest.mock import MagicMock, patch

from src.agents.query.context_expander import ContextExpander
from src.schema.query_schema import QueryIntent, ExpandedContext


@pytest.fixture
def expander():
    with patch("src.agents.query.context_expander.get_chat_model") as mock_model:
        mock_client = MagicMock()
        mock_model.return_value = mock_client
        return ContextExpander()


def test_expand_context_success(expander):
    expander.client.invoke.return_value.content = json.dumps({
        "original_entities": {"companies": ["HDFC"], "sectors": [], "regulators": []},
        "expanded_entities": {"additional_companies": ["ICICI"], "additional_sectors": [], "related_themes": [], "affected_entities": []},
        "relationships": {},
        "search_strategy": "test-strategy",
        "reasoning": "valid",
        "structured_queries": [{"query_type": "keyword", "query_text": "HDFC"}]
    })

    qi = QueryIntent(
        original_query="HDFC news",
        intent_type="company_specific",
        confidence=0.5,
        reasoning="valid",
    )

    result = expander.expand_context(qi)

    assert isinstance(result, ExpandedContext)
    assert result.expanded_entities["additional_companies"] == ["ICICI"]
    assert result.structured_queries[0]["query_text"] == "HDFC"


def test_expand_context_llm_failure_fallback(expander):
    expander.client.invoke.side_effect = Exception("LLM failed")

    qi = QueryIntent(
        original_query="RBI update",
        sectors=["Banking"],
        intent_type="sector_wide",
        confidence=0.5,
        reasoning="valid",
    )

    result = expander.expand_context(qi)

    assert result.search_strategy == "Simple keyword search"
    assert result.structured_queries[0]["query_text"] == "RBI update"
