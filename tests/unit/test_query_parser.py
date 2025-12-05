import json
from unittest.mock import MagicMock
from src.agents.storage.query_parser import NaturalLanguageQueryParser
from src.schema.postgres_schema import QueryType


def test_nl_query_parser_basic():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = json.dumps({
        "query_text": "stock market",
        "query_type": "SEMANTIC",
        "filters": {"source": None},
        "limit": 5
    })

    parser = NaturalLanguageQueryParser(llm_client=mock_llm)

    result = parser.parse("Show me related stock market articles")

    assert result.query_text == "stock market"
    assert result.query_type == QueryType.SEMANTIC
    assert result.limit == 5


def test_nl_query_parser_default_type():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = json.dumps({
        "query_text": "oil prices",
        "filters": {},
        "limit": 10,
        "query_type": "HYBRID"
    })

    parser = NaturalLanguageQueryParser(llm_client=mock_llm)

    result = parser.parse("Search oil prices")

    assert result.query_type == QueryType.HYBRID
    assert result.query_text == "oil prices"
