# tests/query/test_query_builder.py

from src.agents.query.query_builder import QueryBuilder
from src.schema.query_schema import QueryIntent, ExpandedContext


def test_build_queries_with_llm_structured_queries():
    builder = QueryBuilder()

    qi = QueryIntent(
        original_query="HDFC news",
        intent_type="company_specific",
        companies=["HDFC"],
        sectors=[],
        regulators=[],
        people=[],
        themes=[],
        events=[],
        confidence=0.9,
        reasoning=""
    )

    ctx = ExpandedContext(
        original_entities={},
        expanded_entities={},
        relationships={},
        search_strategy="",
        reasoning="",
        structured_queries=[
            {"query_type": "keyword", "query_text": "HDFC", "filters": {}, "weight": 1.0}
        ]
    )

    queries = builder.build_storage_queries(qi, ctx)

    assert len(queries) == 1
    assert queries[0]["query_text"] == "HDFC"


def test_build_queries_from_expansion():
    builder = QueryBuilder()

    qi = QueryIntent(
        original_query="banking sector",
        intent_type="sector_wide",
        companies=[],
        sectors=["Banking"],
        regulators=[],
        people=[],
        themes=[],
        events=[],
        confidence=0.9,
        reasoning=""
    )

    ctx = ExpandedContext(
        original_entities={},
        expanded_entities={"additional_sectors": ["Financial Services"]},
        relationships={},
        search_strategy="",
        reasoning="",
        structured_queries=[]
    )

    queries = builder.build_storage_queries(qi, ctx)

    # Should build 2 sector queries: Banking + Financial Services
    assert len(queries) >= 2
    assert any(q["query_text"] == "Banking" for q in queries)
    assert any(q["query_text"] == "Financial Services" for q in queries)
