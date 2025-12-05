import pytest
from unittest.mock import MagicMock
from src.agents.storage.hybrid_query_manager import HybridQueryManager
from src.schema.postgres_schema import SearchQuery, QueryType, SearchResult, Article


@pytest.fixture
def mock_pg():
    return MagicMock()


@pytest.fixture
def mock_chroma():
    return MagicMock()


@pytest.fixture
def engine(mock_pg, mock_chroma):
    return HybridQueryManager(mock_pg, mock_chroma)


def test_semantic_search(engine, mock_pg, mock_chroma):
    mock_chroma.semantic_search.return_value = [
        {"article_id": "a1", "similarity": 0.91, "snippet": "snippet text"}
    ]

    mock_pg.get_article_by_id.return_value = {
        "article_id": "a1",
        "title": "T1",
        "url": "u",
        "source_name": "s",
        "source_domain": "sd",
        "published_date": None,
        "scraped_date": None
    }

    q = SearchQuery(query_text="hello", query_type=QueryType.SEMANTIC, filters={}, limit=10)

    results = engine.search(q)

    assert len(results) == 1
    assert results[0].match_type == "semantic"
    assert results[0].score == 0.91


def test_keyword_search(engine, mock_pg):
    mock_pg.keyword_search.return_value = [
        {"article_id": "a2", "title": "T", "url": "u", "source_name": "s",
         "source_domain": "sd", "rank": 0.74, "highlight": "H"}
    ]

    q = SearchQuery(query_text="news", query_type=QueryType.KEYWORD, filters={}, limit=5)

    results = engine.search(q)

    assert len(results) == 1
    assert results[0].match_type == "keyword"
    assert results[0].score == 0.74
    assert results[0].highlights == ["H"]


def test_hybrid_search(engine, mock_pg, mock_chroma):
    mock_chroma.semantic_search.return_value = [
        {"article_id": "1", "similarity": 0.9},
        {"article_id": "2", "similarity": 0.8}
    ]

    mock_pg.keyword_search.return_value = [
        {"article_id": "2", "rank": 0.85},
        {"article_id": "3", "rank": 0.77}
    ]

    # Article data for each
    mock_pg.get_article_by_id.return_value = {
        "article_id": "1",
        "title": "T",
        "url": "u",
        "source_name": "s",
        "source_domain": "sd",
        "published_date": None,
        "scraped_date": None
    }

    q = SearchQuery(query_text="AI", query_type=QueryType.HYBRID, filters={}, limit=2)

    results = engine.search(q)

    assert len(results) == 2
    assert all(isinstance(r, SearchResult) for r in results)


def test_structured_search(engine, mock_pg):
    mock_pg.structured_query.return_value = [
        {"article_id": "9", "title": "SQL Result", "url": "x",
         "source_name": "s", "source_domain": "sd",
         "published_date": None, "scraped_date": None}
    ]

    q = SearchQuery(query_text="SELECT * FROM articles", query_type=QueryType.STRUCTURED)

    results = engine.search(q)

    assert len(results) == 1
    assert results[0].match_type == "structured"
