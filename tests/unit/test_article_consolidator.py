# tests/test_article_consolidator.py
import json
import hashlib
from datetime import datetime, timedelta
import pytest
from unittest.mock import MagicMock, patch

from src.agents.deduplicate.article_consolidator import ArticleConsolidator


@pytest.fixture
def fake_llm_response():
    class FakeResponse:
        def __init__(self, content):
            self.content = content
    consolidated_json = {
        "title": "Unified Title",
        "summary": "A short summary.",
        "content": "Long combined content.",
        "key_points": ["kp1", "kp2"],
        "perspectives": "Different takes",
        "source_analysis": "Mostly aligned"
    }
    return FakeResponse(json.dumps(consolidated_json))


@pytest.fixture
def sample_articles():
    now = datetime.now().isoformat()
    return [
        {
            "article_id": "a1",
            "source": {"name": "Reuters"},
            "title": "Title One",
            "content": "This is the first article content. " * 20,
            "description": "Desc1",
            "published_date": now,
            "authors": ["Author A"],
            "url": "http://example.com/1",
            "tags": ["tag1"],
            "categories": ["catA"],
            "metadata": {"word_count": 400}
        },
        {
            "article_id": "a2",
            "source": {"name": "Local News"},
            "title": "Title Two",
            "content": "Second article content " * 10,
            "description": "",
            "published_date": now,
            "authors": [],
            "url": "http://example.com/2",
            "tags": ["tag2"],
            "categories": ["catB"],
            "metadata": {"word_count": 200}
        }
    ]


@patch("src.agents.deduplicate.article_consolidator.get_chat_model")
def test_prepare_and_score_and_build(monkeypatch_get_chat_model, sample_articles, fake_llm_response, monkeypatch):
    # Mock LLM client
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = fake_llm_response
    fake_llm.model_name = "fake-model-1.0"
    monkeypatch_get_chat_model.return_value = fake_llm

    consolidator = ArticleConsolidator(max_articles_per_consolidation=5, enable_fact_extraction=True)

    # Test _calculate_article_quality_score returns reasonable number > 0
    score1 = consolidator._calculate_article_quality_score(sample_articles[0])
    score2 = consolidator._calculate_article_quality_score(sample_articles[1])
    assert score1 >= 0
    assert score2 >= 0

    # Test _prepare_articles_for_llm returns correctly formatted list
    prepared = consolidator._prepare_articles_for_llm(sample_articles)
    assert isinstance(prepared, list)
    assert prepared[0]["source_name"].lower() in ["reuters", "local news", "unknown"]
    assert prepared[0]["source_id"] == 1

    # Test _build_consolidation_prompt includes strategy and some article fields
    prompt = consolidator._build_consolidation_prompt(prepared, "comprehensive")
    assert "STRATEGY: COMPREHENSIVE" in prompt
    assert "SOURCE ARTICLES" in prompt
    assert "TITLE:" in prompt

    # Test _generate_consolidated_content uses LLM and parses JSON
    consolidated = consolidator._generate_consolidated_content(prepared, "comprehensive")
    assert consolidated["title"] == "Unified Title"

    # Test _extract_key_facts returns [] when LLM returns unparsable content -> simulate bad response
    bad_response = MagicMock()
    bad_response.content = "not a json"
    fake_llm.invoke.return_value = bad_response
    facts = consolidator._extract_key_facts(prepared)
    assert facts == []  # fallback on parsing error

    # Now simulate good LLM again for full consolidation
    fake_llm.invoke.return_value = fake_llm_response
    consolidated_content = consolidator._generate_consolidated_content(prepared, "comprehensive")
    consolidated_article = consolidator._build_consolidated_article(sample_articles, consolidated_content)

    # Check consolidated article structure
    assert consolidated_article["title"] == consolidated_content["title"]
    assert consolidated_article["authors"]
    assert "consolidation_metadata" in consolidated_article
    assert consolidated_article["consolidation_metadata"]["model_used"] == "fake-model-1.0"

    # When cluster length == 1, consolidate_cluster should return that article unchanged
    single = [sample_articles[0].copy()]
    single_res = consolidator.consolidate_cluster(single)
    # because cluster length 1 returns article itself
    assert single_res == single[0]
