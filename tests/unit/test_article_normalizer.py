import pytest
from unittest.mock import patch, MagicMock

from src.agents.ingestion.article_normalizer import ArticleNormalizer
from src.schema.ingestion_schema import CanonicalArticle


@pytest.fixture
def normalizer():
    return ArticleNormalizer()


def test_normalize_success(normalizer):
    raw_article = {
        "entry": {
            "title": "Market rallies",
            "link": "https://example.com/news1",
            "summary": "<p>Stock markets surged today...</p>",
            "content": [{"value": "<div>Full content here</div>"}],
            "authors": [{"name": "John Doe"}],
            "published_parsed": None,
            "tags": [{"term": "Markets"}],
            "category": "Finance",
            "media_content": [{"url": "https://img.com/1.jpg"}]
        }
    }

    with (
        patch("src.utils.ingestion_utils.URLUtility.generate_article_id", return_value="abc123"),
        patch("src.utils.ingestion_utils.URLUtility.extract_domain", return_value="example.com"),
        patch("src.utils.ingestion_utils.TextUtility.extract_from_html", return_value="Clean text"),
        patch("src.utils.ingestion_utils.TextUtility.calculate_reading_time", return_value=1),
        patch("src.utils.ingestion_utils.DateUtility.normalize_date", return_value="2024-01-01")
    ):
        article = normalizer.normalize(raw_article)

    assert isinstance(article, CanonicalArticle)
    assert article.article_id == "abc123"
    assert article.title == "Market rallies"
    assert article.source.domain == "example.com"
    assert article.metadata.word_count > 0
    assert article.image_url == "https://img.com/1.jpg"


def test_normalize_missing_title(normalizer):
    raw_article = {"entry": {"link": "https://example.com"}}
    assert normalizer.normalize(raw_article) is None


def test_extract_description_summary(normalizer):
    entry = {"summary": "<p>Hello</p>"}
    with patch("src.utils.ingestion_utils.TextUtility.extract_from_html", return_value="Hello"):
        assert normalizer._extract_description(entry) == "Hello"


def test_extract_content_list(normalizer):
    entry = {"content": [{"value": "<p>Body</p>"}]}
    with patch("src.utils.ingestion_utils.TextUtility.extract_from_html", return_value="Body"):
        assert normalizer._extract_content(entry, "") == "Body"


def test_extract_authors_multiple(normalizer):
    entry = {
        "authors": [{"name": "A"}, {"name": "B"}],
        "author": "C"
    }
    result = normalizer._extract_authors(entry)
    assert set(result) == {"A", "B", "C"}


def test_extract_image_media_content(normalizer):
    entry = {"media_content": [{"url": "https://img.com/a.jpg"}]}
    assert normalizer._extract_image(entry) == "https://img.com/a.jpg"


def test_extract_taxonomy(normalizer):
    entry = {
        "tags": [{"term": "Markets"}],
        "category": "Finance"
    }
    categories, tags = normalizer._extract_taxonomy(entry)
    assert categories == ["finance"]
    assert tags == ["markets"]
