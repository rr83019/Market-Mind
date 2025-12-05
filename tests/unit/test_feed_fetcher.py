import pytest
from unittest.mock import patch, MagicMock

from src.agents.ingestion.feed_fetcher import FeedFetcher


@pytest.fixture
def fetcher():
    return FeedFetcher(timeout=5)


def test_fetch_feed_success(fetcher):
    mock_feed = MagicMock()
    mock_feed.entries = [{"title": "A"}]
    mock_feed.feed = {"title": "Feed Title"}
    mock_feed.bozo = False

    with patch("requests.get") as mock_get, \
         patch("feedparser.parse", return_value=mock_feed), \
         patch("src.utils.ingestion_utils.DataSanitizer.sanitize", side_effect=lambda x: x):

        mock_get.return_value.status_code = 200
        mock_get.return_value.content = b"x"

        articles, error = fetcher.fetch_feed("http://feed.com/rss")

    assert error is None
    assert len(articles) == 1


def test_fetch_feed_failure(fetcher):
    with patch("requests.get", side_effect=Exception("timeout")):
        articles, error = fetcher.fetch_feed("http://bad-feed.com/rss")

    assert articles == []
    assert error["error"] == "timeout"


def test_fetch_all(fetcher):
    with patch.object(fetcher, "fetch_feed", return_value=([{"a": 1}], None)):
        articles, errors = fetcher.fetch_all(["url1", "url2"])

    assert len(articles) == 2
    assert errors == []
