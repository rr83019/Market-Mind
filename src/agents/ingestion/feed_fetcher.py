from typing import List, Dict, Optional, Any

import feedparser
import requests

from src.utils.ingestion_utils import DataSanitizer
from src.utils.logger import Logger


class SourceMapper:
    """Maps domains to friendly source names"""

    SOURCE_MAP = {
        'economictimes.indiatimes.com': 'Economic Times',
        'moneycontrol.com': 'MoneyControl',
        'business-standard.com': 'Business Standard',
        'livemint.com': 'LiveMint',
        'financialexpress.com': 'Financial Express',
        'bloombergquint.com': 'BloombergQuint',
    }

    @classmethod
    def get_name(cls, domain: str) -> str:
        """Get friendly source name from domain"""
        return cls.SOURCE_MAP.get(domain, domain)


class FeedConfiguration:
    """RSS feed sources configuration"""

    INDIAN_FINANCIAL_NEWS_FEEDS = [
        # Economic Times
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms",

        # MoneyControl
        "https://www.moneycontrol.com/rss/latestnews.xml",
        "https://www.moneycontrol.com/rss/marketedge.xml",

        # Business Standard
        "https://www.business-standard.com/rss/home_page_top_stories.rss",
        "https://www.business-standard.com/rss/markets-106.rss",

        # LiveMint
        "https://www.livemint.com/rss/markets",
        "https://www.livemint.com/rss/money",

        # Financial Express
        "https://www.financialexpress.com/market/rss",
        "https://www.financialexpress.com/economy/rss",

        # BloombergQuint
        "https://www.bloombergquint.com/feed",
    ]



class FeedFetcher:
    """Handles RSS feed fetching"""

    def __init__(self, timeout: int = 10):
        self.logger = Logger().get_logger()
        self.timeout = timeout

    def fetch_feed(self, feed_url: str) -> tuple[List[Dict[str, Any]], Optional[Dict[str, str]]]:
        """
        Fetch a single RSS feed
        Returns: (articles, error_info)
        """
        try:
            self.logger.info(f"Fetching: {feed_url}")

            response = requests.get(feed_url, timeout=self.timeout)
            response.raise_for_status()

            feed = feedparser.parse(response.content)

            if feed.bozo:
                self.logger.info(f"Warning: Feed has parsing issues")

            articles = []
            for entry in feed.entries:
                sanitized_entry = DataSanitizer.sanitize(entry)
                feed_info = DataSanitizer.sanitize(feed.feed) if hasattr(feed, 'feed') else {}

                articles.append({
                    'feed_url': feed_url,
                    'entry': sanitized_entry,
                    'feed_info': feed_info
                })

            self.logger.info(f"Fetched {len(articles)} articles")
            return articles, None

        except Exception as e:
            error_info = {'feed_url': feed_url, 'error': str(e)}
            self.logger.error(f"Failed: {str(e)}")
            return [], error_info

    def fetch_all(self, feed_urls: List[str]) -> tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Fetch all RSS feeds"""
        all_articles = []
        all_errors = []

        for feed_url in feed_urls:
            articles, error = self.fetch_feed(feed_url)
            all_articles.extend(articles)
            if error:
                all_errors.append(error)

        return all_articles, all_errors