from typing import Dict, Optional, List, Any

from src.agents.ingestion.feed_fetcher import SourceMapper
from src.schema.ingestion_schema import CanonicalArticle, ArticleMetadata, ArticleSource
from src.utils.ingestion_utils import TextUtility, DateUtility, URLUtility
from src.utils.logger import Logger


class ArticleNormalizer:
    """Normalizes raw RSS articles to canonical format"""

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.scraped_date = DateUtility.current_utc_iso()

    def normalize(self, raw_article: Dict[str, Any]) -> Optional[CanonicalArticle]:
        """Normalize a single raw article"""
        try:
            entry = raw_article['entry']

            # Extract basic fields
            title = entry.get('title', '').strip() if isinstance(entry, dict) else ''
            url = entry.get('link', '') if isinstance(entry, dict) else ''

            if not title or not url:
                return None

            # Generate unique ID
            article_id = URLUtility.generate_article_id(url, title)

            # Extract description
            description = self._extract_description(entry)

            # Extract content
            content = self._extract_content(entry, description)

            # Extract source
            domain = URLUtility.extract_domain(url)
            source = ArticleSource(
                name=SourceMapper.get_name(domain),
                domain=domain
            )

            # Extract authors
            authors = self._extract_authors(entry)

            # Extract dates
            published_date = DateUtility.normalize_date(
                entry.get('published_parsed') or entry.get('updated_parsed')
                if isinstance(entry, dict) else None
            )

            # Extract categories and tags
            categories, tags = self._extract_taxonomy(entry)

            # Extract image
            image_url = self._extract_image(entry)

            # Calculate metadata
            word_count = len(content.split())
            reading_time = TextUtility.calculate_reading_time(content)

            metadata = ArticleMetadata(
                word_count=word_count,
                reading_time_minutes=reading_time
            )

            return CanonicalArticle(
                article_id=article_id,
                title=title,
                description=description[:500] if description else '',
                content=content,
                url=url,
                source=source,
                authors=authors,
                published_date=published_date,
                scraped_date=self.scraped_date,
                categories=categories,
                tags=tags,
                image_url=image_url,
                language='en',
                metadata=metadata
            )

        except Exception as e:
            self.logger.error(f"Failed to normalize article: {str(e)}")
            return None

    def _extract_description(self, entry: Dict) -> str:
        """Extract description from entry"""
        if not isinstance(entry, dict):
            return ''

        if 'summary' in entry:
            return TextUtility.extract_from_html(entry.get('summary', ''))
        elif 'description' in entry:
            return TextUtility.extract_from_html(entry.get('description', ''))
        return ''

    def _extract_content(self, entry: Dict, default: str) -> str:
        """Extract content from entry"""
        if not isinstance(entry, dict) or 'content' not in entry:
            return default

        content_obj = entry.get('content')
        if isinstance(content_obj, list) and content_obj and isinstance(content_obj[0], dict):
            return TextUtility.extract_from_html(content_obj[0].get('value', ''))
        elif isinstance(content_obj, str):
            return TextUtility.extract_from_html(content_obj)

        return default

    def _extract_authors(self, entry: Dict) -> List[str]:
        """Extract authors from entry"""
        authors = []
        if not isinstance(entry, dict):
            return authors

        if 'author' in entry and entry.get('author'):
            authors.append(entry.get('author'))

        if 'authors' in entry and entry.get('authors'):
            for author in entry.get('authors'):
                if isinstance(author, dict):
                    authors.append(author.get('name', ''))
                else:
                    authors.append(str(author))

        return [a.strip() for a in authors if a and str(a).strip()]

    def _extract_taxonomy(self, entry: Dict) -> tuple[List[str], List[str]]:
        """Extract categories and tags from entry"""
        categories = []
        tags = []

        if not isinstance(entry, dict):
            return categories, tags

        # Extract tags
        if 'tags' in entry and entry.get('tags'):
            for tag in entry.get('tags'):
                if isinstance(tag, dict):
                    tag_term = tag.get('term', '').lower()
                else:
                    tag_term = str(tag).lower()
                if tag_term:
                    tags.append(tag_term)

        # Extract category
        if 'category' in entry and entry.get('category'):
            categories.append(str(entry.get('category')).lower())

        return categories, tags

    def _extract_image(self, entry: Dict) -> Optional[str]:
        """Extract image URL from entry"""
        if not isinstance(entry, dict):
            return None

        # Try media_content
        if 'media_content' in entry and entry.get('media_content'):
            mc = entry.get('media_content')
            if isinstance(mc, list) and mc and isinstance(mc[0], dict):
                return mc[0].get('url')

        # Try media_thumbnail
        if 'media_thumbnail' in entry and entry.get('media_thumbnail'):
            mt = entry.get('media_thumbnail')
            if isinstance(mt, list) and mt and isinstance(mt[0], dict):
                return mt[0].get('url')

        # Try enclosures
        if 'enclosures' in entry and entry.get('enclosures'):
            enc = entry.get('enclosures')
            if isinstance(enc, list) and enc and isinstance(enc[0], dict):
                return enc[0].get('href')

        return None
