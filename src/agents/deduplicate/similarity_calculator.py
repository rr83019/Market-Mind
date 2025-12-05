from typing import Dict

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from src.config import config
from src.schema.postgres_schema import Article
from src.storage.chromadb_manager import ChromaDBManager


class SimilarityCalculator:
    """Advanced similarity calculation with multiple signals"""

    def __init__(self, chroma_client: ChromaDBManager):
        self.chroma_client = chroma_client

    def calculate_similarity(
            self,
            article1: Article,
            article2: Article
    ) -> Dict[str, float]:
        """Calculate comprehensive similarity between two articles"""

        # 1. Title similarity (high importance)
        title_sim = self._text_similarity(
            article1.title,
            article2.title
        )

        # 2. Content similarity (high importance)
        content_sim = self._text_similarity(
            article1.content,
            article2.content
        )

        # 3. Description similarity
        desc_sim = self._text_similarity(
            article1.description,
            article2.description
        )

        # 4. URL similarity (check if same article)
        url_sim = self._url_similarity(
            article1.url,
            article2.url
        )

        # 5. Time proximity (closer in time = more likely duplicate)
        time_sim = self._temporal_similarity(
            article1.published_date,
            article2.published_date
        )

        # 6. Source diversity bonus (different sources covering same story)
        source_diversity = self._source_diversity(
            article1.source_name,
            article2.source_name
        )

        # 7. Named entity overlap (if available)
        entity_sim = self._entity_overlap(article1, article2)

        # Combined weighted score
        combined_score = (
                config.TITLE_WEIGHT * title_sim +
                config.CONTENT_WEIGHT * max(content_sim, desc_sim) +
                config.METADATA_WEIGHT * (time_sim * 0.5 + entity_sim * 0.5)
        )

        # Boost for exact URL matches
        if url_sim > 0.9:
            combined_score = 1.0

        # Boost for very high title + content similarity
        if title_sim > 0.9 and content_sim > 0.8:
            combined_score = max(combined_score, 0.95)

        return {
            'title_similarity': title_sim,
            'content_similarity': content_sim,
            'description_similarity': desc_sim,
            'url_similarity': url_sim,
            'temporal_similarity': time_sim,
            'entity_similarity': entity_sim,
            'combined_score': min(combined_score, 1.0),
            'is_duplicate': combined_score >= config.COMBINED_SIMILARITY_THRESHOLD
        }

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts"""
        if not text1 or not text2:
            return 0.0

        emb1 = self.chroma_client.embed_text(text1)
        emb2 = self.chroma_client.embed_text(text2)

        # Cosine similarity
        similarity = cosine_similarity([emb1], [emb2])[0][0]
        return float(similarity)

    def _url_similarity(self, url1: str, url2: str) -> float:
        """Check if URLs are identical or very similar"""
        if not url1 or not url2:
            return 0.0

        # Normalize URLs
        url1_clean = url1.lower().strip().rstrip('/')
        url2_clean = url2.lower().strip().rstrip('/')

        if url1_clean == url2_clean:
            return 1.0

        # Check if one URL contains the other (redirects, shortened URLs)
        if url1_clean in url2_clean or url2_clean in url1_clean:
            return 0.95

        return 0.0

    def _temporal_similarity(self, date1: str, date2: str) -> float:
        """Calculate temporal proximity between articles"""
        if not date1 or not date2:
            return 0.5

        try:
            from dateutil import parser
            dt1 = parser.parse(date1)
            dt2 = parser.parse(date2)

            # Calculate hour difference
            time_diff_hours = abs((dt1 - dt2).total_seconds()) / 3600

            # Articles within TIME_WINDOW_HOURS get higher similarity
            if time_diff_hours <= config.TIME_WINDOW_HOURS:
                # Exponential decay
                similarity = np.exp(-time_diff_hours / config.TIME_WINDOW_HOURS)
                return float(similarity)
            else:
                return 0.0
        except:
            return 0.5

    def _source_diversity(
            self,
            name1: str,
            name2: str
    ) -> float:
        """Check if articles are from different sources (positive signal)"""

        if name1 and name2 and name1 != name2:
            return 1.0  # Different sources covering same story
        elif name1 == name2:
            return 0.5  # Same source
        else:
            return 0.5

    def _entity_overlap(
            self,
            article1: Article,
            article2: Article
    ) -> float:
        """Calculate overlap of key entities (simplified)"""
        # Extract potential entities from tags and categories
        entities1 = set(
            article1.tags +
            article1.categories
        )
        entities2 = set(
            article2.tags +
            article2.categories
        )

        if not entities1 or not entities2:
            return 0.5

        # Jaccard similarity
        intersection = len(entities1.intersection(entities2))
        union = len(entities1.union(entities2))

        if union == 0:
            return 0.5

        return intersection / union

