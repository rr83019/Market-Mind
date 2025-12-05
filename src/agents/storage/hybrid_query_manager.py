from typing import List, Dict, Any

from src.schema.postgres_schema import SearchQuery, QueryType, Article, SearchResult
from src.storage.chromadb_manager import ChromaDBManager
from src.storage.postgres_manager import PostgreSQLManager


class HybridQueryManager:
    """
    Advanced query engine that combines:
    - PostgreSQL full-text search
    - ChromaDB semantic search
    - Result fusion and ranking
    """

    def __init__(
            self,
            postgres_manager: PostgreSQLManager,
            chroma_manager: ChromaDBManager
    ):
        self.pg = postgres_manager
        self.chroma = chroma_manager

    def search(self, search_query: SearchQuery) -> List[SearchResult]:
        """
        Execute search based on query type
        """
        if search_query.query_type == QueryType.SEMANTIC:
            return self._semantic_search(search_query)

        elif search_query.query_type == QueryType.KEYWORD:
            return self._keyword_search(search_query)

        elif search_query.query_type == QueryType.HYBRID:
            return self._hybrid_search(search_query)

        elif search_query.query_type == QueryType.STRUCTURED:
            return self._structured_search(search_query)

        elif search_query.query_type == QueryType.AGGREGATION:
            return self._aggregation_search(search_query)

        else:
            raise ValueError(f"Unknown query type: {search_query.query_type}")

    def _semantic_search(self, query: SearchQuery) -> List[SearchResult]:
        """Pure semantic/vector search"""
        # Search ChromaDB
        vector_results = self.chroma.semantic_search(
            query.query_text,
            n_results=query.limit,
            filters=query.filters
        )

        # Fetch full articles from PostgreSQL
        results = []
        for vr in vector_results:
            article_data = self.pg.get_article_by_id(vr['article_id'])
            if article_data:
                article = self._dict_to_article(article_data)
                result = SearchResult(
                    article=article,
                    score=vr['similarity'],
                    match_type='semantic',
                    highlights=[vr.get('snippet', '')]
                )
                results.append(result)

        return results

    def _keyword_search(self, query: SearchQuery) -> List[SearchResult]:
        """Full-text keyword search using PostgreSQL"""
        pg_results = self.pg.keyword_search(
            query.query_text,
            filters=query.filters,
            limit=query.limit,
            offset=query.offset
        )

        results = []
        for pg_result in pg_results:
            article = self._dict_to_article(pg_result)
            result = SearchResult(
                article=article,
                score=float(pg_result.get('rank', 0)),
                match_type='keyword',
                highlights=[pg_result.get('highlight', '')]
            )
            results.append(result)

        return results

    def _hybrid_search(self, query: SearchQuery) -> List[SearchResult]:
        """
        Hybrid search combining semantic and keyword search
        Uses Reciprocal Rank Fusion (RRF) for result merging
        """
        # Get results from both sources
        vector_results = self.chroma.semantic_search(
            query.query_text,
            n_results=query.limit * 2,  # Get more for fusion
            filters=query.filters
        )

        keyword_results = self.pg.keyword_search(
            query.query_text,
            filters=query.filters,
            limit=query.limit * 2
        )

        # Create article ID to rank mapping for both result sets
        vector_ranks = {
            vr['article_id']: i + 1
            for i, vr in enumerate(vector_results)
        }

        keyword_ranks = {
            kr['article_id']: i + 1
            for i, kr in enumerate(keyword_results)
        }

        # Get all unique article IDs
        all_article_ids = set(vector_ranks.keys()) | set(keyword_ranks.keys())

        # Apply Reciprocal Rank Fusion
        # RRF score = sum(1 / (k + rank)) where k=60 is a constant
        k = 60
        rrf_scores = {}

        for article_id in all_article_ids:
            score = 0.0
            if article_id in vector_ranks:
                score += 1.0 / (k + vector_ranks[article_id])
            if article_id in keyword_ranks:
                score += 1.0 / (k + keyword_ranks[article_id])
            rrf_scores[article_id] = score

        # Sort by RRF score
        sorted_ids = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:query.limit]

        # Fetch articles and create results
        results = []
        for article_id, rrf_score in sorted_ids:
            article_data = self.pg.get_article_by_id(article_id)
            if article_data:
                article = self._dict_to_article(article_data)

                # Determine match type
                in_vector = article_id in vector_ranks
                in_keyword = article_id in keyword_ranks
                match_type = 'hybrid' if (in_vector and in_keyword) else \
                    ('semantic' if in_vector else 'keyword')

                result = SearchResult(
                    article=article,
                    score=rrf_score,
                    match_type=match_type,
                    highlights=None
                )
                results.append(result)

        return results

    def _structured_search(self, query: SearchQuery) -> List[SearchResult]:
        """Execute structured SQL query"""
        # This assumes query_text contains SQL
        # In production, you'd want strict validation/sanitization
        sql = query.query_text
        pg_results = self.pg.structured_query(sql)

        results = []
        for pg_result in pg_results:
            article = self._dict_to_article(pg_result)
            result = SearchResult(
                article=article,
                score=1.0,
                match_type='structured'
            )
            results.append(result)

        return results

    def _aggregation_search(self, query: SearchQuery) -> List[Dict[str, Any]]:
        """Execute aggregation queries for analytics"""
        # Parse aggregation query
        # This is simplified - in production use proper query builder
        sql = query.query_text
        return self.pg.structured_query(sql)

    def _dict_to_article(self, data: Dict[str, Any]) -> Article:
        """Convert database dict to Article object"""
        return Article(
            article_id=data['article_id'],
            title=data['title'],
            description=data.get('description', ''),
            content=data.get('content', ''),
            url=data['url'],
            source_name=data['source_name'],
            source_domain=data['source_domain'],
            authors=data.get('authors', []),
            published_date=data['published_date'].isoformat() if data.get('published_date') else '',
            scraped_date=data['scraped_date'].isoformat() if data.get('scraped_date') else '',
            categories=data.get('categories', []),
            tags=data.get('tags', []),
            image_url=data.get('image_url'),
            language=data.get('language', 'en'),
            word_count=data.get('word_count', 0),
            reading_time_minutes=data.get('reading_time_minutes', 0),
            is_duplicate=data.get('is_duplicate', False),
            duplicate_cluster_id=data.get('duplicate_cluster_id')
        )
