from typing import List, Dict, Any

from src.schema.query_schema import QueryIntent, ExpandedContext
from src.utils.logger import Logger


class QueryBuilder:
    """
    Converts LLM-expanded context into structured queries for storage agent
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()

    def build_storage_queries(
            self,
            query_intent: QueryIntent,
            expanded_context: ExpandedContext
    ) -> List[Dict[str, Any]]:
        """
        Build optimized queries for storage agent execution

        Returns structured queries that storage agent can execute:
        - Keyword searches
        - Semantic searches
        - Filtered searches
        - Hybrid combinations
        """
        self.logger.info("Building storage agent queries")

        queries = []

        # Use LLM-generated structured queries if available
        if expanded_context.structured_queries:
            queries = expanded_context.structured_queries
        else:
            # Build queries from expansion
            queries = self._build_queries_from_expansion(
                query_intent,
                expanded_context
            )

        # Optimize and deduplicate
        queries = self._optimize_queries(queries)

        self.logger.info(f"Built {len(queries)} optimized storage queries")

        return queries

    def _build_queries_from_expansion(
            self,
            query_intent: QueryIntent,
            expanded_context: ExpandedContext
    ) -> List[Dict[str, Any]]:
        """Build queries from expanded context"""
        queries = []

        # 1. Direct entity queries
        for company in query_intent.companies:
            queries.append({
                'query_type': 'keyword',
                'query_text': company,
                'filters': {},
                'weight': 1.0,
                'reasoning': f'Direct company mention: {company}'
            })

        # 2. Sector queries
        all_sectors = list(set(
            query_intent.sectors +
            expanded_context.expanded_entities.get('additional_sectors', [])
        ))

        for sector in all_sectors:
            queries.append({
                'query_type': 'keyword',
                'query_text': sector,
                'filters': {'sector': sector},
                'weight': 0.8,
                'reasoning': f'Sector-wide search: {sector}'
            })

        # 3. Regulatory queries
        for regulator in query_intent.regulators:
            queries.append({
                'query_type': 'keyword',
                'query_text': regulator,
                'filters': {},
                'weight': 0.9,
                'reasoning': f'Regulatory news: {regulator}'
            })

        # 4. Thematic semantic search
        if query_intent.themes:
            theme_query = ' '.join(query_intent.themes)
            queries.append({
                'query_type': 'semantic',
                'query_text': theme_query,
                'filters': {},
                'weight': 0.7,
                'reasoning': f'Thematic search: {theme_query}'
            })

        return queries

    def _optimize_queries(
            self,
            queries: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Optimize and deduplicate queries"""
        # Remove duplicates
        seen = set()
        optimized = []

        for query in queries:
            key = (query['query_type'], query['query_text'])
            if key not in seen:
                seen.add(key)
                optimized.append(query)

        # Sort by weight (importance)
        optimized.sort(key=lambda x: x.get('weight', 0.5), reverse=True)

        return optimized