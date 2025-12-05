import json
from datetime import datetime
from typing import Dict, Any

from langchain_core.messages import AIMessage

from src.schema.postgres_schema import SearchQuery, QueryType
from src.config import config
from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class NaturalLanguageQueryParser:
    """
    Parses natural language queries using an LLM to extract intent and parameters
    """

    def __init__(self, llm_client):
        """
        Initialize with optional API client
        If not provided, will use requests to call Claude API
        """
        self.llm_client = get_chat_model()
        self.logger = Logger(__name__).get_logger()

    def _build_system_prompt(self, user_query: str) -> str:
        """Build the system prompt for the LLM"""
        return f"""You are a query parser that extracts structured search parameters from natural language queries.

            Analyze the user's query and respond with ONLY a JSON object (no markdown, no preamble) with these fields:
            
            {{
              "query_text": "core search terms without filters",
              "query_type": "one of: SEMANTIC, KEYWORD, HYBRID, AGGREGATION",
              "filters": {{
                "source": "extracted source name or null",
                "categories": ["list of categories"] or null,
                "date_from": "ISO date YYYY-MM-DD or null",
                "date_to": "ISO date YYYY-MM-DD or null"
              }},
              "limit": integer between 1 and {config.MAX_RESULTS}
            }}
            
            Query Type Guidelines:
            - SEMANTIC: queries asking for similar/related content, conceptual matches
            - KEYWORD: queries asking for exact matches, specific terms
            - AGGREGATION: queries asking for counts, statistics, totals
            - HYBRID: general searches (default when unclear)
            
            Date Interpretation (today is {datetime.now().strftime('%Y-%m-%d')}):
            - "today": date_from = today
            - "yesterday": date_from and date_to = yesterday
            - "last week/past week": date_from = 7 days ago
            - "last month/past month": date_from = 30 days ago
            - "this week": date_from = start of current week (Monday)
            
            Extract only the core search intent for query_text, removing temporal phrases, source qualifiers, and filter keywords.
            
            User Query: {user_query}
            """

    def parse(self, natural_query: str) -> SearchQuery:
        """Parse natural language query using LLM"""

        # Call LLM
        prompt = self._build_system_prompt(natural_query)
        llm_response = self._call_llm(prompt)

        # Parse LLM response
        parsed_data = json.loads(llm_response.content)

        # Create SearchQuery object
        return SearchQuery(
            query_text=parsed_data.get('query_text', natural_query),
            query_type=QueryType[parsed_data.get('query_type', 'HYBRID')],
            filters=parsed_data.get('filters', {}),
            limit=parsed_data.get('limit', config.DEFAULT_LIMIT)
        )

    def _call_llm(self, prompt: str) -> AIMessage | None:
        """
        Call LLM API - adapt this to your specific LLM client
        """
        try:
            response = self.llm_client.invoke(prompt)
            return response

        except Exception as e:
            self.logger.error(f"LLM API error: {e}")
            return None