import json
from typing import Optional, List, Dict, Any

from src.schema.query_schema import QueryIntent, ExpandedContext
from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class ContextExpander:
    """
    Uses LLM to intelligently expand query context
    Discovers relationships dynamically without predefined knowledge base
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.client = get_chat_model()

    def expand_context(
            self,
            query_intent: QueryIntent,
            available_documents_sample: Optional[List[Dict[str, Any]]] = None
    ) -> ExpandedContext:
        """
        Expand query context using LLM reasoning

        Args:
            query_intent: Analyzed query intent
            available_documents_sample: Sample of available documents to understand corpus
        """
        self.logger.info(f"Expanding context with LLM")

        try:
            return self._expand_with_llm(query_intent, available_documents_sample)
        except:
            return self._expand_fallback(query_intent)

    def _expand_with_llm(
            self,
            query_intent: QueryIntent,
            available_documents_sample: Optional[List[Dict[str, Any]]] = None
    ) -> ExpandedContext:
        """Use LLM to expand context intelligently"""

        # Prepare document sample context
        doc_context = ""
        if available_documents_sample:
            doc_titles = [doc.get('title', '') for doc in available_documents_sample[:10]]
            doc_context = f"\n\nAvailable documents sample (titles):\n" + "\n".join(
                f"- {title}" for title in doc_titles)

        prompt = f"""You are a financial news retrieval expert. Given a query intent, expand the context to retrieve the most relevant documents.

        Original Query: "{query_intent.original_query}"
        
        Query Analysis:
        - Intent Type: {query_intent.intent_type}
        - Companies: {query_intent.companies}
        - Sectors: {query_intent.sectors}
        - Regulators: {query_intent.regulators}
        - Themes: {query_intent.themes}
        - Reasoning: {query_intent.reasoning}
        
        {doc_context}
        
        Your task:
        1. EXPAND ENTITIES: Based on the query intent, what additional entities should we search for?
           - If user asks about a company, should we include sector-wide news?
           - If user asks about a sector, which companies should we include?
           - If user asks about a regulator, which sectors/companies are affected?
        
        2. DISCOVER RELATIONSHIPS: Infer relationships from the query:
           - Which companies belong to which sectors?
           - Which regulators oversee which sectors?
           - What related themes should we consider?
        
        3. SEARCH STRATEGY: Design the search approach:
           - Should we search for exact matches only?
           - Should we include related news from the same sector?
           - Should we include regulatory impact news?
           - Should we use semantic search for themes?
        
        4. GENERATE STRUCTURED QUERIES: Create specific search queries for a storage agent that can execute:
           - Keyword searches (exact matches)
           - Sector filters
           - Semantic searches (for themes)
           - Combined queries
        
        Provide your analysis in this EXACT JSON format:
        {{
          "original_entities": {{
            "companies": [...],
            "sectors": [...],
            "regulators": [...]
          }},
          "expanded_entities": {{
            "additional_companies": ["companies to add"],
            "additional_sectors": ["sectors to add"],
            "related_themes": ["related themes"],
            "affected_entities": ["entities indirectly affected"]
          }},
          "relationships": {{
            "company_to_sector": {{"CompanyName": "SectorName"}},
            "regulator_to_sectors": {{"RegulatorName": ["Sector1", "Sector2"]}},
            "theme_to_entities": {{"theme": ["entity1", "entity2"]}}
          }},
          "search_strategy": "detailed explanation of retrieval strategy",
          "reasoning": "why this expansion makes sense",
          "structured_queries": [
            {{
              "query_type": "keyword|semantic|hybrid",
              "query_text": "search query",
              "filters": {{"sector": "...", "source": "..."}},
              "weight": 1.0
            }}
          ]
        }}
        
        Be intelligent about expansion:
        - For "HDFC Bank news": Include HDFC + Banking sector news
        - For "Banking sector": Include all banks + RBI regulatory news  
        - For "RBI policy": Include RBI + affected banking sector
        - For "Interest rate": Use semantic search + include RBI + banking
        
        Return ONLY the JSON, no other text."""

        try:
            response = self.client.invoke(prompt)
            expansion = json.loads(response.content)

            # Create ExpandedContext
            context = ExpandedContext(
                original_entities=expansion.get('original_entities', {}),
                expanded_entities=expansion.get('expanded_entities', {}),
                relationships=expansion.get('relationships', {}),
                search_strategy=expansion.get('search_strategy', ''),
                reasoning=expansion.get('reasoning', ''),
                structured_queries=expansion.get('structured_queries', [])
            )

            self.logger.info(f"Context Expansion Complete")
            self.logger.info(f"Generated {len(context.structured_queries)} structured queries")

            return context

        except Exception as e:
            self.logger.error(f"LLM expansion failed: {str(e)}")
            return self._expand_fallback(query_intent)

    def _expand_fallback(self, query_intent: QueryIntent) -> ExpandedContext:
        """Fallback expansion without LLM"""

        original_entities = {
            'companies': query_intent.companies,
            'sectors': query_intent.sectors,
            'regulators': query_intent.regulators
        }

        expanded_entities = {
            'additional_companies': [],
            'additional_sectors': query_intent.sectors,  # Keep same
            'related_themes': query_intent.themes,
            'affected_entities': []
        }

        # Simple structured query
        structured_queries = [{
            'query_type': 'keyword',
            'query_text': query_intent.original_query,
            'filters': {},
            'weight': 1.0
        }]

        return ExpandedContext(
            original_entities=original_entities,
            expanded_entities=expanded_entities,
            relationships={},
            search_strategy="Simple keyword search",
            reasoning="Fallback expansion",
            structured_queries=structured_queries
        )
