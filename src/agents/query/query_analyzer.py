import json
from typing import List

from src.schema.query_schema import QueryIntent
from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class QueryAnalyzer:
    """
    Uses LLM to understand queries and extract entities dynamically
    No predefined knowledge base - learns from context
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.client = get_chat_model()

    def analyze_with_llm(self, query: str) -> QueryIntent:
        """Use Claude to analyze query"""

        prompt = f"""Analyze this financial news query and extract structured information.

        Query: "{query}"
        
        Please analyze and provide:
        
        1. INTENT TYPE: What is the primary intent? Choose one:
           - company_specific: Query about specific company/companies
           - sector_wide: Query about entire sector/industry
           - regulatory: Query about regulator, policy, or regulations
           - thematic: Query about themes like "interest rates", "inflation", "growth"
           - person_specific: Query about specific person
           - event_based: Query about events like dividends, mergers, earnings
           - temporal: Query focused on time period
           - hybrid: Combination of above
        
        2. ENTITIES: Extract all mentioned entities:
           - Companies (e.g., "HDFC Bank", "Reliance", "TCS")
           - Sectors (e.g., "Banking", "IT", "Pharma", "Energy")
           - Regulators (e.g., "RBI", "SEBI", "TRAI")
           - People (e.g., names of CEOs, officials)
           - Themes (e.g., "interest rate", "inflation", "growth", "dividend")
           - Events (e.g., "earnings", "merger", "IPO")
        
        3. RELATIONSHIPS: Infer relationships:
           - Which companies belong to which sectors?
           - Which regulators oversee which sectors?
           - What themes are related to the query?
        
        4. TIME CONTEXT: Is there any temporal aspect? (e.g., "recent", "last week", "Q4")
        
        5. SEARCH STRATEGY: What's the best retrieval approach?
           - Direct only: Just find exact mentions
           - With sector context: Include sector-wide news
           - With regulatory context: Include regulatory news
           - Full context: Include all related news
        
        Provide your analysis in this EXACT JSON format:
        {{
          "intent_type": "...",
          "confidence": 0.95,
          "reasoning": "explanation of your analysis",
          "companies": ["Company1", "Company2"],
          "sectors": ["Sector1"],
          "regulators": ["Regulator1"],
          "people": ["Person1"],
          "themes": ["theme1", "theme2"],
          "events": ["event1"],
          "company_sector_mappings": {{"Company1": "Sector1"}},
          "sector_regulator_mappings": {{"Sector1": ["Regulator1"]}},
          "theme_implications": ["implication1", "implication2"],
          "time_context": "recent/last_week/null",
          "search_strategy": "with_sector_context"
        }}
        
        Be precise and only include entities you're confident about. Return ONLY the JSON, no other text."""

        try:
            response = self.client.invoke(prompt)
            analysis = json.loads(response.content)

            # Create QueryIntent
            intent = QueryIntent(
                original_query=query,
                intent_type=analysis.get('intent_type', 'hybrid'),
                confidence=analysis.get('confidence', 0.8),
                reasoning=analysis.get('reasoning', ''),
                companies=analysis.get('companies', []),
                sectors=analysis.get('sectors', []),
                regulators=analysis.get('regulators', []),
                people=analysis.get('people', []),
                themes=analysis.get('themes', []),
                events=analysis.get('events', []),
                company_sector_mappings=analysis.get('company_sector_mappings', {}),
                sector_regulator_mappings=analysis.get('sector_regulator_mappings', {}),
                theme_implications=analysis.get('theme_implications', []),
                time_context=analysis.get('time_context')
            )

            self.logger.info(f"LLM Analysis Complete")
            self.logger.info(f"Intent: {intent.intent_type}")
            self.logger.info(f"Confidence: {intent.confidence:.2f}")
            self.logger.info(f"Entities: {len(intent.companies)} companies, {len(intent.sectors)} sectors")

            return intent

        except Exception as e:
            self.logger.error(f"LLM analysis failed: {str(e)}")
            self.logger.warning("Falling back to rule-based analysis")
            return self._analyze_fallback(query)

    def _analyze_fallback(self, query: str) -> QueryIntent:
        """Fallback analysis without LLM"""
        query_lower = query.lower()

        # Simple heuristics
        intent_type = "hybrid"
        if "sector" in query_lower or "industry" in query_lower:
            intent_type = "sector_wide"
        elif any(reg in query_lower for reg in ["rbi", "sebi", "policy", "regulation"]):
            intent_type = "regulatory"
        elif any(theme in query_lower for theme in ["rate", "inflation", "growth", "impact"]):
            intent_type = "thematic"

        # Extract basic entities
        companies = self._extract_companies_fallback(query)
        sectors = self._extract_sectors_fallback(query)
        regulators = self._extract_regulators_fallback(query)
        themes = self._extract_themes_fallback(query)

        return QueryIntent(
            original_query=query,
            intent_type=intent_type,
            confidence=0.6,  # Lower confidence for fallback
            reasoning="Fallback analysis (no LLM)",
            companies=companies,
            sectors=sectors,
            regulators=regulators,
            themes=themes
        )

    def _extract_companies_fallback(self, query: str) -> List[str]:
        """Simple company extraction"""
        companies = []
        company_keywords = ["Bank", "Industries", "Motors", "Pharma", "Ltd", "Limited"]
        words = query.split()

        for i, word in enumerate(words):
            if any(kw in word for kw in company_keywords):
                if i > 0:
                    companies.append(f"{words[i - 1]} {word}")

        return companies

    def _extract_sectors_fallback(self, query: str) -> List[str]:
        """Simple sector extraction"""
        sectors = []
        sector_keywords = {
            "banking": "Banking",
            "bank": "Banking",
            "IT": "IT",
            "pharma": "Pharmaceuticals",
            "auto": "Automobile",
            "energy": "Energy"
        }

        query_lower = query.lower()
        for keyword, sector in sector_keywords.items():
            if keyword in query_lower:
                sectors.append(sector)

        return sectors

    def _extract_regulators_fallback(self, query: str) -> List[str]:
        """Simple regulator extraction"""
        regulators = []
        regulator_keywords = ["RBI", "SEBI", "TRAI", "IRDAI"]

        for reg in regulator_keywords:
            if reg in query:
                regulators.append(reg)

        return regulators

    def _extract_themes_fallback(self, query: str) -> List[str]:
        """Simple theme extraction"""
        themes = []
        theme_keywords = [
            "interest rate", "inflation", "growth", "dividend",
            "earnings", "profit", "loss", "expansion"
        ]

        query_lower = query.lower()
        for theme in theme_keywords:
            if theme in query_lower:
                themes.append(theme)

        return themes