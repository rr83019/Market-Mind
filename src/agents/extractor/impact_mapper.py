from typing import List, Tuple
from collections import defaultdict

from src.agents.extractor.entity_extractor import IndianStockKnowledgeBase
from src.agents.extractor.sentiment_analyzer import SentimentAnalyzer
from src.schema.extractor_schema import Entity, StockImpact, SentimentPolarity, ImpactType


class ImpactMapper:
    """
    Maps extracted entities to stock impacts with confidence scores

    Confidence levels:
    - Direct mention: 1.0 (100%)
    - Sector-wide: 0.6-0.8 (60-80%)
    - Regulatory: variable based on regulator and sector
    - Supply chain: 0.5-0.7 (50-70%)
    """

    def __init__(self):
        self.kb = IndianStockKnowledgeBase()
        self.sentiment_analyzer = SentimentAnalyzer()

    def map_impacts(
            self,
            companies: List[Entity],
            sectors: List[Entity],
            regulators: List[Entity],
            events: List[Entity],
            text: str
    ) -> Tuple[List[StockImpact], SentimentPolarity]:
        """
        Map all entities to stock impacts with confidence scores
        """
        impacts = []

        # Analyze overall sentiment
        sentiment = self.sentiment_analyzer.analyze(text)

        # 1. Direct company mentions (confidence: 1.0)
        direct_impacts = self._map_direct_impacts(companies, sentiment, text)
        impacts.extend(direct_impacts)

        # 2. Sector-wide impacts (confidence: 0.6-0.8)
        sector_impacts = self._map_sector_impacts(sectors, sentiment, text)
        impacts.extend(sector_impacts)

        # 3. Regulatory impacts (variable confidence)
        regulatory_impacts = self._map_regulatory_impacts(regulators, sectors, sentiment, text)
        impacts.extend(regulatory_impacts)

        # 4. Event-based impacts
        event_impacts = self._map_event_impacts(events, companies, sectors, sentiment, text)
        impacts.extend(event_impacts)

        # Deduplicate and merge impacts
        merged_impacts = self._merge_impacts(impacts)

        return merged_impacts, sentiment

    def _map_direct_impacts(
            self,
            companies: List[Entity],
            sentiment: SentimentPolarity,
            text: str
    ) -> List[StockImpact]:
        """Map direct company mentions to stock impacts"""
        impacts = []

        for company in companies:
            # Get stock symbol
            symbol = self.kb.get_stock_symbol(company.text)

            if not symbol:
                # Try normalized name
                if company.normalized_name:
                    symbol = self.kb.get_stock_symbol(company.normalized_name)

            if symbol:
                company_name = self.kb.get_company_name(symbol) or company.text
                sector = self.kb.get_company_sector(symbol)

                impacts.append(StockImpact(
                    symbol=symbol,
                    company_name=company_name,
                    confidence=1.0,  # Direct mention = 100% confidence
                    impact_type=ImpactType.DIRECT,
                    sentiment=sentiment,
                    reasoning=f"Direct mention: '{company.text}' in article",
                    sector=sector
                ))

        return impacts

    def _map_sector_impacts(
            self,
            sectors: List[Entity],
            sentiment: SentimentPolarity,
            text: str
    ) -> List[StockImpact]:
        """Map sector mentions to stock impacts (60-80% confidence)"""
        impacts = []

        for sector_entity in sectors:
            sector_name = sector_entity.normalized_name or sector_entity.text

            # Get all stocks in this sector
            stocks = self.kb.get_sector_stocks(sector_name)

            if stocks:
                # Base confidence for sector-wide impact
                base_confidence = 0.70

                # Adjust based on context
                confidence = self._calibrate_sector_confidence(
                    text, sector_name, base_confidence
                )

                for symbol in stocks:
                    company_name = self.kb.get_company_name(symbol)

                    impacts.append(StockImpact(
                        symbol=symbol,
                        company_name=company_name or symbol,
                        confidence=confidence,
                        impact_type=ImpactType.SECTOR_WIDE,
                        sentiment=sentiment,
                        reasoning=f"Sector-wide impact on {sector_name}",
                        sector=sector_name
                    ))

        return impacts

    def _map_regulatory_impacts(
            self,
            regulators: List[Entity],
            sectors: List[Entity],
            sentiment: SentimentPolarity,
            text: str
    ) -> List[StockImpact]:
        """Map regulatory mentions to stock impacts (variable confidence)"""
        impacts = []

        for regulator_entity in regulators:
            regulator_info = self.kb.get_regulator_info(regulator_entity.text)

            if not regulator_info:
                continue

            # Get affected sectors
            affected_sectors = regulator_info['sectors']
            base_impact = regulator_info['impact_level']

            # If "All" sectors, use sectors mentioned in article
            if 'All' in affected_sectors:
                if sectors:
                    affected_sectors = [s.normalized_name or s.text for s in sectors]
                else:
                    # Apply to major indices
                    affected_sectors = ['Banking', 'IT', 'Pharma']

            for sector in affected_sectors:
                stocks = self.kb.get_sector_stocks(sector)

                for symbol in stocks:
                    company_name = self.kb.get_company_name(symbol)

                    # Confidence based on regulator impact level
                    confidence = base_impact * 0.85  # Scale down slightly

                    impacts.append(StockImpact(
                        symbol=symbol,
                        company_name=company_name or symbol,
                        confidence=confidence,
                        impact_type=ImpactType.REGULATORY,
                        sentiment=sentiment,
                        reasoning=f"Regulatory impact by {regulator_entity.text}",
                        sector=sector
                    ))

        return impacts

    def _map_event_impacts(
            self,
            events: List[Entity],
            companies: List[Entity],
            sectors: List[Entity],
            sentiment: SentimentPolarity,
            text: str
    ) -> List[StockImpact]:
        """Map financial events to impacts"""
        impacts = []

        # Check for known financial events
        text_lower = text.lower()

        for event_name, event_info in self.kb.financial_events.items():
            if event_name in text_lower:
                # Apply to mentioned companies
                for company in companies:
                    symbol = self.kb.get_stock_symbol(company.text)
                    if symbol:
                        company_name = self.kb.get_company_name(symbol)
                        sector = self.kb.get_company_sector(symbol)

                        # Event sentiment overrides general sentiment if strong
                        event_sentiment = self._map_event_sentiment(event_info['sentiment'])

                        impacts.append(StockImpact(
                            symbol=symbol,
                            company_name=company_name or company.text,
                            confidence=event_info['impact'],
                            impact_type=ImpactType.DIRECT,
                            sentiment=event_sentiment,
                            reasoning=f"Event: {event_name}",
                            sector=sector
                        ))

        return impacts

    def _calibrate_sector_confidence(
            self,
            text: str,
            sector: str,
            base_confidence: float
    ) -> float:
        """Calibrate sector impact confidence based on context"""
        text_lower = text.lower()
        sector_lower = sector.lower()

        # Keywords that indicate strong sector-wide impact
        strong_indicators = [
            'all', 'entire', 'whole', 'across', 'industry-wide',
            f'all {sector_lower}', f'{sector_lower} sector'
        ]

        # Keywords that indicate weak sector-wide impact
        weak_indicators = [
            'some', 'few', 'select', 'certain', 'specific'
        ]

        for indicator in strong_indicators:
            if indicator in text_lower:
                return min(base_confidence + 0.1, 0.8)  # Max 80%

        for indicator in weak_indicators:
            if indicator in text_lower:
                return max(base_confidence - 0.1, 0.6)  # Min 60%

        return base_confidence

    def _map_event_sentiment(self, event_sentiment: str) -> SentimentPolarity:
        """Map event sentiment to polarity"""
        mapping = {
            'positive': SentimentPolarity.POSITIVE,
            'negative': SentimentPolarity.NEGATIVE,
            'neutral': SentimentPolarity.NEUTRAL,
            'mixed': SentimentPolarity.MIXED
        }
        return mapping.get(event_sentiment, SentimentPolarity.NEUTRAL)

    def _merge_impacts(self, impacts: List[StockImpact]) -> List[StockImpact]:
        """Merge duplicate stock impacts, keeping highest confidence"""
        if not impacts:
            return []

        # Group by symbol
        symbol_impacts = defaultdict(list)
        for impact in impacts:
            symbol_impacts[impact.symbol].append(impact)

        merged = []
        for symbol, impact_list in symbol_impacts.items():
            if len(impact_list) == 1:
                merged.append(impact_list[0])
            else:
                # Merge multiple impacts for same stock
                # Keep highest confidence, combine reasoning
                best_impact = max(impact_list, key=lambda x: x.confidence)

                # Combine reasoning
                reasonings = [imp.reasoning for imp in impact_list if imp.reasoning]
                combined_reasoning = "; ".join(set(reasonings))

                best_impact.reasoning = combined_reasoning
                merged.append(best_impact)

        # Sort by confidence
        merged.sort(key=lambda x: x.confidence, reverse=True)

        return merged
