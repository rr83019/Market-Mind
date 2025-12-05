import re
from typing import List, Dict, Any, Optional

import spacy
from transformers import pipeline

from src.schema.extractor_schema import Entity, EntityType
from src.utils.logger import Logger


class IndianStockKnowledgeBase:
    """
    Comprehensive knowledge base for Indian stock market
    Includes company mappings, sectors, and relationships
    """

    def __init__(self):
        self._load_data()

    def _load_data(self):
        """Load stock market data"""

        # Major Indian companies with stock symbols
        self.company_to_symbol = {
            # Banking
            "HDFC Bank": "HDFCBANK",
            "HDFC": "HDFCBANK",
            "ICICI Bank": "ICICIBANK",
            "State Bank of India": "SBIN",
            "SBI": "SBIN",
            "Axis Bank": "AXISBANK",
            "Kotak Mahindra Bank": "KOTAKBANK",
            "IndusInd Bank": "INDUSINDBK",
            "Yes Bank": "YESBANK",
            "Bank of Baroda": "BANKBARODA",
            "Punjab National Bank": "PNB",
            "Canara Bank": "CANBK",

            # IT
            "Tata Consultancy Services": "TCS",
            "TCS": "TCS",
            "Infosys": "INFY",
            "Wipro": "WIPRO",
            "HCL Technologies": "HCLTECH",
            "Tech Mahindra": "TECHM",
            "LTI Mindtree": "LTIM",

            # Auto
            "Tata Motors": "TATAMOTORS",
            "Maruti Suzuki": "MARUTI",
            "Mahindra & Mahindra": "M&M",
            "Bajaj Auto": "BAJAJ-AUTO",
            "Hero MotoCorp": "HEROMOTOCO",
            "Eicher Motors": "EICHERMOT",

            # Pharma
            "Sun Pharmaceutical": "SUNPHARMA",
            "Dr. Reddy's": "DRREDDY",
            "Cipla": "CIPLA",
            "Divi's Laboratories": "DIVISLAB",
            "Biocon": "BIOCON",

            # FMCG
            "Hindustan Unilever": "HINDUNILVR",
            "HUL": "HINDUNILVR",
            "ITC": "ITC",
            "Nestle India": "NESTLEIND",
            "Britannia": "BRITANNIA",
            "Dabur": "DABUR",

            # Energy
            "Reliance Industries": "RELIANCE",
            "Reliance": "RELIANCE",
            "ONGC": "ONGC",
            "Indian Oil": "IOC",
            "BPCL": "BPCL",
            "Coal India": "COALINDIA",
            "NTPC": "NTPC",
            "Power Grid": "POWERGRID",

            # Telecom
            "Bharti Airtel": "BHARTIARTL",
            "Airtel": "BHARTIARTL",
            "Vodafone Idea": "IDEA",

            # Metals & Mining
            "Tata Steel": "TATASTEEL",
            "JSW Steel": "JSWSTEEL",
            "Hindalco": "HINDALCO",
            "Vedanta": "VEDL",

            # Cement
            "UltraTech Cement": "ULTRACEMCO",
            "Ambuja Cements": "AMBUJACEM",
            "ACC": "ACC",

            # Conglomerate
            "Larsen & Toubro": "LT",
            "L&T": "LT",
            "Adani Enterprises": "ADANIENT",
            "Adani Ports": "ADANIPORTS",
        }

        # Sectors and their constituent companies
        self.sectors = {
            "Banking": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK",
                        "INDUSINDBK", "YESBANK", "BANKBARODA", "PNB", "CANBK"],
            "Financial Services": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK"],
            "IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM", "LTIM"],
            "Information Technology": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
            "Automobile": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO", "HEROMOTOCO", "EICHERMOT"],
            "Auto": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO", "HEROMOTOCO"],
            "Pharmaceuticals": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "BIOCON"],
            "Pharma": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "BIOCON"],
            "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR"],
            "Consumer Goods": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA"],
            "Energy": ["RELIANCE", "ONGC", "IOC", "BPCL", "COALINDIA", "NTPC", "POWERGRID"],
            "Oil & Gas": ["RELIANCE", "ONGC", "IOC", "BPCL"],
            "Power": ["NTPC", "POWERGRID", "COALINDIA"],
            "Telecom": ["BHARTIARTL", "IDEA"],
            "Telecommunications": ["BHARTIARTL", "IDEA"],
            "Metals": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL"],
            "Metals & Mining": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL"],
            "Cement": ["ULTRACEMCO", "AMBUJACEM", "ACC"],
            "Infrastructure": ["LT", "ADANIENT", "ADANIPORTS"],
            "Conglomerate": ["RELIANCE", "LT", "ADANIENT"]
        }

        # Regulators and their jurisdiction
        self.regulators = {
            "RBI": {
                "full_name": "Reserve Bank of India",
                "sectors": ["Banking", "Financial Services"],
                "impact_level": 0.9
            },
            "SEBI": {
                "full_name": "Securities and Exchange Board of India",
                "sectors": ["All"],
                "impact_level": 0.8
            },
            "IRDAI": {
                "full_name": "Insurance Regulatory and Development Authority",
                "sectors": ["Insurance", "Financial Services"],
                "impact_level": 0.85
            },
            "TRAI": {
                "full_name": "Telecom Regulatory Authority of India",
                "sectors": ["Telecom"],
                "impact_level": 0.9
            },
            "Ministry of Finance": {
                "full_name": "Ministry of Finance",
                "sectors": ["All"],
                "impact_level": 0.7
            },
            "Competition Commission": {
                "full_name": "Competition Commission of India",
                "sectors": ["All"],
                "impact_level": 0.65
            }
        }

        # Financial events and their typical impact
        self.financial_events = {
            "dividend": {"sentiment": "positive", "impact": 0.6},
            "buyback": {"sentiment": "positive", "impact": 0.7},
            "stock split": {"sentiment": "positive", "impact": 0.5},
            "earnings": {"sentiment": "mixed", "impact": 0.8},
            "quarterly results": {"sentiment": "mixed", "impact": 0.8},
            "merger": {"sentiment": "mixed", "impact": 0.85},
            "acquisition": {"sentiment": "mixed", "impact": 0.85},
            "IPO": {"sentiment": "positive", "impact": 0.75},
            "rights issue": {"sentiment": "neutral", "impact": 0.6},
            "bonus shares": {"sentiment": "positive", "impact": 0.65},
            "rating upgrade": {"sentiment": "positive", "impact": 0.7},
            "rating downgrade": {"sentiment": "negative", "impact": 0.7},
            "debt default": {"sentiment": "negative", "impact": 0.9},
            "loan approval": {"sentiment": "positive", "impact": 0.6},
            "contract win": {"sentiment": "positive", "impact": 0.7},
            "product launch": {"sentiment": "positive", "impact": 0.6},
        }

    def get_stock_symbol(self, company_name: str) -> Optional[str]:
        """Get stock symbol for company name"""
        # Direct lookup
        if company_name in self.company_to_symbol:
            return self.company_to_symbol[company_name]

        # Fuzzy matching
        company_lower = company_name.lower()
        for name, symbol in self.company_to_symbol.items():
            if name.lower() in company_lower or company_lower in name.lower():
                return symbol

        return None

    def get_company_name(self, symbol: str) -> Optional[str]:
        """Get company name from symbol"""
        for name, sym in self.company_to_symbol.items():
            if sym == symbol:
                return name
        return None

    def get_sector_stocks(self, sector: str) -> List[str]:
        """Get all stocks in a sector"""
        sector_normalized = sector.title()
        return self.sectors.get(sector_normalized, [])

    def get_regulator_info(self, regulator: str) -> Optional[Dict[str, Any]]:
        """Get regulator information"""
        for reg_key, info in self.regulators.items():
            if reg_key.lower() in regulator.lower() or regulator.lower() in reg_key.lower():
                return info
        return None

    def get_company_sector(self, symbol: str) -> Optional[str]:
        """Get sector for a company symbol"""
        for sector, stocks in self.sectors.items():
            if symbol in stocks:
                return sector
        return None


class EntityExtractor:
    """
    Multi-model entity extraction using spaCy, Transformers, and patterns
    Target: ≥90% precision
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.logger.info("Initializing Entity Extractor")

        # Load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_lg")
            self.logger.info("Loaded spaCy model: en_core_web_lg")
        except:
            self.logger.warning("en_core_web_lg not found, using en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")

        # Load transformer-based NER
        try:
            self.ner_pipeline = pipeline(
                "token-classification",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple"
            )
            self.logger.info("Loaded transformer NER model")
        except Exception as e:
            self.logger.error(f"Could not load transformer model: {e}")
            self.ner_pipeline = None

        # Knowledge base
        self.kb = IndianStockKnowledgeBase()

        # Compile regex patterns
        self._compile_patterns()

    def _compile_patterns(self):
        """Compile regex patterns for entity recognition"""

        # Company patterns
        self.company_patterns = [
            r'\b(?:Ltd|Limited|Inc|Corporation|Corp|Company|Co\.|Bank|Industries)\b',
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Bank|Industries|Motors|Steel|Pharma|Technologies)\b',
        ]

        # Financial metric patterns
        self.financial_patterns = {
            'dividend': r'\b(\d+(?:\.\d+)?%?)\s*dividend\b',
            'growth': r'\b(\d+(?:\.\d+)?%?)\s*(?:growth|increase|rise)\b',
            'decline': r'\b(\d+(?:\.\d+)?%?)\s*(?:decline|decrease|fall|drop)\b',
            'profit': r'\b(?:profit|earnings|revenue)\s+(?:of\s+)?₹?\$?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:crore|lakh|million|billion)?\b',
            'loss': r'\b(?:loss)\s+(?:of\s+)?₹?\$?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:crore|lakh|million|billion)?\b',
        }

        # Sector keywords
        self.sector_keywords = {
            'Banking': ['bank', 'banking', 'financial services'],
            'IT': ['IT', 'software', 'technology', 'tech'],
            'Pharma': ['pharma', 'pharmaceutical', 'drug', 'medicine'],
            'Auto': ['auto', 'automobile', 'vehicle', 'car'],
            'FMCG': ['FMCG', 'consumer goods', 'consumer'],
            'Energy': ['energy', 'oil', 'gas', 'power'],
            'Telecom': ['telecom', 'telecommunications', 'mobile'],
        }

    def extract_entities(
            self,
            text: str,
            title: Optional[str] = None
    ) -> List[Entity]:
        """
        Extract entities using multiple methods for high precision
        """
        entities = []

        # Combine title and text for better context
        full_text = f"{title}. {text}" if title else text

        # Method 1: spaCy NER
        spacy_entities = self._extract_with_spacy(full_text)
        entities.extend(spacy_entities)

        # Method 2: Transformer NER
        if self.ner_pipeline:
            transformer_entities = self._extract_with_transformer(full_text)
            entities.extend(transformer_entities)

        # Method 3: Pattern matching
        pattern_entities = self._extract_with_patterns(full_text)
        entities.extend(pattern_entities)

        # Method 4: Knowledge base matching
        kb_entities = self._extract_with_knowledge_base(full_text)
        entities.extend(kb_entities)

        # Deduplicate and merge entities
        merged_entities = self._merge_entities(entities)

        return merged_entities

    def _extract_with_spacy(self, text: str) -> List[Entity]:
        """Extract entities using spaCy"""
        entities = []
        doc = self.nlp(text)

        for ent in doc.ents:
            entity_type = self._map_spacy_label(ent.label_)
            if entity_type:
                entities.append(Entity(
                    text=ent.text,
                    entity_type=entity_type,
                    start_pos=ent.start_char,
                    end_pos=ent.end_char,
                    confidence=0.85,  # Base confidence for spaCy
                    metadata={'source': 'spacy', 'label': ent.label_}
                ))

        return entities

    def _extract_with_transformer(self, text: str) -> List[Entity]:
        """Extract entities using transformer model"""
        entities = []

        try:
            results = self.ner_pipeline(text[:512])  # Limit length

            for result in results:
                entity_type = self._map_transformer_label(result['entity_group'])
                if entity_type:
                    entities.append(Entity(
                        text=result['word'],
                        entity_type=entity_type,
                        start_pos=result['start'],
                        end_pos=result['end'],
                        confidence=result['score'],
                        metadata={'source': 'transformer'}
                    ))
        except Exception as e:
            pass  # Silently handle errors

        return entities

    def _extract_with_patterns(self, text: str) -> List[Entity]:
        """Extract entities using regex patterns"""
        entities = []

        # Extract financial metrics
        for metric_type, pattern in self.financial_patterns.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append(Entity(
                    text=match.group(0),
                    entity_type=EntityType.FINANCIAL_METRIC,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.9,
                    metadata={'source': 'pattern', 'metric_type': metric_type}
                ))

        return entities

    def _extract_with_knowledge_base(self, text: str) -> List[Entity]:
        """Extract entities using knowledge base"""
        entities = []

        # Check for known companies
        for company_name, symbol in self.kb.company_to_symbol.items():
            if company_name.lower() in text.lower():
                # Find position
                start = text.lower().find(company_name.lower())
                if start != -1:
                    entities.append(Entity(
                        text=company_name,
                        entity_type=EntityType.COMPANY,
                        start_pos=start,
                        end_pos=start + len(company_name),
                        confidence=1.0,  # High confidence for KB matches
                        normalized_name=company_name,
                        metadata={'source': 'knowledge_base', 'symbol': symbol}
                    ))

        # Check for regulators
        for regulator_key in self.kb.regulators.keys():
            if regulator_key.lower() in text.lower():
                start = text.lower().find(regulator_key.lower())
                if start != -1:
                    entities.append(Entity(
                        text=regulator_key,
                        entity_type=EntityType.REGULATOR,
                        start_pos=start,
                        end_pos=start + len(regulator_key),
                        confidence=1.0,
                        metadata={'source': 'knowledge_base'}
                    ))

        # Check for sectors
        for sector, keywords in self.sector_keywords.items():
            for keyword in keywords:
                if keyword.lower() in text.lower():
                    start = text.lower().find(keyword.lower())
                    if start != -1:
                        entities.append(Entity(
                            text=keyword,
                            entity_type=EntityType.SECTOR,
                            start_pos=start,
                            end_pos=start + len(keyword),
                            confidence=0.85,
                            normalized_name=sector,
                            metadata={'source': 'knowledge_base'}
                        ))

        return entities

    def _map_spacy_label(self, label: str) -> Optional[EntityType]:
        """Map spaCy labels to our entity types"""
        mapping = {
            'ORG': EntityType.COMPANY,
            'PERSON': EntityType.PERSON,
            'GPE': EntityType.LOCATION,
            'LOC': EntityType.LOCATION,
            'EVENT': EntityType.EVENT,
            'MONEY': EntityType.FINANCIAL_METRIC,
            'PERCENT': EntityType.FINANCIAL_METRIC,
        }
        return mapping.get(label)

    def _map_transformer_label(self, label: str) -> Optional[EntityType]:
        """Map transformer labels to our entity types"""
        mapping = {
            'ORG': EntityType.COMPANY,
            'PER': EntityType.PERSON,
            'LOC': EntityType.LOCATION,
            'MISC': None,  # Ignore misc
        }
        return mapping.get(label)

    def _merge_entities(self, entities: List[Entity]) -> List[Entity]:
        """Merge duplicate and overlapping entities"""
        if not entities:
            return []

        # Sort by start position
        sorted_entities = sorted(entities, key=lambda x: x.start_pos)

        merged = []
        current = sorted_entities[0]

        for entity in sorted_entities[1:]:
            # Check for overlap
            if entity.start_pos <= current.end_pos:
                # Choose entity with higher confidence
                if entity.confidence > current.confidence:
                    current = entity
            else:
                merged.append(current)
                current = entity

        merged.append(current)

        return merged
