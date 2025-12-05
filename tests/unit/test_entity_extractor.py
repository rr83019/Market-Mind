import re
import pytest
from unittest.mock import MagicMock

from src.agents.extractor.entity_extractor import IndianStockKnowledgeBase, EntityExtractor
from src.schema.extractor_schema import Entity, EntityType

# --- Tests for IndianStockKnowledgeBase ---

def test_kb_get_stock_symbol_direct_lookup():
    kb = IndianStockKnowledgeBase()
    assert kb.get_stock_symbol("TCS") == "TCS"
    assert kb.get_stock_symbol("Tata Consultancy Services") == "TCS"

def test_kb_get_stock_symbol_fuzzy_lookup():
    kb = IndianStockKnowledgeBase()
    # substring fuzzy
    assert kb.get_stock_symbol("Tata Consultancy Services Limited") == "TCS"
    # reverse fuzzy
    assert kb.get_stock_symbol("TCS Limited") == "TCS"

def test_kb_get_company_name_and_sector():
    kb = IndianStockKnowledgeBase()
    sym = "RELIANCE"
    name = kb.get_company_name(sym)
    assert name is not None
    sector = kb.get_company_sector(sym)
    assert sector in kb.sectors

def test_kb_get_regulator_info():
    kb = IndianStockKnowledgeBase()
    info = kb.get_regulator_info("RBI")
    assert info is not None
    assert info['full_name'] == "Reserve Bank of India"

# --- Tests for EntityExtractor (unit, using mocks) ---

class DummySpacyEnt:
    def __init__(self, text, start, end, label_):
        self.text = text
        self.start_char = start
        self.end_char = end
        self.label_ = label_

class DummyDoc:
    def __init__(self, ents):
        self.ents = ents

@pytest.fixture
def extractor_with_mocks(monkeypatch):
    """
    Create EntityExtractor with mocked spaCy and transformer pipeline so tests are deterministic.
    """
    # Monkeypatch spacy.load to return a callable that returns DummyDoc
    def fake_spacy_load(name):
        def nlp(text):
            # very simple rule: any capitalized word that appears is ORG
            ents = []
            for m in re.finditer(r'\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b', text):
                # avoid matching single words like "The"
                if len(m.group(1)) > 2:
                    ents.append(DummySpacyEnt(m.group(1), m.start(), m.end(), 'ORG'))
            return DummyDoc(ents)
        return nlp

    monkeypatch.setattr("spacy.load", fake_spacy_load)

    # fake transformer pipeline that returns token-classification like results
    def fake_pipeline(task, model=None, aggregation_strategy=None):
        def inner(text):
            # Return a fake ORG detection for "Infosys" if present
            results = []
            if "Infosys" in text:
                idx = text.index("Infosys")
                results.append({'word': 'Infosys', 'start': idx, 'end': idx+7, 'entity_group': 'ORG', 'score': 0.95})
            return results
        return inner

    monkeypatch.setattr("src.agents.extractor.entity_extractor.pipeline", fake_pipeline)

    # Create extractor
    extractor = EntityExtractor()
    return extractor

def test_extract_with_patterns_and_kb(extractor_with_mocks):
    extractor = extractor_with_mocks
    text = "Infosys posted a 10% growth and announced a 2% dividend. SEBI also commented."
    entities = extractor.extract_entities(text, title=None)

    # KB should detect 'SEBI' regulator and company 'Infosys'
    found_types = {e.entity_type for e in entities}
    assert EntityType.COMPANY in found_types
    assert EntityType.FINANCIAL_METRIC in found_types
    assert EntityType.REGULATOR in found_types

def test_merge_entities_prefers_higher_confidence(monkeypatch):
    # create overlapping entities
    e1 = Entity(text="Infosys", entity_type=EntityType.COMPANY, start_pos=0, end_pos=7, confidence=0.6)
    e2 = Entity(text="Infosys Ltd", entity_type=EntityType.COMPANY, start_pos=0, end_pos=12, confidence=0.95)
    extractor = EntityExtractor()
    merged = extractor._merge_entities([e1, e2])
    assert len(merged) == 1
    assert merged[0].confidence == 0.95
    assert merged[0].text in ("Infosys Ltd", "Infosys")  # whichever object kept