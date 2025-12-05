# tests/test_similarity_and_clustermanager.py
from datetime import timedelta

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

# Patch src.config.config in runtime
@pytest.fixture(autouse=True)
def patch_config(monkeypatch):
    class Cfg:
        TITLE_WEIGHT = 0.4
        CONTENT_WEIGHT = 0.5
        METADATA_WEIGHT = 0.1
        COMBINED_SIMILARITY_THRESHOLD = 0.7
        TIME_WINDOW_HOURS = 48
        EMBEDDING_SIMILARITY_THRESHOLD = 0.7
    monkeypatch.setattr("src.agents.deduplicate.similarity_calculator.config", Cfg)
    monkeypatch.setattr("src.agents.deduplicate.cluster_manager.config", Cfg)
    yield

from src.agents.deduplicate.similarity_calculator import SimilarityCalculator
from src.agents.deduplicate.cluster_manager import ClusterManager

class FakeChroma:
    def __init__(self, embed_map=None, search_results=None):
        self.embed_map = embed_map or {}
        self.search_results = search_results or {'ids': [[]], 'distances': [[]], 'metadatas': [[]]}

    def embed_text(self, text):
        # deterministic embedding: length and char sum mod -> small vector
        val = float(len(text) % 10)
        return np.array([val, val + 1.0, val + 2.0])

    def semantic_search(self, query, n_results=20):
        return self.search_results

    def get_by_id(self, _id):
        # return metadata dictionary with some fields
        return {'metadata': {
            'article_id': _id,
            'title': f"title_{_id}",
            'content': f"content_{_id}",
            'description': '',
            'url': f"http://ex/{_id}",
            'published_date': '',
            'tags': [],
            'categories': []
        }}

    def add_article(self, article, metadata):
        # no-op
        return True

    def upsert_article(self, article, metadata):
        return True


@pytest.fixture
def similarity_calc():
    chroma = FakeChroma()
    return SimilarityCalculator(chroma)


def make_article_obj(article_id, title, content, tags=None, categories=None, url=None, published_date=None, source_name=None):
    # lightweight article-like object used by code
    class A:
        def __init__(self):
            self.article_id = article_id
            self.title = title
            self.content = content
            self.description = ""
            self.url = url or f"http://ex/{article_id}"
            self.published_date = published_date
            self.tags = tags or []
            self.categories = categories or []
            self.source_name = source_name or "src"
        def get_searchable_text(self):
            return f"{self.title} {self.content}"
    return A()


def test_text_similarity_and_url_similarity(similarity_calc):
    a1 = make_article_obj("1", "Hello World", "This is content about cats.")
    a2 = make_article_obj("2", "Hello World", "This is content about cats.")
    res = similarity_calc.calculate_similarity(a1, a2)
    assert 0.0 <= res['title_similarity'] <= 1.0
    assert 0.0 <= res['content_similarity'] <= 1.0
    # identical-ish content should produce high combined score due to weights or boosts
    assert 'combined_score' in res
    assert isinstance(res['is_duplicate'], bool)


def test_url_similarity():
    from src.agents.deduplicate.similarity_calculator import SimilarityCalculator
    chroma = FakeChroma()
    sc = SimilarityCalculator(chroma)
    assert sc._url_similarity("http://ex/1", "http://ex/1/") == 1.0
    assert sc._url_similarity("http://short", "http://short/path") == 0.95
    assert sc._url_similarity("", "http://x") == 0.0


def test_temporal_similarity(monkeypatch):
    from src.agents.deduplicate.similarity_calculator import SimilarityCalculator
    chroma = FakeChroma()
    sc = SimilarityCalculator(chroma)
    # close dates -> high similarity
    from datetime import datetime
    d1 = datetime.now().isoformat()
    d2 = (datetime.now() - timedelta(hours=1)).isoformat()
    sim = sc._temporal_similarity(d1, d2)
    assert 0.0 <= sim <= 1.0

def test_compute_embedding_similarity_matrix_and_cluster_all(monkeypatch):
    # Create few fake article-like objects
    chroma = FakeChroma()
    # Create similarity calculator that will consider everything duplicate if content titles match
    similarity_calc = MagicMock()
    def calc_sim(a1, a2):
        # mark duplicate if the first 3 chars of content match
        is_dup = a1.content[:3] == a2.content[:3]
        return {'is_duplicate': is_dup}
    similarity_calc.calculate_similarity.side_effect = calc_sim

    manager = ClusterManager(similarity_calc, chroma)

    # Small set of 3 articles: 0 and 1 are duplicates, 2 is distinct
    a0 = make_article_obj("0", "t0", "AAA content")
    a1 = make_article_obj("1", "t1", "AAA other")
    a2 = make_article_obj("2", "t2", "BBB content")

    clusters = manager.cluster_all_articles([a0, a1, a2], use_parallel=False)

    # Should produce 2 clusters: one with 2 items (duplicates), one singleton
    lengths = sorted([len(c) for c in clusters], reverse=True)
    assert lengths[0] == 2
    assert lengths[1] == 1
