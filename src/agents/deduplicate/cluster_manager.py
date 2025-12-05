from typing import List, Dict, Any
from collections import defaultdict
import numpy as np

from src.config import config
from src.schema.postgres_schema import Article
from src.storage.chromadb_manager import ChromaDBManager
from src.utils.logger import Logger


class ClusterManager:
    """
    Advanced clustering with ChromaDB integration using:
    1. Two-phase approach: Quick embedding similarity + Detailed similarity
    2. Incremental clustering for new articles
    3. Efficient batch processing
    """

    def __init__(
            self,
            similarity_calculator,
            chroma_client: ChromaDBManager
    ):
        self.similarity_calculator = similarity_calculator
        self.chroma_client = chroma_client
        self.logger = Logger(__name__).get_logger()

    def cluster_duplicates_incremental(
            self,
            new_articles: List[Article],
            batch_size: int = 50
    ) -> Dict[str, Any]:
        """
        Incrementally cluster new articles against existing ones

        Returns:
            {
                'new_clusters': List of new unique article clusters,
                'merged_clusters': List of cluster IDs that were merged,
                'duplicate_assignments': Dict mapping article_id -> cluster_id
            }
        """
        self.logger.info(f"Processing {len(new_articles)} new articles")

        results = {
            'new_clusters': [],
            'merged_clusters': [],
            'duplicate_assignments': {}
        }

        # Process in batches for efficiency
        for i in range(0, len(new_articles), batch_size):
            batch = new_articles[i:i + batch_size]
            batch_results = self._process_batch(batch)

            # Merge results
            results['new_clusters'].extend(batch_results['new_clusters'])
            results['merged_clusters'].extend(batch_results['merged_clusters'])
            results['duplicate_assignments'].update(
                batch_results['duplicate_assignments']
            )

            self.logger.info(f"Processed {min(i + batch_size, len(new_articles))}/{len(new_articles)} articles")

        return results

    def _process_batch(
            self,
            articles: List[Article]
    ) -> Dict[str, Any]:
        """Process a batch of articles"""
        results = {
            'new_clusters': [],
            'merged_clusters': [],
            'duplicate_assignments': {}
        }

        for article in articles:
            # Phase 1: Quick embedding-based search
            candidates = self._find_candidate_duplicates(article)

            # Phase 2: Detailed similarity check
            duplicate_cluster = self._verify_duplicates(article, candidates)

            if duplicate_cluster:
                # Add to existing cluster
                self._add_to_cluster(article, duplicate_cluster)
                results['duplicate_assignments'][article['id']] = duplicate_cluster
            else:
                # Create new cluster
                cluster_id = self._create_new_cluster(article)
                results['new_clusters'].append(cluster_id)

        return results

    def _find_candidate_duplicates(
            self,
            article: Article,
            top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Phase 1: Fast embedding-based similarity search
        Returns top-k most similar articles from ChromaDB
        """

        # Query ChromaDB for similar articles
        results = self.chroma_client.semantic_search(
            query=article.get_searchable_text(),
            n_results=top_k,
        )

        # Filter by embedding threshold
        candidates = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for idx, (doc_id, distance, metadata) in enumerate(zip(
                    results['ids'][0],
                    results['distances'][0],
                    results['metadatas'][0]
            )):
                similarity = 1 - distance  # Convert distance to similarity
                if similarity >= config.EMBEDDING_SIMILARITY_THRESHOLD:
                    candidates.append({
                        'id': doc_id,
                        'metadata': metadata,
                        'embedding_similarity': similarity
                    })

        return candidates

    def _verify_duplicates(
            self,
            article: Article,
            candidates: List[Dict[str, Any]]
    ) -> str | None:
        """
        Phase 2: Detailed similarity verification
        Returns cluster_id if duplicate found, None otherwise
        """
        for candidate in candidates:
            # Retrieve full article data for detailed comparison
            candidate_article = self._get_article_by_id(candidate['id'])

            if candidate_article:
                similarity_result = self.similarity_calculator.calculate_similarity(
                    article,
                    candidate_article
                )

                if similarity_result['is_duplicate']:
                    # Return the cluster this candidate belongs to
                    return candidate['metadata'].get('cluster_id')

        return None

    def cluster_all_articles(
            self,
            articles: List[Article],
            use_parallel: bool = True
    ) -> List[List[Article]]:
        """
        Cluster all articles from scratch using optimized algorithm
        Best for initial setup or full re-clustering
        """
        self.logger.info(f"Clustering {len(articles)} articles")

        n = len(articles)
        if n == 0:
            return []

        # Pre-compute embeddings
        embeddings = []
        for article in articles:
            embedding = self.chroma_client.embed_text(article.get_searchable_text())
            embeddings.append(embedding)
        embeddings = np.array(embeddings)

        # Phase 1: Fast embedding-based pre-filtering
        # Build similarity matrix using embeddings (much faster)
        similarity_matrix = self._compute_embedding_similarity_matrix(embeddings)

        # Phase 2: Union-Find on high-similarity pairs only
        parent = list(range(n))
        rank = [0] * n

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            root_x = find(x)
            root_y = find(y)

            if root_x != root_y:
                if rank[root_x] < rank[root_y]:
                    parent[root_x] = root_y
                elif rank[root_x] > rank[root_y]:
                    parent[root_y] = root_x
                else:
                    parent[root_y] = root_x
                    rank[root_x] += 1

        # Only check pairs above embedding threshold
        comparisons = 0
        duplicates_found = 0

        for i in range(n):
            for j in range(i + 1, n):
                # Skip if embedding similarity is too low
                if similarity_matrix[i, j] < config.EMBEDDING_SIMILARITY_THRESHOLD:
                    continue

                comparisons += 1

                # Detailed similarity check
                similarity_result = self.similarity_calculator.calculate_similarity(
                    articles[i],
                    articles[j]
                )

                if similarity_result['is_duplicate']:
                    union(i, j)
                    duplicates_found += 1

                if comparisons % 100 == 0:
                    self.logger.info(f"Detailed comparisons: {comparisons}, Duplicates: {duplicates_found}")

        # Build clusters
        clusters_map = defaultdict(list)
        for i in range(n):
            root = find(i)
            clusters_map[root].append(articles[i])

        clusters = list(clusters_map.values())
        clusters.sort(key=lambda x: len(x), reverse=True)

        # Store clusters in ChromaDB
        self._persist_clusters(clusters)

        self.logger.info(f"Found {len(clusters)} unique stories")
        self.logger.info(f"Removed {duplicates_found} duplicates")
        self.logger.info(f"Reduced comparisons by {((n * (n - 1) // 2 - comparisons) / (n * (n - 1) // 2) * 100):.1f}%")

        return clusters

    def _compute_embedding_similarity_matrix(
            self,
            embeddings: np.ndarray
    ) -> np.ndarray:
        """Efficiently compute cosine similarity matrix for all embeddings"""
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)

        # Compute cosine similarity matrix
        similarity_matrix = np.dot(normalized, normalized.T)

        return similarity_matrix

    def _create_new_cluster(self, article: Article) -> str:
        """Create a new cluster for a unique article"""
        cluster_id = f"cluster_{article.article_id}"

        self.chroma_client.add_article(
            article=article,
            metadata={
                'cluster_id': cluster_id,
                'is_representative': True,
                **article
            }
        )

        return cluster_id

    def _add_to_cluster(self, article: Article, cluster_id: str):
        """Add article to existing cluster"""
        self.chroma_client.upsert_article(
            article=article,
            metadata={
                'cluster_id': cluster_id,
                'is_representative': False
            }
        )

    def _get_article_by_id(self, article_id: str) -> Dict[str, Any] | None:
        """Retrieve full article data from ChromaDB"""
        results = self.chroma_client.get_by_id(article_id)

        if results:
            return results['metadata']
        return None

    def _persist_clusters(self, clusters: List[List[Article]]):
        """Persist all clusters to ChromaDB"""
        for cluster_idx, cluster in enumerate(clusters):
            cluster_id = f"cluster_{cluster_idx}"

            for article_idx, article in enumerate(cluster):
                is_representative = article_idx == 0

                self.chroma_client.upsert_article(
                    article=article,
                    metadata={
                        'cluster_id': cluster_id,
                        'is_representative': is_representative,
                    }
                )
