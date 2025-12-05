"""
LangGraph Agent for Semantic Deduplication of News Articles - Class-Based Implementation
Uses vector embeddings and ChromaDB for RAG-based similarity detection
Target: ≥95% accuracy on duplicate detection
"""

import json
from typing import List, Dict, Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from src.agents.deduplicate.similarity_calculator import SimilarityCalculator
from src.agents.deduplicate.cluster_manager import ClusterManager
from src.agents.deduplicate.article_consolidator import ArticleConsolidator
from src.schema.postgres_schema import Article
from src.storage.chromadb_manager import ChromaDBManager
from src.utils.logger import Logger


class DeduplicationState(BaseModel):
    """State for the deduplication agent"""
    input_articles: List[Article]
    duplicate_clusters: List[List[Article]]
    consolidated_articles: List[Dict[str, Any]]
    deduplication_stats: Dict[str, Any]
    processing_status: str
    error_message: Optional[str]


class DeduplicationAgent:
    """
    Class-based LangGraph agent for semantic deduplication of news articles.

    This agent uses vector embeddings and ChromaDB to detect and consolidate
    duplicate news articles based on semantic similarity.

    Attributes:
        similarity_calculator: Calculates similarity between articles
        cluster_manager: Manages duplicate clustering
        consolidator: Consolidates duplicate clusters
        graph: Compiled LangGraph workflow
        config: Configuration for thresholds and parameters
    """

    def __init__(self):
        """
        Initialize the deduplication agent.
        """
        self.logger = Logger(__name__).get_logger()
        self.logger.info("Initializing Deduplication Agent")

        # Initialize components
        self.chroma_client = ChromaDBManager()
        self.similarity_calculator = SimilarityCalculator(self.chroma_client)
        self.cluster_manager = ClusterManager(self.similarity_calculator, self.chroma_client)
        self.consolidator = ArticleConsolidator()

        # Build the graph
        self.graph = self._build_graph()
        self.config = RunnableConfig(configurable={"thread_id": "dedup_1"})

    def _detect_duplicates(self, state: DeduplicationState) -> DeduplicationState:
        """Node: Detect duplicate clusters using similarity matching"""
        self.logger.info("Detecting duplicates")

        try:

            articles = state.input_articles

            # Cluster duplicates
            clusters = self.cluster_manager.cluster_all_articles(articles)

            # Statistics
            total_articles = sum(len(cluster) for cluster in clusters)
            duplicate_clusters = [c for c in clusters if len(c) > 1]
            unique_articles = [c for c in clusters if len(c) == 1]

            stats = {
                'total_input_articles': len(articles),
                'unique_stories': len(clusters),
                'duplicate_clusters': len(duplicate_clusters),
                'singleton_articles': len(unique_articles),
                'total_duplicates_removed': total_articles - len(clusters),
                'deduplication_rate': (total_articles - len(clusters)) / total_articles if total_articles > 0 else 0
            }

            self.logger.info(f"Unique stories: {stats['unique_stories']}")
            self.logger.info(f"Duplicate clusters: {stats['duplicate_clusters']}")
            self.logger.info(f"Duplicates removed: {stats['total_duplicates_removed']}")
            self.logger.info(f"Deduplication rate: {stats['deduplication_rate']:.1%}")

            state.deduplication_stats = stats
            state.processing_status = "Deduplicated"
            state.duplicate_clusters = duplicate_clusters

            return state
        except Exception as e:
            self.logger.error(f"Error during duplicate detection: {str(e)}")
            state.error_message = f'Error during duplicate detection: {str(e)}'
            state.processing_status = "Error"
            return state

    def _consolidate_articles(self, state: DeduplicationState) -> DeduplicationState:
        """Node 4: Consolidate duplicate clusters into single articles"""
        self.logger.info("Consolidating articles")

        try:

            clusters = state.duplicate_clusters

            consolidated_articles = []
            for cluster in clusters:
                dict_cluster = [c.model_dump() for c in cluster]
                consolidated = self.consolidator.consolidate_cluster(dict_cluster)
                consolidated_articles.append(consolidated)

            self.logger.info(f"Consolidated into {len(consolidated_articles)} unique articles")

            state.consolidated_articles = consolidated_articles
            state.processing_status = "Consolidated"

            return state
        except Exception as e:
            self.logger.error(f"Error during article consolidation: {str(e)}")
            state.error_message = f'Error during article consolidation: {str(e)}'
            state.processing_status = "Error"
            return state


    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph workflow for deduplication"""
        self.logger.info("Building deduplication graph")

        workflow = StateGraph(DeduplicationState)

        # Add nodes
        workflow.add_node("detect", self._detect_duplicates)
        workflow.add_node("consolidate", self._consolidate_articles)

        # Add edges
        workflow.add_edge("detect", "consolidate")
        workflow.add_edge("consolidate", END)

        # Set entry point
        workflow.set_entry_point("detect")

        # Compile with memory
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)

        return app

    def run(
        self,
        data: Dict[str, Any]
    ) -> DeduplicationState:
        """
        Run the deduplication agent on a list of articles.

        Args:
            data: State dictionaries

        Returns:
            Final state with deduplicated articles
        """
        self.logger.info("Running Deduplication Agent")

        # Get the 'dependency_results' sub-dictionary
        deps = data.get('dependency_results', {})

        # Get the first key available (e.g., 'ingestion_1_203330') without knowing the name
        # dynamic_key will become 'ingestion_1_203330'
        dynamic_key = next(iter(deps))
        # Access the articles using the dynamic key
        query_articles = deps[dynamic_key]['result']['query_results']
        normalized_articles = []
        for key, value in query_articles.items():
            normalized_articles.extend(value)
        input_articles = [article.article for article in normalized_articles]

        # Initial state
        initial_state = DeduplicationState(
            input_articles = input_articles,
            duplicate_clusters = [],
            consolidated_articles = [],
            deduplication_stats = {},
            processing_status = 'initialized',
            error_message = None
        )

        # Execute
        try:
            final_state = self.graph.invoke(initial_state, config=self.config)
            self._print_summary(final_state)

            final_state.update({'success': True, **data})
            return final_state

        except Exception as e:
            self.logger.error(f"Error: {str(e)}")
            raise

    def evaluate_accuracy(
        self,
        ground_truth_clusters: List[List[str]],
        predicted_clusters: List[List[str]]
    ) -> Dict[str, float]:
        """
        Evaluate deduplication accuracy using clustering metrics.

        Args:
            ground_truth_clusters: List of clusters, each containing article IDs
            predicted_clusters: List of predicted clusters

        Returns:
            Dictionary with precision, recall, F1 score, and accuracy
        """
        from sklearn.metrics import precision_score, recall_score, f1_score

        # Convert clusters to pairwise duplicate labels
        def clusters_to_pairs(clusters):
            pairs = set()
            for cluster in clusters:
                for i in range(len(cluster)):
                    for j in range(i + 1, len(cluster)):
                        pair = tuple(sorted([cluster[i], cluster[j]]))
                        pairs.add(pair)
            return pairs

        true_pairs = clusters_to_pairs(ground_truth_clusters)
        pred_pairs = clusters_to_pairs(predicted_clusters)

        # Get all unique article IDs
        all_articles = set()
        for cluster in ground_truth_clusters + predicted_clusters:
            all_articles.update(cluster)

        # Create binary labels for all possible pairs
        y_true = []
        y_pred = []

        article_list = sorted(list(all_articles))
        for i in range(len(article_list)):
            for j in range(i + 1, len(article_list)):
                pair = tuple(sorted([article_list[i], article_list[j]]))
                y_true.append(1 if pair in true_pairs else 0)
                y_pred.append(1 if pair in pred_pairs else 0)

        # Calculate metrics
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': (precision + recall) / 2
        }

        self.logger.info("\nEvaluation Metrics:")
        self.logger.info(f"Precision: {metrics['precision']:.3f}")
        self.logger.info(f"Recall: {metrics['recall']:.3f}")
        self.logger.info(f"F1 Score: {metrics['f1_score']:.3f}")
        self.logger.info(f"Accuracy: {metrics['accuracy']:.3f}")

        return metrics

    def _print_summary(self, state: DeduplicationState):
        """self.logger.info summary of deduplication results"""
        stats = state['deduplication_stats']

        self.logger.info(f"Input articles: {stats['total_input_articles']}")
        self.logger.info(f"Unique stories: {stats['unique_stories']}")
        self.logger.info(f"Duplicates removed: {stats['total_duplicates_removed']}")
        self.logger.info(f"Deduplication rate: {stats['deduplication_rate']:.1%}")

        # Show sample consolidated article
        if state['consolidated_articles']:
            self.logger.info("\nSample Consolidated Article:")
            sample = state['consolidated_articles'][0]
            if sample.get('duplicate_info', {}).get('is_consolidated'):
                self.logger.info(json.dumps({
                    'title': sample['title'],
                    'sources': sample['duplicate_info']['sources'],
                    'original_count': sample['duplicate_info']['original_count']
                }, indent=2))
