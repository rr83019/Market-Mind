import json
from typing import Dict, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.ingestion.article_normalizer import ArticleNormalizer
from src.agents.ingestion.feed_fetcher import FeedFetcher, FeedConfiguration
from src.schema.ingestion_schema import ArticleState
from src.utils.logger import Logger


class IngestionAgent:
    """LangGraph workflow orchestrator for news ingestion"""

    def __init__(self):
        self.fetcher = FeedFetcher()
        self.normalizer = ArticleNormalizer()
        self.feed_fetcher = FeedFetcher()
        self.logger = Logger().get_logger()

        self.graph = self.create_graph()
        self.config = RunnableConfig(configurable={"thread_id": "news_ingestion_1"})

    def fetch_feeds_node(self, state: ArticleState) -> ArticleState:
        """Node 1: Fetch articles from all RSS feeds"""
        self.logger.info("Fetching RSS feeds")

        raw_articles, failed_feeds = self.fetcher.fetch_all(state.rss_feeds)

        self.logger.info(f"Total articles fetched: {len(raw_articles)}")
        self.logger.info(f"Failed feeds: {len(failed_feeds)}")

        return ArticleState(
            rss_feeds=state.rss_feeds,
            raw_articles=raw_articles,
            failed_feeds=failed_feeds,
            processing_status='fetched',
            normalized_articles=[],
            error_message=None
        )

    def normalize_node(self, state: ArticleState) -> ArticleState:
        """Node 2: Normalize raw articles to canonical format"""
        self.logger.info("Normalizing articles")

        normalized_articles = []
        for raw_article in state.raw_articles:
            article = self.normalizer.normalize(raw_article)
            if article:
                normalized_articles.append(article.model_dump())

        self.logger.info(f"Normalized {len(normalized_articles)} articles")

        return ArticleState(
            normalized_articles=normalized_articles,
            processing_status='normalized',
            rss_feeds=state.rss_feeds,
            raw_articles=state.raw_articles,
            failed_feeds=state.failed_feeds,
            error_message=None
        )

    def create_graph(self) -> CompiledStateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(ArticleState)

        # Add nodes
        workflow.add_node("fetch_feeds", self.fetch_feeds_node)
        workflow.add_node("normalize", self.normalize_node)

        # Add edges
        workflow.add_edge("fetch_feeds", "normalize")
        workflow.add_edge("normalize", END)

        # Set entry point
        workflow.set_entry_point("fetch_feeds")

        # Compile with checkpointing
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def run(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the news ingestion workflow"""

        # Initial state
        initial_state = ArticleState(
            rss_feeds = FeedConfiguration.INDIAN_FINANCIAL_NEWS_FEEDS,
            raw_articles = [],
            normalized_articles = [],
            failed_feeds = [],
            processing_status = 'initialized',
            error_message = None
        )

        try:
            # Execute the graph
            final_state = self.graph.invoke(initial_state, config=self.config)
            final_state.update({'success': True, **data})
            return final_state

        except Exception as e:
            self.logger.error(f"Error during execution: {str(e)}")
            raise