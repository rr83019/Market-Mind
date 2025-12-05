from typing import Dict, Optional, List, Any

from src.schema.orchestrator_schema import AgentDefinition, AgentType
from src.agents.ingestion.ingestion_agent import IngestionAgent
from src.agents.deduplicate.deduplication_agent import DeduplicationAgent
from src.agents.storage.storage_agent import StorageQueryAgent
from src.agents.extractor.extractor_agent import EntityImpactAgent
from src.agents.query.query_agent import ContextQueryAgent


class AgentRegistry:
    """Registry of all available sub-agents"""

    def __init__(self):
        self.agents: Dict[AgentType, AgentDefinition] = {}
        self._register_default_agents()

    def _register_default_agents(self):
        """Register all available agents"""

        # Ingestion Agent
        self.register_agent(AgentDefinition(
            agent_type=AgentType.INGESTION,
            name="News Ingestion Agent",
            description="Fetches and normalizes news articles from RSS feeds",
            capabilities=[
                "fetch_rss_feeds",
                "normalize_articles",
                "extract_metadata"
            ],
            input_schema={
                "rss_feeds": "List[str]",
                "feed_urls": "Optional[List[str]]"
            },
            output_schema={
                "articles": "List[Dict]",
                "feed_statistics": "Dict"
            },
            execute_function=IngestionAgent().run,
            timeout_seconds=600
        ))

        # Deduplication Agent
        self.register_agent(AgentDefinition(
            agent_type=AgentType.DEDUPLICATION,
            name="Semantic Deduplication Agent",
            description="Identifies and consolidates duplicate articles",
            capabilities=[
                "semantic_similarity",
                "clustering",
                "article_consolidation"
            ],
            input_schema={
                "articles": "List[Dict]",
                "similarity_threshold": "float"
            },
            output_schema={
                "deduplicated_articles": "List[Dict]",
                "duplicate_clusters": "List[List[Dict]]",
                "statistics": "Dict"
            },
            execute_function=DeduplicationAgent().run,
            timeout_seconds=900
        ))

        # Storage Agent
        self.register_agent(AgentDefinition(
            agent_type=AgentType.STORAGE,
            name="Dual Storage Agent",
            description="Stores articles in PostgreSQL and ChromaDB",
            capabilities=[
                "store_structured_data",
                "store_embeddings",
                "index_management"
            ],
            input_schema={
                "articles": "List[Dict]",
                "operation": "str"  # 'store', 'index', 'analyze'
            },
            output_schema={
                "storage_results": "Dict",
                "statistics": "Dict"
            },
            execute_function=StorageQueryAgent().store_articles,
            timeout_seconds=600
        ))

        # Query Agent
        self.register_agent(AgentDefinition(
            agent_type=AgentType.QUERY,
            name="Intelligent Query Agent",
            description="Executes hybrid semantic and keyword searches",
            capabilities=[
                "semantic_search",
                "keyword_search",
                "hybrid_search",
                "natural_language_parsing"
            ],
            input_schema={
                "query": "str",
                "query_type": "Optional[str]",
                "filters": "Optional[Dict]"
            },
            output_schema={
                "results": "List[Dict]",
                "query_metadata": "Dict"
            },
            execute_function=ContextQueryAgent().run,
            timeout_seconds=120
        ))

        # Extraction Agent
        self.register_agent(AgentDefinition(
            agent_type=AgentType.EXTRACTION,
            name="Extraction Agent",
            description="Extracts Entities from Articles and maps Impact of Entities on Financial Market Articles",
            capabilities=[
                "entity_extraction",
                "impact_analysis"
            ],
            input_schema={
                "articles": "List[Dict]",
                "parameters": "Optional[Dict]"
            },
            output_schema={
                "extraction_results": "List[Dict]"
            },
            execute_function=EntityImpactAgent().run,
            timeout_seconds=180
        ))

    def register_agent(self, agent_def: AgentDefinition):
        """Register a new agent"""
        self.agents[agent_def.agent_type] = agent_def

    def get_agent(self, agent_type: AgentType) -> Optional[AgentDefinition]:
        """Get agent by type"""
        return self.agents.get(agent_type)

    def get_all_agents(self) -> List[AgentDefinition]:
        """Get all registered agents"""
        return list(self.agents.values())
