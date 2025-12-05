from typing import Dict, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph

from src.agents.extractor.entity_extractor import EntityExtractor
from src.agents.extractor.impact_mapper import ImpactMapper
from src.schema.extractor_schema import ExtractedEntities, EntityExtractionState, EntityType
from src.utils.logger import Logger


class EntityImpactAgent:
    """
    High-level API for entity extraction and impact mapping
    """

    def __init__(self):
        self.graph = self.create_graph()
        self.config = RunnableConfig(configurable={"thread_id": "entity_agent"})
        self.entity_extractor = EntityExtractor()
        self.impact_mapper = ImpactMapper()
        self.logger = Logger(__name__).get_logger()

    def extract_entities(self, state: EntityExtractionState) -> EntityExtractionState:
        """Extract entities from article"""

        try:
            title = state.title
            content = state.content

            self.logger.info(f"Article: {title}")

            # Extract all entities
            entities = self.entity_extractor.extract_entities(content, title)

            self.logger.info(f"Extracted {len(entities)} raw entities")

            state.extracted_entities = entities
            state.status = 'entities_extracted'

            return state

        except Exception as e:
            self.logger.error(f"Entity extraction failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Entity extraction failed: {str(e)}'
            return state

    def classify_entities(self, state: EntityExtractionState) -> EntityExtractionState:
        """Classify entities by type"""

        try:
            entities = state.extracted_entities

            # Group by type
            companies = [e for e in entities if e.entity_type == EntityType.COMPANY]
            people = [e for e in entities if e.entity_type == EntityType.PERSON]
            sectors = [e for e in entities if e.entity_type == EntityType.SECTOR]
            regulators = [e for e in entities if e.entity_type == EntityType.REGULATOR]
            events = [e for e in entities if e.entity_type == EntityType.EVENT]
            financial_metrics = [e for e in entities if e.entity_type == EntityType.FINANCIAL_METRIC]

            self.logger.info(f"Companies: {len(companies)}")
            self.logger.info(f"People: {len(people)}")
            self.logger.info(f"Sectors: {len(sectors)}")
            self.logger.info(f"Regulators: {len(regulators)}")
            self.logger.info(f"Events: {len(events)}")
            self.logger.info(f"Financial Metrics: {len(financial_metrics)}")

            state.companies = companies
            state.people = people
            state.sectors = sectors
            state.regulators = regulators
            state.events = events
            state.financial_metrics = financial_metrics
            state.status = 'entities_classified'

            return state

        except Exception as e:
            self.logger.error(f"Classification failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Classification failed: {str(e)}'
            return state

    def map_stock_impacts(self, state: EntityExtractionState) -> EntityExtractionState:
        """Map entities to stock impacts"""

        try:
            companies = state.companies
            sectors = state.sectors
            regulators = state.regulators
            events = state.events
            text = state.content

            # Map impacts
            impacts, sentiment = self.impact_mapper.map_impacts(
                companies, sectors, regulators, events, text
            )

            self.logger.info(f"Identified {len(impacts)} impacted stocks")
            self.logger.info(f"Overall sentiment: {sentiment.value if sentiment else 'N/A'}")

            state.impacted_stocks = impacts
            state.sentiment = sentiment
            state.status = 'impacts_mapped'

            return state

        except Exception as e:
            self.logger.error(f"Impact mapping failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Impact mapping failed: {str(e)}'
            return state

    def generate_output(self, state: EntityExtractionState) -> EntityExtractionState:
        """Generate final structured output"""

        try:
            result = ExtractedEntities(
                article_id=state.article_id,
                title=state.title,
                content=state.content,
                companies=state.companies,
                people=state.people,
                sectors=state.sectors,
                regulators=state.regulators,
                events=state.events,
                financial_metrics=state.financial_metrics,
                impacted_stocks=state.impacted_stocks,
                overall_sentiment=state.sentiment
            )

            self.logger.info("Output generated successfully")

            state.final_result = result
            state.status = 'completed'

            return state

        except Exception as e:
            self.logger.error(f"Output generation failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Output generation failed: {str(e)}'
            return state

    def handle_error(self, state: EntityExtractionState) -> EntityExtractionState:
        """Node: Handle errors"""
        self.logger.info(f"\nError: {state.get('error_message', 'Unknown error')}")
        return state

    def create_graph(self):
        """Create the entity extraction and impact mapping workflow"""

        workflow = StateGraph(EntityExtractionState)

        # Add nodes
        workflow.add_node("extract_entities", self.extract_entities)
        workflow.add_node("classify_entities", self.classify_entities)
        workflow.add_node("map_impacts", self.map_stock_impacts)
        workflow.add_node("generate_output", self.generate_output)
        workflow.add_node("error", self.handle_error)

        # Add conditional edges
        def check_status_after_extract(state: EntityExtractionState) -> str:
            return "error" if state.status == 'error' else "classify_entities"

        def check_status_after_classify(state: EntityExtractionState) -> str:
            return "error" if state.status == 'error' else "map_impacts"

        def check_status_after_map(state: EntityExtractionState) -> str:
            return "error" if state.status == 'error' else "generate_output"

        # Add edges
        workflow.add_conditional_edges(
            "extract_entities",
            check_status_after_extract,
            {"classify_entities": "classify_entities", "error": "error"}
        )

        workflow.add_conditional_edges(
            "classify_entities",
            check_status_after_classify,
            {"map_impacts": "map_impacts", "error": "error"}
        )

        workflow.add_conditional_edges(
            "map_impacts",
            check_status_after_map,
            {"generate_output": "generate_output", "error": "error"}
        )

        workflow.add_edge("generate_output", END)
        workflow.add_edge("error", END)

        # Set entry point
        workflow.set_entry_point("extract_entities")

        # Compile
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)

        return app

    def run(self, data: Dict[str, Any]) -> ExtractedEntities:
        """
        Process a single article and extract entities with stock impacts

        Args:
            data: Dictionary with state data

        Returns:
            ExtractedEntities with all entities and stock impacts
        """

        deps = data.get('dependency_results', {})
        dynamic_key = next(iter(deps))
        input_articles = deps[dynamic_key]['result']['input_articles']
        consolidated_articles = deps[dynamic_key]['result']['consolidated_articles']

        consolidated_ids_list = [art['consolidation_metadata']['original_article_ids'] for art in consolidated_articles]
        consolidated_ids = {item for sublist in consolidated_ids_list for item in sublist}
        all_articles = [art.model_dump() for art in input_articles if art.article_id not in consolidated_ids]
        all_articles.extend(consolidated_articles)
        all_results = []
        for article in all_articles:
            # Create initial state
            state = EntityExtractionState(
                article_id = article.get('article_id'),
                title = article.get('title'),
                content = article.get('content'),
                extracted_entities = [],
                companies = [],
                people = [],
                sectors = [],
                regulators = [],
                events = [],
                financial_metrics = [],
                impacted_stocks = [],
                sentiment = None,
                final_result = None,
                status = 'initialized',
                error_message = None
            )

            # Execute graph
            result = self.graph.invoke(state, self.config)
            all_results.append(result)
        final_result = {'results': all_results, 'success': True, **data}

        # self.logger.info summary
        # self._print_summary(result)
        return final_result


    def _print_summary(self, result: Dict[str, Any]):
        """self.logger.info processing summary"""
        final_result = result.get('final_result')

        if not final_result:
            self.logger.info("\nNo result generated")
            return

        summary = final_result.to_dict()['summary']
        self.logger.info(f"Companies: {summary['total_companies']}")
        self.logger.info(f"People: {summary['total_people']}")
        self.logger.info(f"Sectors: {summary['total_sectors']}")
        self.logger.info(f"Impacted Stocks: {summary['total_impacted_stocks']}")

        if final_result.overall_sentiment:
            self.logger.info(f"Sentiment: {final_result.overall_sentiment.value}")
