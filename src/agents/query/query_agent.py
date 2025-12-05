from typing import Any, Dict, List, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph

from src.agents.query.context_expander import ContextExpander
from src.agents.query.query_analyzer import QueryAnalyzer
from src.agents.query.query_builder import QueryBuilder
from src.agents.storage.storage_agent import StorageQueryAgent
from src.schema.query_schema import QueryIntent, ExpandedContext, LLMQueryState
from src.utils.logger import Logger


class ContextQueryAgent:
    """
    High-level API for LLM-driven context-aware querying
    """

    def __init__(self):
        """
        Initialize agent
        """
        self.logger = Logger(__name__).get_logger()
        self.graph = self.create_graph()
        self.config = RunnableConfig(configurable={"thread_id": "llm_query"})
        self.llm_analyzer = QueryAnalyzer()
        self.llm_expander = ContextExpander()
        self.query_builder = QueryBuilder()

    def analyze_query_node(self, state: LLMQueryState) -> LLMQueryState:
        """Analyze query with LLM"""

        try:
            user_query = state.user_query

            # Analyze with LLM
            query_intent = self.llm_analyzer.analyze_with_llm(user_query)

            self.logger.info(f"Query Intent:")
            self.logger.info(f"Type: {query_intent.intent_type}")
            self.logger.info(f"Companies: {query_intent.companies}")
            self.logger.info(f"Sectors: {query_intent.sectors}")
            self.logger.info(f"Regulators: {query_intent.regulators}")
            self.logger.info(f"Themes: {query_intent.themes}")
            self.logger.info(f"Confidence: {query_intent.confidence:.2f}")

            state.status = 'analyzed'
            state.query_intent = query_intent

            return state

        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Analysis failed: {str(e)}'
            return state

    def expand_context_node(self, state: LLMQueryState) -> LLMQueryState:
        """Expand context with LLM"""
        try:
            query_intent = state.query_intent
            documents = state.documents

            doc_sample = documents if documents else None

            # Expand with LLM
            expanded_context = self.llm_expander.expand_context(
                query_intent,
                doc_sample
            )

            self.logger.info(f"Expanded Context:")
            self.logger.info(f"Strategy: {expanded_context.search_strategy}")
            self.logger.info(f"Structured Queries: {len(expanded_context.structured_queries)}")

            state.expanded_context = expanded_context
            state.status = 'expanded'

            return state

        except Exception as e:
            self.logger.error(f"Expansion failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Expansion failed: {str(e)}'
            return state

    def build_storage_queries_node(self, state: LLMQueryState) -> LLMQueryState:
        """Build storage agent queries"""

        try:
            query_intent = state.query_intent
            expanded_context = state.expanded_context

            # Build queries
            storage_queries = self.query_builder.build_storage_queries(
                query_intent,
                expanded_context
            )

            state.storage_queries = storage_queries
            state.status = 'queries_built'

            return state

        except Exception as e:
            self.logger.error(f"Query building failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Query building failed: {str(e)}'
            return state

    def execute_queries_node(self, state: LLMQueryState) -> LLMQueryState:
        """Execute queries against storage agent"""

        try:
            storage_queries = state.storage_queries
            storage_agent = StorageQueryAgent()

            # Execute queries
            all_results = {}
            for i, query in enumerate(storage_queries):
                query_id = f"query_{i}"
                query_type = query.get('query_type', 'keyword')
                query_text = query.get('query_text', '')
                filters = query.get('filters', {})


                query_results = storage_agent.query(
                    {'query': query_text}
                )
                all_results[query_id] = query_results.get("query_results", [])

            total_results = sum(len(results) for results in all_results.values())
            self.logger.info(f"Total results retrieved: {total_results}")

            state.query_results = all_results
            state.status = 'queries_executed'

            return state

        except Exception as e:
            self.logger.error(f"Execution failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Execution failed: {str(e)}'
            return state

    def handle_error_node(self, state: LLMQueryState) -> LLMQueryState:
        """Handle errors"""
        self.logger.info(f"Error: {state.get('error_message', 'Unknown error')}")
        return state

    def create_graph(self):
        """Create the LLM-driven query workflow"""

        workflow = StateGraph(LLMQueryState)

        # Add nodes
        workflow.add_node("analyze_query", self.analyze_query_node)
        workflow.add_node("expand_context", self.expand_context_node)
        workflow.add_node("build_queries", self.build_storage_queries_node)
        workflow.add_node("execute_queries", self.execute_queries_node)
        workflow.add_node("error", self.handle_error_node)

        # Add conditional edges
        def check_status(state: LLMQueryState) -> str:
            return "error" if state.status == 'error' else "continue"

        workflow.add_conditional_edges(
            "analyze_query",
            check_status,
            {"continue": "expand_context", "error": "error"}
        )

        workflow.add_conditional_edges(
            "expand_context",
            check_status,
            {"continue": "build_queries", "error": "error"}
        )

        workflow.add_conditional_edges(
            "build_queries",
            check_status,
            {"continue": "execute_queries", "error": "error"}
        )

        workflow.add_edge("execute_queries", END)
        workflow.add_edge("error", END)

        # Set entry point
        workflow.set_entry_point("analyze_query")

        # Compile
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)

        return app

    def run(
            self,
            user_query: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Execute LLM-driven context-aware query

        Args:
            user_query: Natural language query
            documents: Optional document corpus
            top_k: Maximum results

        Returns:
            List of relevant documents with scores
        """

        # Create initial state
        state = LLMQueryState(
            user_query = user_query.get("query"),
            documents = None,
            query_intent = None,
            expanded_context = None,
            storage_queries = [],
            query_results = {},
            fused_results = [],
            final_results = [],
            execution_summary = {},
            status = 'initialized',
            error_message = None
        )

        # Execute graph
        result = self.graph.invoke(state, self.config)

        # self.logger.info summary
        self._print_summary(result)

        # Return top_k results
        result.update({'success': True})
        return result

    def _print_summary(self, result: LLMQueryState):
        """self.logger.info execution summary"""
        self.logger.info(f"Query Intent: {result.get('query_intent', 'unknown')}")
        self.logger.info(f"Confidence: {result.get('confidence', 0):.2f}")
        self.logger.info(f"Total Queries: {result.get('total_queries', 0)}")
        self.logger.info(f"Raw Results: {result.get('total_raw_results', 0)}")
        self.logger.info(f"Final Results: {result.get('final_results', 0)}")
