import datetime
from typing import Dict, Any, List, Literal, Iterable, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph

from src.agents.storage.query_parser import NaturalLanguageQueryParser
from src.schema.postgres_schema import StorageQueryState, Article
from src.storage.chromadb_manager import ChromaDBManager
from src.storage.postgres_manager import PostgreSQLManager
from src.agents.storage.hybrid_query_manager import HybridQueryManager
from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class StorageQueryAgent:
    """High-level API for the storage and query system"""

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.graph = self._build_graph()
        self.config = RunnableConfig(configurable={"thread_id": "main"})
        self.llm = get_chat_model()
        self.pg_manager = PostgreSQLManager()
        self.chroma_manager = ChromaDBManager()
        self.hybrid_engine = HybridQueryManager(self.pg_manager, self.chroma_manager)
        self.nl_parser = NaturalLanguageQueryParser(llm_client=self.llm)

    def _normalize_datetime(self, val) -> Optional[datetime.datetime]:
        """Normalize various datetime representations to naive UTC datetime or None."""
        if val is None:
            return None
        if isinstance(val, datetime.datetime):
            dt = val
        elif isinstance(val, str):
            s = val
            # replace trailing Z with +00:00 so fromisoformat can parse it
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            try:
                dt = datetime.datetime.fromisoformat(s)
            except Exception:
                # fallback to dateutil if available
                try:
                    from dateutil.parser import parse
                    dt = parse(s)
                except Exception:
                    return None
        else:
            return None

        # convert to UTC and return naive datetime (TIMESTAMP without tz)
        if dt.tzinfo is None:
            return dt
        return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)


    def _sanitize_list_of_strings(self, value) -> List[str]:
        """Ensure the value is a list of strings. Convert other iterables/items to strings."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, Iterable):
            out = []
            for v in value:
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    out.append(str(v))
                elif isinstance(v, datetime.datetime):
                    out.append(self._normalize_datetime(v).isoformat() if self._normalize_datetime(v) else "")
                else:
                    out.append(str(v))
            return out
        return [str(value)]


    def route_operation(self, state: StorageQueryState) -> StorageQueryState:
        """Route to appropriate operation based on input"""
        return state


    def store_data(self, state: StorageQueryState) -> StorageQueryState:
        """Store articles in PostgreSQL and ChromaDB"""
        self.logger.info("Storing data")

        try:
            data = state.data

            # Get the 'dependency_results' sub-dictionary
            deps = data.get('dependency_results', {})

            # Get the first key available (e.g., 'ingestion_1_203330') without knowing the name
            # dynamic_key will become 'ingestion_1_203330'
            dynamic_key = next(iter(deps))

            # Access the articles using the dynamic key
            normalized_articles = deps[dynamic_key]['result']['normalized_articles']

            articles = [Article(**art) for art in normalized_articles]
            for art in articles:
                # Normalize datetime fields to naive UTC so psycopg2/Postgres TIMESTAMP accepts them
                art.published_date = str(self._normalize_datetime(art.published_date))
                art.scraped_date = str(self._normalize_datetime(art.scraped_date))

                # Ensure simple primitive metadata for ChromaDB
                art.source_name = '' if art.source_name is None else str(art.source_name)
                art.source_domain = '' if art.source_domain is None else str(art.source_domain)

                art.authors = self._sanitize_list_of_strings(art.authors)
                art.categories = self._sanitize_list_of_strings(art.categories)
                art.tags = self._sanitize_list_of_strings(art.tags)

            if not articles:
                state.status = 'error'
                state.error_message = 'No valid articles to store'
                return state

            # Store in PostgreSQL
            self.logger.info(f"Storing {len(articles)} articles in PostgreSQL")
            pg_count = self.pg_manager.insert_articles_batch(articles)

            # Store in ChromaDB
            self.logger.info(f"Storing {len(articles)} articles in ChromaDB")
            chroma_count = self.chroma_manager.add_articles_batch(articles)

            storage_results = {
                'postgres_stored': pg_count,
                'chroma_stored': chroma_count,
                'total_articles': len(articles),
                'success': pg_count == chroma_count == len(articles)
            }

            self.logger.info(f"Storage complete:")
            self.logger.info(f"PostgreSQL: {pg_count} articles")
            self.logger.info(f"ChromaDB: {chroma_count} embeddings")

            state.articles_to_store = articles
            state.storage_results = storage_results
            state.status = 'stored'

            return state

        except Exception as e:
            self.logger.error(f"Storage failed: {str(e)}")
            state.status = 'error'
            state.error_message = f"Storage failed: {str(e)}"
            return state

    def parse_query(self, state: StorageQueryState) -> StorageQueryState:
        """Parse natural language query"""
        self.logger.info("Parsing query")

        try:
            query_text = state.query
            if not query_text:
                state.status = 'error'
                state.error_message = 'No query text provided'
                return state

            # Parse natural language query
            parsed_query = self.nl_parser.parse(query_text)

            self.logger.info(f"Query type: {parsed_query.query_type.value}")
            self.logger.info(f"Query text: {parsed_query.query_text}")
            self.logger.info(f"Filters: {parsed_query.filters}")
            self.logger.info(f"Limit: {parsed_query.limit}")

            state.parsed_query = parsed_query
            state.status = 'parsed'

            return state

        except Exception as e:
            self.logger.error(f"Query parsing failed: {str(e)}")
            state.status = 'error'
            state.error_message = f"Query parsing failed: {str(e)}"
            return state


    def execute_query(self, state: StorageQueryState) -> StorageQueryState:
        """Node: Execute the parsed query"""
        self.logger.info("Executing query")

        try:
            parsed_query = state.parsed_query
            if not parsed_query:
                state.status = 'error'
                state.error_message = 'No parsed query available'
                return state

            # Execute query using hybrid engine
            results = self.hybrid_engine.search(parsed_query)

            self.logger.info(f"Found {len(results)} results")

            state.query_results = results
            state.status = 'completed'

            return state

        except Exception as e:
            self.logger.error(f"Query execution failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Query execution failed: {str(e)}'
            return state

    def build_indexes(self, state: StorageQueryState) -> StorageQueryState:
        """Build/rebuild database indexes"""
        self.logger.info("Building indexes")

        try:
            # PostgreSQL already has indexes from initialization
            # This would rebuild or add custom indexes

            with self.pg_manager.conn.cursor() as cur:
                # Refresh statistics
                cur.execute("ANALYZE articles;")
                self.pg_manager.conn.commit()

            self.logger.info("Indexes updated")
            state.status = 'indexed'

            return state

        except Exception as e:
            self.logger.error(f"Indexing failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Indexing failed: {str(e)}'
            return state


    def analyze_data(self, state: StorageQueryState) -> StorageQueryState:
        """Analyze stored data and provide statistics"""
        self.logger.info("Analyzing data")

        try:
            # Get PostgreSQL statistics
            pg_stats = self.pg_manager.get_statistics()

            # Get ChromaDB statistics
            chroma_stats = self.chroma_manager.get_collection_stats()

            statistics = {
                'postgresql': pg_stats,
                'chromadb': chroma_stats,
                'timestamp': datetime.datetime.utcnow().isoformat()
            }

            self.logger.info("Analysis complete:")
            self.logger.info(f"Total articles: {pg_stats['total_articles']}")
            self.logger.info(f"Unique articles: {pg_stats['unique_articles']}")
            self.logger.info(f"Total sources: {pg_stats['total_sources']}")
            self.logger.info(f"Total embeddings: {chroma_stats['total_embeddings']}")

            state.statistics = statistics
            state.status = 'analyzed'

            return state

        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            state.status = 'error'
            state.error_message = f'Analysis failed: {str(e)}'
            return state


    def handle_error(self, state: StorageQueryState) -> StorageQueryState:
        """Handle errors"""
        self.logger.info(f"Error: {state.get('error_message', 'Unknown error')}")
        return state


    def _build_graph(self):
        """
        Create the complete LangGraph workflow
        """

        workflow = StateGraph(StorageQueryState)

        # Add nodes
        workflow.add_node("route", self.route_operation)
        workflow.add_node("store_data", self.store_data)
        workflow.add_node("parse_query", self.parse_query)
        workflow.add_node("execute_query", self.execute_query)
        workflow.add_node("build_indexes", self.build_indexes)
        workflow.add_node("analyze_data", self.analyze_data)
        workflow.add_node("error", self.handle_error)

        # Add conditional edges from route
        def route_to_node(state: StorageQueryState) -> Literal[
            "store_data", "parse_query", "build_indexes", "analyze_data", "error"
        ]:
            operation = state.operation.lower()
            if operation == 'store':
                return "store_data"
            elif operation == 'query':
                return "parse_query"
            elif operation == 'index':
                return "build_indexes"
            elif operation == 'analyze':
                return "analyze_data"
            else:
                return "error"

        workflow.add_conditional_edges(
            "route",
            route_to_node,
            {
                "store_data": "store_data",
                "parse_query": "parse_query",
                "build_indexes": "build_indexes",
                "analyze_data": "analyze_data",
                "error": "error"
            }
        )

        # Add edges for store flow
        workflow.add_edge("store_data", "analyze_data")

        # Add edges for query flow
        workflow.add_edge("parse_query", "execute_query")
        workflow.add_edge("execute_query", END)

        # Add edges to END
        workflow.add_edge("build_indexes", END)
        workflow.add_edge("analyze_data", END)
        workflow.add_edge("error", END)

        # Set entry point
        workflow.set_entry_point("route")

        # Compile with checkpointing
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)

        return app

    def store_articles(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Store articles in both PostgreSQL and ChromaDB

        Args:
            articles: List of article dictionaries

        Returns:
            Storage results with statistics
        """

        state = StorageQueryState(
            operation='store',
            data = articles,
            query = None,
            parsed_query = None,
            articles_to_store = [],
            storage_results = {},
            query_results = [],
            statistics = {},
            status = 'initialized',
            error_message = None
        )

        result = self.graph.invoke(state, self.config)

        return {
            'status': result['status'],
            'storage_results': result.get('storage_results', {}),
            'statistics': result.get('statistics', {}),
            'success': True
        }

    def query(self, natural_language_query: dict) -> Dict[str, Any]:
        """
        Query articles using natural language

        Args:
            natural_language_query: Natural language search query

        Returns:
            List of matching articles with scores
        """

        state = StorageQueryState(
            operation = 'query',
            data = None,
            query = natural_language_query.get("query"),
            parsed_query = None,
            articles_to_store = [],
            storage_results = {},
            query_results = [],
            statistics = {},
            status = 'initialized',
            error_message = None
        )

        result = self.graph.invoke(state, self.config)

        if result['status'] == 'error':
            self.logger.info(f"Error: {result['error_message']}")
            return {}

        result.update({'success': True})
        return result

    def analyze(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about stored data

        Returns:
            Statistics dictionary
        """

        state = StorageQueryState(
            operation = 'analyze',
            data = None,
            query = None,
            parsed_query = None,
            articles_to_store = [],
            storage_results = {},
            query_results = [],
            statistics = {},
            status = 'initialized',
            error_message = None
        )

        result = self.graph.invoke(state, self.config)

        return result.get('statistics', {})

    def rebuild_indexes(self) -> Dict[str, Any]:
        """
        Rebuild database indexes for optimal performance

        Returns:
            Index rebuild status
        """

        state = StorageQueryState(
            operation = 'index',
            data = None,
            query = None,
            parsed_query = None,
            articles_to_store = [],
            storage_results = {},
            query_results = [],
            statistics = {},
            status = 'initialized',
            error_message = None
        )

        result = self.graph.invoke(state, self.config)

        return {'status': result['status']}
