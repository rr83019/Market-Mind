import traceback
from typing import Dict, Any, Optional, List
import datetime

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END
from langgraph.graph import StateGraph

from src.agents.orchestrator.agent_registry import AgentRegistry
from src.agents.orchestrator.task_executor import TaskExecutor
from src.agents.orchestrator.task_planner import TaskPlanner
from src.agents.orchestrator.workflow_coordinator import WorkflowCoordinator
from src.schema.orchestrator_schema import OrchestratorState
from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class OrchestratorAgent:
    """
    High-level API for the central orchestrator
    Simplifies interaction with the multi-agent system
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.llm = get_chat_model()
        self.graph = self.create_orchestrator_graph()
        self.config = RunnableConfig(configurable={"thread_id": "orchestrator_agent"})
        self.agent_registry = AgentRegistry()
        self.task_planner = TaskPlanner(agent_registry=self.agent_registry, llm=self.llm)
        self.workflow_executor = TaskExecutor(agent_registry=self.agent_registry)
        self.workflow_coordinator = WorkflowCoordinator(executor=self.workflow_executor)

    def plan_workflow(self, state: OrchestratorState) -> OrchestratorState:
        """Create workflow execution plan"""

        try:
            # Create workflow plan
            workflow_plan = self.task_planner.plan_workflow(
                state.user_request,
                state.parameters
            )

            self.logger.info(f"Created workflow: {workflow_plan.name}")
            self.logger.info(f"Total tasks: {workflow_plan.total_tasks}")
            self.logger.info(f"Tasks: {workflow_plan.tasks}")

            # Add to execution log
            log_entry = {
                'timestamp': datetime.datetime.now(datetime.UTC).isoformat(),
                'stage': 'plan_workflow',
                'workflow_id': workflow_plan.workflow_id,
                'total_tasks': workflow_plan.total_tasks
            }

            state.execution_log.append(log_entry)
            state.workflow_plan = workflow_plan
            state.status = 'planned'

            return state

        except Exception as e:
            self.logger.error(f"Planning failed: {str(e)}")
            state.status = 'error'
            state.error_message = f"Planning failed: {str(e)}"
            return state

    def execute_workflow(self, state: OrchestratorState) -> OrchestratorState:
        """Execute the workflow plan"""

        try:
            workflow_plan = state.workflow_plan

            if not workflow_plan:
                state.status = 'error'
                state.error_message = f"No workflow plan available"
                return state

            # Execute workflow
            result = self.workflow_coordinator.execute_workflow(workflow_plan)

            # Extract final results
            task_results = result['task_results']

            # Determine final result based on request type
            final_result = None
            if state.request_type == 'query':
                # For query, return query results
                for task_id, task_result in task_results.items():
                    if task_result.get('success') and 'results' in task_result.get('result', {}):
                        final_result = task_result['result']['results']

            elif state.request_type == 'pipeline':
                # For pipeline, return summary of all stages
                final_result = {
                    'workflow_summary': result,
                    'execution_history': self.workflow_executor.get_execution_history()
                }

            else:
                # For other types, return last successful result
                for task_id, task_result in reversed(list(task_results.items())):
                    if task_result.get('success'):
                        final_result = task_result.get('result')
                        break

            # Add to execution log
            log_entry = {
                'timestamp': datetime.datetime.now(datetime.UTC).isoformat(),
                'stage': 'execute_workflow',
                'workflow_status': result['status'],
                'completed_tasks': result['completed_tasks'],
                'failed_tasks': result['failed_tasks']
            }

            state.execution_log.append(log_entry)
            state.task_results = task_results
            state.final_result = final_result
            state.status = 'executed'

            return state

        except Exception as e:
            self.logger.error(f"Execution failed: {str(e)}")
            self.logger.error(traceback.format_exc())
            state.status = 'error'
            state.error_message = f"Execution failed: {str(e)}"
            return state

    def monitor_progress(self, state: OrchestratorState) -> OrchestratorState:
        """Monitor and report progress"""

        workflow_plan = state.workflow_plan

        if workflow_plan:
            self.logger.info(f"Workflow: {workflow_plan.name}")
            self.logger.info(f"Status: {workflow_plan.status.value}")
            self.logger.info(f"Progress: {workflow_plan.completed_tasks}/{workflow_plan.total_tasks}")

            if workflow_plan.failed_tasks > 0:
                self.logger.info(f"Failed Tasks: {workflow_plan.failed_tasks}")

        state.status = 'monitored'

        return state

    def generate_report(self, state: OrchestratorState) -> OrchestratorState:
        """Generate final execution report"""
        
        workflow_plan = state.workflow_plan
        final_result = state.final_result

        # Create summary report
        report = {
            'workflow_id': workflow_plan.workflow_id if workflow_plan else None,
            'workflow_name': workflow_plan.name if workflow_plan else None,
            'request_type': state.request_type,
            'status': state.status,
            'execution_log': state.execution_log,
            'total_tasks': workflow_plan.total_tasks if workflow_plan else 0,
            'completed_tasks': workflow_plan.completed_tasks if workflow_plan else 0,
            'failed_tasks': workflow_plan.failed_tasks if workflow_plan else 0,
            'final_result_summary': {
                'has_result': final_result is not None,
                'result_type': type(final_result).__name__ if final_result else None
            }
        }

        self.logger.info(f"Report generated for workflow: {report['workflow_id']}")
        self.logger.info(f"Status: {report['status']}")
        self.logger.info(f"Tasks completed: {report['completed_tasks']}/{report['total_tasks']}")

        state.status = 'completed'
        return state

    def handle_error(self, state: OrchestratorState) -> OrchestratorState:
        """Node: Handle errors"""

        error_message = state.error_message
        self.logger.info(f"Error: {error_message}")

        # Log error
        log_entry = {
            'timestamp': datetime.datetime.now(datetime.UTC).isoformat(),
            'stage': 'error',
            'error': error_message
        }

        state.execution_log.append(log_entry)
        state.status = 'error'

        return state

    def create_orchestrator_graph(self):
        """
        Create the complete orchestrator LangGraph workflow
        """

        workflow = StateGraph(OrchestratorState)

        # Add nodes
        workflow.add_node("plan_workflow", self.plan_workflow)
        workflow.add_node("execute_workflow", self.execute_workflow)
        workflow.add_node("monitor_progress", self.monitor_progress)
        workflow.add_node("generate_report", self.generate_report)
        workflow.add_node("error", self.handle_error)

        # Add conditional edges to handle errors
        def check_status_after_plan(state: OrchestratorState) -> str:
            return "error" if state.status == 'error' else "execute_workflow"

        def check_status_after_execute(state: OrchestratorState) -> str:
            return "error" if state.status == 'error' else "monitor_progress"

        # Add edges
        workflow.add_conditional_edges(
            "plan_workflow",
            check_status_after_plan,
            {
                "execute_workflow": "execute_workflow",
                "error": "error"
            }
        )

        workflow.add_conditional_edges(
            "execute_workflow",
            check_status_after_execute,
            {
                "monitor_progress": "monitor_progress",
                "error": "error"
            }
        )

        workflow.add_edge("monitor_progress", "generate_report")
        workflow.add_edge("generate_report", END)
        workflow.add_edge("error", END)

        # Set entry point
        workflow.set_entry_point("plan_workflow")

        # Compile
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)

        return app

    def run_pipeline(
            self,
            feed_urls: Optional[List[str]] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Run complete end-to-end pipeline:
        Ingestion → Deduplication → Storage → Analytics

        Args:
            feed_urls: Optional list of RSS feed URLs
            **kwargs: Additional parameters for each stage

        Returns:
            Complete pipeline results
        """

        parameters = {
            'ingestion': {'feed_urls': feed_urls} if feed_urls else {},
            'deduplication': kwargs.get('deduplication', {}),
            'storage': kwargs.get('storage', {}),
            'analytics': kwargs.get('analytics', {})
        }

        state = self._create_initial_state(
            user_request="Run complete news processing pipeline",
            request_type="pipeline",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        self._print_summary(result)
        return result

    def ingest_news(
            self,
            feed_urls: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Ingest news articles from RSS feeds

        Args:
            feed_urls: Optional list of RSS feed URLs

        Returns:
            Ingestion results with articles
        """

        parameters = {'feed_urls': feed_urls} if feed_urls else {}

        state = self._create_initial_state(
            user_request="Ingest news articles from RSS feeds",
            request_type="ingestion",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        self._print_summary(result)
        return result

    def query_articles(
            self,
            query: str,
            filters: Optional[Dict[str, Any]] = None,
            limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Query articles using natural language

        Args:
            query: Natural language search query
            filters: Optional filters (source, date_from, etc.)
            limit: Maximum number of results

        Returns:
            List of matching articles
        """

        parameters = {
            'query': query,
            'filters': filters,
            'limit': limit
        }

        state = self._create_initial_state(
            user_request=query,
            request_type="query",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        # Extract query results
        final_result = result.get('final_result', [])

        self.logger.info(f"Found {len(final_result)} articles")

        return final_result

    def store_articles(
            self,
            articles: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Store articles in database

        Args:
            articles: List of article dictionaries

        Returns:
            Storage results
        """

        parameters = {
            'operation': 'store',
            'articles': articles
        }

        state = self._create_initial_state(
            user_request="Store articles in database",
            request_type="storage",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        self._print_summary(result)
        return result

    def get_analytics(
            self,
            analysis_type: str = 'overview'
    ) -> Dict[str, Any]:
        """
        Get analytics and insights

        Args:
            analysis_type: Type of analysis ('overview', 'top_sources', 'temporal')

        Returns:
            Analytics results
        """

        parameters = {'analysis_type': analysis_type}

        state = self._create_initial_state(
            user_request=f"Generate {analysis_type} analytics",
            request_type="analytics",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        self._print_summary(result)
        return result

    def execute_custom_workflow(
            self,
            description: str,
            parameters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute custom workflow based on description

        Args:
            description: Natural language workflow description
            parameters: Parameters for workflow stages

        Returns:
            Workflow execution results
        """

        state = self._create_initial_state(
            user_request=description,
            request_type="custom",
            parameters=parameters
        )

        result = self.graph.invoke(state, self.config)

        self._print_summary(result)
        return result

    def get_agent_status(self) -> Dict[str, Any]:
        """
        Get status of all registered agents

        Returns:
            Agent registry information
        """
        agents = self.agent_registry.get_all_agents()

        return {
            'total_agents': len(agents),
            'agents': [
                {
                    'type': agent.agent_type.value,
                    'name': agent.name,
                    'description': agent.description,
                    'capabilities': agent.capabilities
                }
                for agent in agents
            ]
        }

    def _create_initial_state(
            self,
            user_request: str,
            request_type: str,
            parameters: Dict[str, Any]
    ) -> OrchestratorState:
        """Create initial state for graph execution"""
        return OrchestratorState(
            user_request=user_request,
            request_type=request_type,
            parameters=parameters,
            workflow_plan=None,
            current_task=None,
            completed_task_ids=set(),
            failed_task_ids=set(),
            task_results={},
            agent_messages=[],
            final_result=None,
            execution_log=[],
            status='initialized',
            error_message=None
        )

    def _print_summary(self, result: Dict[str, Any]):
        """print execution summary"""

        workflow_plan = result.get('workflow_plan')
        if workflow_plan:
            self.logger.info(f"Workflow: {workflow_plan.name}")
            self.logger.info(f"Status: {result['status']}")
            self.logger.info(f"Tasks: {workflow_plan.completed_tasks}/{workflow_plan.total_tasks} completed")

            if workflow_plan.failed_tasks > 0:
                self.logger.info(f"Failed: {workflow_plan.failed_tasks} tasks")
