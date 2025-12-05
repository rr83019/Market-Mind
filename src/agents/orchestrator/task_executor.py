import datetime
import traceback
from typing import Dict, Any, List
import time

from src.agents.orchestrator.agent_registry import AgentRegistry
from src.schema.orchestrator_schema import Task, TaskStatus
from src.utils.logger import Logger


class TaskExecutor:
    """
    Executes individual tasks with retry logic and error handling
    """

    def __init__(self, agent_registry: AgentRegistry):
        self.logger = Logger(__name__).get_logger()
        self.registry = agent_registry
        self.execution_history: List[Dict[str, Any]] = []

    def execute_task(self, task: Task) -> Dict[str, Any]:
        """
        Execute a single task

        Returns:
            Execution result with success status and data
        """
        self.logger.info(f"Executing Task: {task.task_id}")
        self.logger.info(f"Type: {task.task_type.value}")
        self.logger.info(f"Description: {task.description}")

        # Get agent for this task
        agent_def = self.registry.get_agent(task.task_type)
        if not agent_def:
            error_msg = f"No agent found for task type: {task.task_type.value}"
            self.logger.info(f"{error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'task_id': task.task_id
            }

        # Update task status
        task.status = TaskStatus.IN_PROGRESS
        task.started_at = datetime.datetime.now(datetime.UTC).isoformat()

        # Execute with retry logic
        max_retries = task.max_retries
        retry_count = 0

        while retry_count <= max_retries:
            try:
                self.logger.info(f"Attempt {retry_count + 1}/{max_retries + 1}")

                # Execute the task
                start_time = time.time()
                result = agent_def.execute_function(task.parameters)
                execution_time = time.time() - start_time

                if result.get('success', False):
                    # Task succeeded
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = datetime.datetime.now(datetime.UTC).isoformat()
                    task.result = result

                    self.logger.info(f"Task completed successfully")
                    self.logger.info(f"Execution time: {execution_time:.2f}s")

                    # Log execution
                    self._log_execution(task, result, execution_time, success=True)

                    return {
                        'success': True,
                        'task_id': task.task_id,
                        'result': result,
                        'execution_time': execution_time
                    }
                else:
                    # Task failed but returned gracefully
                    error_msg = result.get('error', 'Unknown error')
                    self.logger.info(f"Task returned failure: {error_msg}")

                    if retry_count < max_retries:
                        retry_count += 1
                        task.retry_count = retry_count
                        self.logger.info(f"Retrying... ({retry_count}/{max_retries})")
                        time.sleep(2 ** retry_count)  # Exponential backoff
                        continue
                    else:
                        # Max retries exceeded
                        task.status = TaskStatus.FAILED
                        task.error = error_msg
                        task.completed_at = datetime.datetime.now(datetime.UTC).isoformat()

                        self._log_execution(task, result, execution_time, success=False)

                        return {
                            'success': False,
                            'task_id': task.task_id,
                            'error': error_msg,
                            'retry_count': retry_count
                        }

            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}"
                self.logger.error(f"Exception during execution: {error_msg}")
                self.logger.error(traceback.format_exc())

                if retry_count < max_retries:
                    retry_count += 1
                    task.retry_count = retry_count
                    self.logger.info(f"Retrying... ({retry_count}/{max_retries})")
                    time.sleep(2 ** retry_count)
                    continue
                else:
                    # Max retries exceeded
                    task.status = TaskStatus.FAILED
                    task.error = error_msg
                    task.completed_at = datetime.datetime.utcnow().isoformat()

                    self._log_execution(task, {'error': error_msg}, 0, success=False)

                    return {
                        'success': False,
                        'task_id': task.task_id,
                        'error': error_msg,
                        'retry_count': retry_count,
                        'exception': str(e)
                    }

        # Should not reach here
        return {
            'success': False,
            'task_id': task.task_id,
            'error': 'Execution loop exited unexpectedly'
        }

    def _log_execution(
            self,
            task: Task,
            result: Dict[str, Any],
            execution_time: float,
            success: bool
    ):
        """Log task execution for monitoring"""
        log_entry = {
            'timestamp': datetime.datetime.utcnow().isoformat(),
            'task_id': task.task_id,
            'task_type': task.task_type.value,
            'description': task.description,
            'success': success,
            'execution_time': execution_time,
            'retry_count': task.retry_count,
            'result_summary': {
                k: v for k, v in result.items()
                if k not in ['articles', 'results', 'deduplicated_articles']
            }
        }
        self.execution_history.append(log_entry)

    def get_execution_history(self) -> List[Dict[str, Any]]:
        """Get execution history"""
        return self.execution_history
