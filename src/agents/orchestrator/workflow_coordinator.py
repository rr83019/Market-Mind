from typing import Dict, Any

from src.agents.orchestrator.task_executor import TaskExecutor
from src.schema.orchestrator_schema import WorkflowPlan, TaskStatus
from src.utils.logger import Logger


class WorkflowCoordinator:
    """
    Coordinates workflow execution and manages dependencies
    """

    def __init__(self, executor: TaskExecutor):
        self.logger = Logger(__name__).get_logger()
        self.executor = executor
        self.active_workflows: Dict[str, WorkflowPlan] = {}

    def execute_workflow(self, workflow: WorkflowPlan) -> Dict[str, Any]:
        """
        Execute complete workflow with dependency management

        Returns:
            Workflow execution results
        """
        self.logger.info(f"Starting Workflow: {workflow.name}:{workflow.workflow_id}")

        self.active_workflows[workflow.workflow_id] = workflow
        workflow.status = TaskStatus.IN_PROGRESS

        completed_task_ids = set()
        failed_task_ids = set()
        task_results = {}

        # Execute tasks in dependency order
        while workflow.completed_tasks + workflow.failed_tasks < workflow.total_tasks:
            # Get tasks that can be executed now
            executable_tasks = workflow.get_executable_tasks(completed_task_ids)

            if not executable_tasks:
                # Check if we're blocked
                pending_tasks = [
                    t for t in workflow.tasks
                    if t.status == TaskStatus.PENDING
                ]

                if pending_tasks:
                    # We have pending tasks but can't execute them
                    self.logger.warning("Workflow blocked - unmet dependencies or failed tasks")
                    break
                else:
                    # No more tasks to execute
                    break

            # Execute all executable tasks
            for task in executable_tasks:
                self.logger.info(f"Task {workflow.completed_tasks + 1}/{workflow.total_tasks}")

                # Check if dependencies succeeded
                deps_failed = any(dep in failed_task_ids for dep in task.dependencies)
                if deps_failed:
                    self.logger.warning(f"Skipping task {task.task_id} - dependency failed")
                    task.status = TaskStatus.CANCELLED
                    task.error = "Dependency failed"
                    continue

                # Pass results from dependencies
                if task.dependencies:
                    task.parameters['dependency_results'] = {
                        dep_id: task_results.get(dep_id)
                        for dep_id in task.dependencies
                    }

                # Execute task
                result = self.executor.execute_task(task)

                # Store result
                task_results[task.task_id] = result

                if result['success']:
                    completed_task_ids.add(task.task_id)
                else:
                    failed_task_ids.add(task.task_id)

            # Update workflow progress
            workflow.update_progress()

        # Final status
        workflow.update_progress()

        self.logger.info(f"Workflow Completed: {workflow.name}")
        self.logger.info(f"Status: {workflow.status.value}")
        self.logger.info(f"Completed: {workflow.completed_tasks}/{workflow.total_tasks}")
        self.logger.info(f"Failed: {workflow.failed_tasks}")

        return {
            'workflow_id': workflow.workflow_id,
            'status': workflow.status.value,
            'completed_tasks': workflow.completed_tasks,
            'failed_tasks': workflow.failed_tasks,
            'task_results': task_results,
            'workflow': workflow.model_dump()
        }