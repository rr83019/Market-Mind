import datetime
from typing import Dict, Any, Optional

from src.schema.orchestrator_schema import TaskStatus


class WorkflowMonitor:
    """Monitor and report on workflow execution"""

    @staticmethod
    def generate_detailed_report(result: Dict[str, Any]) -> str:
        """Generate detailed execution report"""
        report_lines = ["=" * 70, "WORKFLOW EXECUTION REPORT", "=" * 70, ""]

        # Workflow info
        workflow_plan = result.get('workflow_plan')
        if workflow_plan:
            report_lines.append(f"Workflow ID: {workflow_plan.workflow_id}")
            report_lines.append(f"Name: {workflow_plan.name}")
            report_lines.append(f"Description: {workflow_plan.description}")
            report_lines.append(f"Status: {workflow_plan.status.value}")
            report_lines.append("")

            # Task summary
            report_lines.append("TASK SUMMARY")
            report_lines.append("-" * 70)
            report_lines.append(f"Total Tasks: {workflow_plan.total_tasks}")
            report_lines.append(f"Completed: {workflow_plan.completed_tasks}")
            report_lines.append(f"Failed: {workflow_plan.failed_tasks}")
            report_lines.append("")

            # Individual tasks
            report_lines.append("TASK DETAILS")
            report_lines.append("-" * 70)

            for i, task in enumerate(workflow_plan.tasks, 1):
                status_icon = "✅" if task.status == TaskStatus.COMPLETED else \
                    "❌" if task.status == TaskStatus.FAILED else \
                        "⏭️" if task.status == TaskStatus.CANCELLED else "⏸️"

                report_lines.append(f"{i}. {status_icon} {task.description}")
                report_lines.append(f"   Status: {task.status.value}")
                report_lines.append(f"   Type: {task.task_type.value}")

                if task.error:
                    report_lines.append(f"   Error: {task.error}")

                if task.started_at:
                    report_lines.append(f"   Started: {task.started_at}")
                if task.completed_at:
                    report_lines.append(f"   Completed: {task.completed_at}")

                report_lines.append("")

        # Execution log
        execution_log = result.get('execution_log', [])
        if execution_log:
            report_lines.append("EXECUTION LOG")
            report_lines.append("-" * 70)
            for entry in execution_log:
                report_lines.append(f"[{entry['timestamp']}] {entry['stage']}")
            report_lines.append("")

        report_lines.append("=" * 70)

        return "\n".join(report_lines)
