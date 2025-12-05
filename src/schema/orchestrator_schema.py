from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TaskStatus(Enum):
    """Task execution status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING = "waiting"


class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class AgentType(Enum):
    """Available agent types"""
    INGESTION = "ingestion"
    DEDUPLICATION = "deduplication"
    STORAGE = "storage"
    QUERY = "query"
    EXTRACTION = "extraction"


class Task(BaseModel):
    """Individual task definition"""
    task_id: str
    task_type: AgentType
    description: str
    priority: TaskPriority
    dependencies: List[str] = Field(default_factory=list)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3

    # def to_dict(self) -> Dict[str, Any]:
    #     """Convert to dictionary"""
    #     data = asdict(self)
    #     data['task_type'] = self.task_type.value
    #     data['priority'] = self.priority.value
    #     data['status'] = self.status.value
    #     return data
    #
    # def can_execute(self, completed_tasks: set) -> bool:
    #     """Check if task dependencies are satisfied"""
    #     return all(dep in completed_tasks for dep in self.dependencies)


class WorkflowPlan(BaseModel):
    """Complete workflow execution plan"""
    workflow_id: str
    name: str
    description: str
    tasks: List[Task]
    created_at: str
    status: TaskStatus = TaskStatus.PENDING
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0

    def __post_init__(self):
        self.total_tasks = len(self.tasks)

    def get_executable_tasks(self, completed_task_ids: set) -> List[Task]:
        """Get tasks that can be executed now"""
        executable = []
        for task in self.tasks:
            if task.status == TaskStatus.PENDING:
                executable.append(task)
        return executable

    def get_task_by_id(self, task_id: str) -> Optional[Task]:
        """Retrieve task by ID"""
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def update_progress(self):
        """Update workflow progress"""
        self.completed_tasks = sum(
            1 for t in self.tasks
            if t.status == TaskStatus.COMPLETED
        )
        self.failed_tasks = sum(
            1 for t in self.tasks
            if t.status == TaskStatus.FAILED
        )

        if self.completed_tasks == self.total_tasks:
            self.status = TaskStatus.COMPLETED
        elif self.failed_tasks > 0 and self.completed_tasks + self.failed_tasks == self.total_tasks:
            self.status = TaskStatus.FAILED
        elif any(t.status == TaskStatus.IN_PROGRESS for t in self.tasks):
            self.status = TaskStatus.IN_PROGRESS


class OrchestratorState(BaseModel):
    """State for the orchestrator agent"""
    # Input
    user_request: str
    request_type: Optional[str]
    parameters: Dict[str, Any]

    # Planning
    workflow_plan: Optional[WorkflowPlan]
    current_task: Optional[Task]

    # Execution tracking
    completed_task_ids: set
    failed_task_ids: set
    task_results: Dict[str, Any]

    # Agent communication
    agent_messages: List[Dict[str, Any]]

    # Output
    final_result: Optional[Any]
    execution_log: List[Dict[str, Any]]
    status: str
    error_message: Optional[str]


class AgentDefinition(BaseModel):
    """Definition of a sub-agent"""
    agent_type: AgentType
    name: str
    description: str
    capabilities: List[str]
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    execute_function: Any
    max_concurrent: int = 1
    timeout_seconds: int = 300

    def can_handle(self, task: Task) -> bool:
        """Check if agent can handle task"""
        return task.task_type == self.agent_type

