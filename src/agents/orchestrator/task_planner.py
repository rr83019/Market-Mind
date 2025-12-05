import json
import re
import hashlib
import datetime
from typing import Dict, Any, List, Optional

from langchain_core.language_models import BaseChatModel

from src.agents.orchestrator.agent_registry import AgentRegistry
from src.schema.orchestrator_schema import WorkflowPlan, AgentType, TaskPriority, Task


class TaskPlanner:
    """
    LLM-driven task planner: uses only the user request + the available agents from AgentRegistry
    to produce an execution WorkflowPlan. The LLM callable must accept a single prompt str
    and return a string (preferably JSON).
    """

    def __init__(self, agent_registry: AgentRegistry, llm: BaseChatModel):
        self.registry = agent_registry
        self.llm = llm

    def plan_workflow(self, user_request: str, parameters: Dict[str, Any]) -> WorkflowPlan:
        """
        Main entrypoint: always uses the LLM-based planner.
        This method no longer accepts a pre-defined 'request_type' — the LLM decides.
        """
        workflow_id = self._generate_workflow_id(user_request)
        try:
            return self._plan_with_llm(workflow_id, user_request, parameters)
        except Exception as e:
            # Fallback: best-effort keyword planner (keeps older behavior if LLM fails)
            # log exception in real system; here we'll fall back gracefully.
            return self._plan_custom_workflow(workflow_id, user_request, parameters, fallback_reason=str(e))

    def _generate_workflow_id(self, request: str) -> str:
        """Generate unique workflow ID"""
        timestamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%d%H%M%S')
        hash_suffix = hashlib.md5(request.encode()).hexdigest()[:8]
        return f"workflow_{timestamp}_{hash_suffix}"

    def _generate_task_id(self, task_type: str, index: int) -> str:
        """Generate unique task ID"""
        return f"{task_type}_{index}_{datetime.datetime.now(datetime.UTC).strftime('%H%M%S')}"

    def _plan_with_llm(self, workflow_id: str, user_request: str, parameters: Dict[str, Any]) -> WorkflowPlan:
        """
        Ask the LLM to produce a JSON plan for the request, constrained to available agents.
        The LLM MUST return JSON with the schema described in the prompt. We parse and convert
        the JSON into WorkflowPlan/Task objects.
        """
        all_agents = self.registry.get_all_agents()
        available_agents = [agent.agent_type.name for agent in all_agents]

        prompt = self._build_planner_prompt(user_request, parameters, available_agents)
        raw_response = self.llm.invoke(prompt)

        try:
            plan_obj = json.loads(raw_response.content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM JSON: {e}")

        # Minimal validation of structure
        tasks_raw = plan_obj.get("tasks")
        if not isinstance(tasks_raw, list) or len(tasks_raw) == 0:
            raise ValueError("LLM plan JSON must contain a non-empty 'tasks' array")

        tasks: List[Task] = []
        index_to_id: Dict[int, str] = {}
        for idx, t in enumerate(tasks_raw, start=1):
            # required keys: task_type, description (priority optional), parameters optional
            task_type_str = str(t.get("task_type", "")).upper()
            description = t.get("description", "") or f"Task {idx}"
            priority_str = str(t.get("priority", "MEDIUM")).upper()
            dependencies = t.get("dependencies", []) or []
            params = t.get("parameters", {}) or {}

            # Map task_type to AgentType if possible
            agent_type = self._resolve_agent_type(task_type_str, available_agents)
            if agent_type is None:
                # If the LLM picks an unavailable agent, try to find a reasonable fallback:
                # If the name contains 'INGEST' -> INGESTION, 'DUP' -> DEDUPLICATION, 'STORE' -> STORAGE, etc.
                agent_type = self._heuristic_map_agent_type(task_type_str)
                if agent_type is None:
                    # drop this task (or continue if you prefer); we choose to skip
                    continue

            # Map priority
            try:
                priority = TaskPriority[priority_str]
            except Exception:
                priority = TaskPriority.MEDIUM

            task_id = self._generate_task_id(agent_type.name.lower(), idx)
            index_to_id[idx] = task_id

            # dependencies may be indices (ints) or strings referring to indices or other task_ids.
            resolved_deps = []
            for d in dependencies:
                if isinstance(d, int):
                    if d in index_to_id:
                        resolved_deps.append(index_to_id[d])
                elif isinstance(d, str):
                    # if looks like an index "1" or "#1"
                    m = re.match(r"^#?(\d+)$", d.strip())
                    if m:
                        i = int(m.group(1))
                        if i in index_to_id:
                            resolved_deps.append(index_to_id[i])
                    else:
                        # if it's already a task_id (from LLM), accept or ignore if unknown
                        resolved_deps.append(d)
                else:
                    # ignore unknown dependency form
                    continue

            task = Task(
                task_id=task_id,
                task_type=agent_type,
                description=description,
                priority=priority,
                dependencies=resolved_deps,
                parameters={**params}
            )
            tasks.append(task)

        # If LLM produced zero valid tasks, fallback
        if not tasks:
            raise ValueError("LLM produced no valid tasks")

        name = plan_obj.get("name", "LLM Generated Workflow")
        description = plan_obj.get("description", user_request)

        return WorkflowPlan(
            workflow_id=workflow_id,
            name=name,
            description=description,
            tasks=tasks,
            total_tasks=len(tasks),
            created_at=datetime.datetime.now(datetime.UTC).isoformat()
        )

    def _build_planner_prompt(self, user_request: str, parameters: Dict[str, Any], available_agents: List[str]) -> str:
        """
        Create a strict prompt that forces the LLM to return only JSON, and only choose agent types from available_agents.
        The JSON schema is specified precisely; dependencies may be expressed as indices (recommended) which we will
        resolve to task_ids.
        """
        schema_example = {
            "name": "Short workflow name",
            "description": "Optional human-friendly description",
            "tasks": [
                {
                    "task_type": "INGESTION",       # MUST be one of available agents
                    "description": "Fetch RSS and normalize",
                    "priority": "HIGH",             # LOW | MEDIUM | HIGH
                    "dependencies": [],             # array of indices (1-based) or task_ids
                    "parameters": {"feeds": ["..."]} # arbitrary JSON object
                }
            ]
        }

        prompt = f"""
        You are an intelligent task planner. Your job: given a single natural-language user request and
        a list of available agent types, produce a minimal, correct JSON workflow plan that uses ONLY
        those available agent types to satisfy the user's request.
        
        - If it's an ingestion request, include an INGESTION task first; and then STORAGE task would be the only next and last step.
        - If it's a query request, include an QUERY task first; then DEDUPLICATION task would be second; and last would be the EXTRACTION step.
        
        Constraints:
        - Use only agent types from this exact list (case-insensitive): {available_agents}
        - Output MUST be pure JSON (no explanations). If you can't satisfy the request using only those agents,
        return the best-effort plan that uses a subset of the list and document why in the 'description' field.
        - Tasks should be minimal: include only tasks needed to service the request.
        - For dependencies prefer integer indices (1-based) referencing other tasks in the tasks array.
        - Fields for each task: task_type, description, priority (LOW|MEDIUM|HIGH), dependencies (list), parameters (object).
        - Output JSON must follow this example schema exactly (the example below is illustrative):
        
        {json.dumps(schema_example, indent=2)}
        
        User request:
        \"\"\"{user_request}\"\"\"
        
        Parameters (if any): {json.dumps(parameters)}
        
        Return only JSON. No extra text.
        """
        return prompt

    def _resolve_agent_type(self, name: str, available_agents: List[str]) -> Optional[AgentType]:
        """Return AgentType enum if name exactly matches an available agent; else None"""
        name_up = name.upper()
        # If exact match and exists in AgentType
        try:
            if name_up in available_agents:
                return AgentType[name_up]
            # Also accept full AgentType set if LLM used a valid AgentType not present in available_agents
            if name_up in {a.name for a in AgentType}:
                return AgentType[name_up]
        except Exception:
            pass
        return None

    def _heuristic_map_agent_type(self, name: str) -> Optional[AgentType]:
        """
        Heuristic mapping for near-miss names (e.g. 'FETCH' -> INGESTION, 'DB' -> STORAGE).
        You can extend this mapping with project specific rules.
        """
        s = name.lower()
        if "ingest" in s or "fetch" in s or "scrape" in s or "rss" in s:
            return AgentType.INGESTION
        if "dup" in s or "dedup" in s or "duplicate" in s:
            return AgentType.DEDUPLICATION
        if "store" in s or "db" in s or "chroma" in s or "postgres" in s:
            return AgentType.STORAGE
        if "query" in s or "search" in s or "find" in s:
            return AgentType.QUERY
        if "extract" in s or "impact" in s or "map" in s or "entity" in s:
            return AgentType.EXTRACTION
        # fallback: None
        return None

    def _plan_custom_workflow(self, workflow_id: str, user_request: str, parameters: Dict[str, Any], fallback_reason: str = "") -> WorkflowPlan:
        """
        Original keyword-based planner — used only as a fallback when LLM fails.
        Slightly modified to accept fallback_reason (for logging).
        """
        tasks = []
        request_lower = user_request.lower()

        # Detect intent from request
        if 'fetch' in request_lower or 'ingest' in request_lower or 'scrape' in request_lower:
            tasks.append(Task(
                task_id=self._generate_task_id("ingestion", len(tasks) + 1),
                task_type=AgentType.INGESTION,
                description="Fetch and normalize articles",
                priority=TaskPriority.HIGH,
                parameters=parameters.get('ingestion', {})
            ))

        if 'deduplicate' in request_lower or 'duplicate' in request_lower or 'dedup' in request_lower:
            prev_task_id = tasks[-1].task_id if tasks else None
            tasks.append(Task(
                task_id=self._generate_task_id("deduplication", len(tasks) + 1),
                task_type=AgentType.DEDUPLICATION,
                description="Deduplicate articles",
                priority=TaskPriority.HIGH,
                dependencies=[prev_task_id] if prev_task_id else [],
                parameters=parameters.get('deduplication', {})
            ))

        if 'store' in request_lower or 'save' in request_lower or 'persist' in request_lower:
            prev_task_id = tasks[-1].task_id if tasks else None
            tasks.append(Task(
                task_id=self._generate_task_id("storage", len(tasks) + 1),
                task_type=AgentType.STORAGE,
                description="Store articles",
                priority=TaskPriority.HIGH,
                dependencies=[prev_task_id] if prev_task_id else [],
                parameters={'operation': 'store', **parameters.get('storage', {})}
            ))

        if 'search' in request_lower or 'query' in request_lower or 'find' in request_lower:
            tasks.append(Task(
                task_id=self._generate_task_id("query", len(tasks) + 1),
                task_type=AgentType.QUERY,
                description="Query articles",
                priority=TaskPriority.HIGH,
                parameters=parameters.get('query', {})
            ))

        if 'extract' in request_lower or 'impact' in request_lower or 'map' in request_lower:
            prev_task_id = tasks[-1].task_id if tasks else None
            tasks.append(Task(
                task_id=self._generate_task_id("extraction", len(tasks) + 1),
                task_type=AgentType.EXTRACTION,
                description="Extract insights from articles",
                priority=TaskPriority.HIGH,
                dependencies=[prev_task_id] if prev_task_id else [],
                parameters=parameters.get('extraction', {})
            ))

        if not tasks:
            # Default to simple query
            tasks.append(Task(
                task_id=self._generate_task_id("query", 1),
                task_type=AgentType.QUERY,
                description="Query articles",
                priority=TaskPriority.HIGH,
                parameters={'query': user_request}
            ))

        # include fallback reason in description if provided
        name = "Custom Workflow (fallback)" if fallback_reason else "Custom Workflow"
        desc = f"{user_request} (fallback_reason={fallback_reason})" if fallback_reason else user_request

        return WorkflowPlan(
            workflow_id=workflow_id,
            name=name,
            description=desc,
            tasks=tasks,
            created_at=datetime.datetime.now(datetime.UTC).isoformat()
        )
