from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    project_context: str
    iteration_count: int
    sub_agent_results: dict  # {task_id: result_text}
