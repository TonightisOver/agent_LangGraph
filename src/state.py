"""Agent 全局状态定义 — 所有节点通过该 TypedDict 共享数据。

LangGraph 的 StateGraph 要求定义一个 TypedDict 作为"图的共享内存"。
每个节点函数读取所需字段、返回需要更新的字段（dict 子集），框架自动合并。
"""

from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """贯穿所有节点的共享状态。

    Key insight: messages 字段使用 Annotated[list, add_messages] —
    add_messages 是一个 reducer，追加消息而非覆盖。
    这使得 LangGraph 的 ToolNode 可以把 ToolMessage 追加到消息历史，
    下游节点再遍历 messages 提取结果。
    """

    user_input: str
    intent: str
    travel_params: dict
    task_plan: list[str]
    tool_calls_log: list[dict]
    retrieved_notes: list[dict]
    retrieved_pois: list[dict]
    retrieved_products: list[dict]
    budget_check: dict
    final_answer: str
    eval_result: dict
    user_memory: dict

    # add_messages reducer: 新消息 append 到列表末尾，而非替换
    messages: Annotated[list[BaseMessage], add_messages]
