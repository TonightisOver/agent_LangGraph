"""LangGraph StateGraph 组装 — 把 8 个节点、2 条条件边、1 个工具循环连成完整的图。

设计要点：
1. ToolNode 是 LangGraph 内置的工具执行器，自动读取 messages 最后一条 AIMessage
   的 tool_calls，逐个执行 Python 函数，将返回值包装为 ToolMessage 追加回 messages。
2. tools_condition 检查最后一条消息是否还有 pending tool_calls，
   有 → 回到 tool_caller（循环），无 → 进入下游。
3. _extract_tool_results_node 遍历所有 ToolMessage，按 tool_name 分类填充到
   不同的 AgentState 字段，供 composer 使用。
"""

import json
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import ToolMessage

from state import AgentState
from tools import TOOLS
from memory import memory_load_node, memory_save_node
from router import intent_router_node, route_by_intent
from planner import planner_node
from composer import composer_node
from evaluator import evaluator_node


def _extract_tool_results_node(state: AgentState) -> dict:
    """遍历 messages 中的所有 ToolMessage，按工具名分类到对应字段。

    这一步是"胶水代码"的核心：ToolNode 把结果统一放在 messages 里（扁平），
    而 composer 需要按语义字段读取（结构化），这个节点完成扁平→结构化的转换。
    """
    messages = state.get("messages", [])
    tool_calls_log = list(state.get("tool_calls_log", []))
    retrieved_notes = list(state.get("retrieved_notes", []))
    retrieved_pois = list(state.get("retrieved_pois", []))
    retrieved_products = list(state.get("retrieved_products", []))
    budget_check = state.get("budget_check", {})

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue

        tool_name = msg.name
        try:
            content = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
        except (json.JSONDecodeError, TypeError):
            content = msg.content

        output_count = len(content) if isinstance(content, list) else 1
        tool_calls_log.append({
            "tool_name": tool_name,
            "input": {},
            "output_count": output_count
        })

        # 按工具名路由到不同字段
        if tool_name == "search_notes" and isinstance(content, list):
            retrieved_notes.extend(content)
        elif tool_name == "search_poi" and isinstance(content, list):
            retrieved_pois.extend(content)
        elif tool_name == "search_products" and isinstance(content, list):
            retrieved_products.extend(content)
        elif tool_name == "budget_estimator" and isinstance(content, dict):
            budget_check = content

    return {
        "tool_calls_log": tool_calls_log,
        "retrieved_notes": retrieved_notes,
        "retrieved_pois": retrieved_pois,
        "retrieved_products": retrieved_products,
        "budget_check": budget_check
    }


def build_graph():
    """构建并编译 LangGraph StateGraph。

    节点注册顺序 = 执行顺序（除了条件边跳过的节点）。
    MemorySaver 作为 checkpointer，为跨轮次 Memory 提供基础设施。
    """
    tool_node = ToolNode(TOOLS)

    builder = StateGraph(AgentState)

    # 注册 8 个节点
    builder.add_node("memory_load", memory_load_node)
    builder.add_node("intent_router", intent_router_node)
    builder.add_node("planner", planner_node)
    builder.add_node("tool_caller", tool_node)
    builder.add_node("extract_tool_results", _extract_tool_results_node)
    builder.add_node("composer", composer_node)
    builder.add_node("evaluator", evaluator_node)
    builder.add_node("memory_save", memory_save_node)

    # 固定边
    builder.add_edge(START, "memory_load")
    builder.add_edge("memory_load", "intent_router")

    # 条件边 1: 意图路由 → travel 进规划 / unsupported 直接结束
    builder.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {"travel": "planner", "unsupported": END}
    )

    builder.add_edge("planner", "tool_caller")

    # 条件边 2: 工具循环 — 还有待调用工具 → 继续 / 执行完毕 → 提取结果
    builder.add_conditional_edges(
        "tool_caller",
        tools_condition,
        {"tools": "tool_caller", END: "extract_tool_results"}
    )

    builder.add_edge("extract_tool_results", "composer")
    builder.add_edge("composer", "evaluator")
    builder.add_edge("evaluator", "memory_save")
    builder.add_edge("memory_save", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)
