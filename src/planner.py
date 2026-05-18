"""Planner — 从自然语言提取结构化参数 + 手动构造工具调用。

两阶段设计：
1. LLM 提取：调用 DeepSeek API，Prompt 要求输出 JSON → json.loads() 解析
2. 手动 Tool Calling：构造 AIMessage.tool_calls，发起 4 个工具调用

为什么不用 with_structured_output()？
LangChain 的 with_structured_output 内部用 OpenAI 的 response_format (JSON Schema)，
DeepSeek API 不支持该参数。改为手动 JSON prompt + json.loads() 绕过限制。
这是 Agent 开发中常见的"兼容性适配"场景。
"""

import os
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()


class TravelParams(BaseModel):
    """从用户 query 中提取的结构化旅行参数。

    Pydantic 模型用于验证字段类型 + 提供 Field description 给 LLM 做参考。
    """
    destination: str = Field(description="目的地城市，如大阪、东京、新加坡")
    days: int = Field(description="旅行天数", ge=1, le=30)
    budget: int = Field(description="总预算（人民币元）", ge=0)
    group_size: int = Field(description="出行人数", ge=1)
    group_type: str = Field(description="出行类型：亲子/情侣/爸妈/朋友/独行")
    preferences: list[str] = Field(description="偏好标签列表，如美食、购物、拍照、轻松、历史")
    departure_city: str = Field(description="出发城市，默认上海", default="上海")


def _extract_travel_params(user_input: str, user_memory: dict) -> TravelParams:
    """步骤 1：LLM 提取结构化参数（手动 JSON 解析替代 with_structured_output）。

    两阶段设计：
    1. LLM 提取：调用 DeepSeek API，Prompt 要求输出 JSON → json.loads() 解析
    2. 手动 Tool Calling：构造 AIMessage.tool_calls，发起 4 个工具调用
    """

    # 注入历史偏好作为 LLM 的上下文提示
    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
    )

    memory_hint = ""
    if user_memory:
        memory_hint = f"\n用户历史偏好参考：{json.dumps(user_memory, ensure_ascii=False)}"

    # Prompt 明确要求纯 JSON 输出，禁止 markdown code fence
    messages = [
        SystemMessage(content=(
            "从用户的旅游需求中提取结构化参数，输出严格合法的 JSON，不要输出其他内容。\n"
            "JSON 格式：{\"destination\": \"城市名\", \"days\": 天数(int), \"budget\": 预算(int), "
            "\"group_size\": 人数(int), \"group_type\": \"亲子/情侣/爸妈/朋友/独行\", "
            "\"preferences\": [\"标签1\", \"标签2\"], \"departure_city\": \"出发城市\"}\n"
            "规则：未明确说明的字段请合理推断默认值；group_type 从 亲子/情侣/爸妈/朋友/独行 中选择；"
            "preferences 从 美食/购物/拍照/轻松/历史/亲子/文化/自然 中选择。"
            f"{memory_hint}"
        )),
        HumanMessage(content=user_input)
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    # DeepSeek 偶尔会输出 markdown code fence，需要剥离
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        raw = "\n".join(lines).strip()

    data = json.loads(raw)
    return TravelParams(
        destination=data.get("destination", "目的地"),
        days=int(data.get("days", 3)),
        budget=int(data.get("budget", 10000)),
        group_size=int(data.get("group_size", 2)),
        group_type=data.get("group_type", "朋友"),
        preferences=data.get("preferences", ["综合体验"]),
        departure_city=data.get("departure_city", "上海"),
    )


def planner_node(state: dict) -> dict:
    """LangGraph 节点：提取参数 → 构建 task_plan → 返回 AIMessage 发起工具调用。

    手动构造 AIMessage.tool_calls 而非让 LLM 自主决定，保证：
    1. 4 个工具每次都调用（Demo 的可预测性）
    2. 参数由 Planner 精确控制（而非 LLM 自由发挥）
    3. 生产环境可以改为 ReAct 模式让 LLM 自主决策
    """
    user_input = state.get("user_input", "")
    user_memory = state.get("user_memory", {})

    params = _extract_travel_params(user_input, user_memory)
    params_dict = params.model_dump()

    # 生成任务规划（展示用，后续 Evaluator 不消费此字段）
    task_plan = [
        f"搜索{params.destination}相关旅游笔记",
        f"查找{params.destination}的景点和POI信息（偏好：{', '.join(params.preferences)}）",
        f"搜索{params.group_type}出行推荐商品",
        f"估算{params.days}天{params.group_size}人预算（总预算{params.budget}元）",
        "整合信息生成旅行方案",
        "评测方案质量"
    ]

    preference_str = "，".join(params.preferences) if params.preferences else "综合体验"

    # 手动构造 AIMessage with tool_calls —— 这是触发 ToolNode 的关键
    tool_calls_message = AIMessage(
        content="我将调用工具收集旅行信息。",
        tool_calls=[
            {
                "id": "call_search_notes",
                "name": "search_notes",
                "args": {"query": f"{params.destination} {params.group_type} {preference_str}"}
            },
            {
                "id": "call_search_poi",
                "name": "search_poi",
                "args": {"city": params.destination, "preference": preference_str}
            },
            {
                "id": "call_search_products",
                "name": "search_products",
                "args": {"scene": f"{params.group_type} {preference_str}"}
            },
            {
                "id": "call_budget_estimator",
                "name": "budget_estimator",
                "args": {
                    "days": params.days,
                    "group_size": params.group_size,
                    "budget": params.budget
                }
            }
        ]
    )

    return {
        "travel_params": params_dict,
        "task_plan": task_plan,
        "messages": [tool_calls_message]
    }
