"""Intent Router — LLM 分类 + 关键词降级双重策略。

设计决策：LLM 调用时有网络延迟和不稳定风险，关键词匹配是零延迟兜底。
生产环境 Agent 中，这种"先 LLM 后规则"的模式是标准实践。
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# 关键词覆盖旅游相关高频词 + 热门目的地城市
TRAVEL_KEYWORDS = [
    "旅游", "旅行", "出行", "攻略", "景点", "酒店", "机票", "行程",
    "游玩", "度假", "自由行", "跟团", "打卡", "目的地", "城市",
    "大阪", "东京", "新加坡", "日本", "泰国", "韩国", "欧洲", "美国",
    "天", "晚", "预算", "人", "亲子", "情侣", "家庭"
]

UNSUPPORTED_RESPONSE = "抱歉，我目前只支持旅游攻略相关的咨询。如果您有旅行计划需要帮助，欢迎告诉我目的地、天数和预算，我来为您定制专属攻略！"


def _classify_with_llm(user_input: str) -> str:
    """主路径：LLM 分类。temperature=0 保证确定性输出。"""
    try:
        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            temperature=0,
        )
        messages = [
            SystemMessage(content=(
                "你是一个意图分类器。判断用户输入是否与旅游相关（包括旅行攻略、景点推荐、行程规划、酒店、交通等）。"
                "只回复 'travel' 或 'unsupported'，不要有其他内容。"
            )),
            HumanMessage(content=user_input)
        ]
        response = llm.invoke(messages)
        result = response.content.strip().lower()
        if "travel" in result:
            return "travel"
        return "unsupported"
    except Exception:
        # 降级：LLM 不可用时走关键词匹配，保证系统不崩溃
        return _classify_with_keywords(user_input)


def _classify_with_keywords(user_input: str) -> str:
    """降级路径：纯规则关键词匹配，零延迟零开销。"""
    for kw in TRAVEL_KEYWORDS:
        if kw in user_input:
            return "travel"
    return "unsupported"


def intent_router_node(state: dict) -> dict:
    """LangGraph 节点：接收 user_input，输出 intent +（非旅游时）final_answer。"""
    user_input = state.get("user_input", "")
    intent = _classify_with_llm(user_input)

    if intent == "unsupported":
        return {"intent": "unsupported", "final_answer": UNSUPPORTED_RESPONSE}
    return {"intent": "travel"}


def route_by_intent(state: dict) -> str:
    """条件边函数：根据 intent 字段决定走 travel 还是 unsupported 分支。"""
    return state.get("intent", "travel")
