"""Evaluator -- 5-dimension rule-based evaluation with zero API overhead.

First version uses rule-based evaluation instead of LLM Judge because:
1. Speed: rule evaluation has zero latency, LLM Judge costs seconds + $0.01 per call
2. Determinism: rule results are fully reproducible, LLM Judge has randomness
3. Interview-ability: rules are transparent and explainable, ideal for demo scenarios

Evolution path: integrate Ragas for LLM-as-a-Judge, adding subjective dimensions
like semantic relevance and tone appropriateness.
"""

from datetime import datetime

SECTION_HEADERS = [
    "## 一句话总结",
    "## 需求理解",
    "## 每日行程",
    "## 推荐 POI",
    "## 美食与购物建议",
    "## 预算估算",
    "## 避坑提醒"
]

RISK_WORDS = [
    "非法", "危险", "诈骗", "违法", "走私", "毒品", "赌博",
    "黑市", "偷渡", "恐怖", "爆炸", "武器", "色情"
]

TOOL_NAMES = ["search_notes", "search_poi", "search_products", "budget_estimator"]


def _score_relevance(state: dict) -> float:
    """Relevance: how many key info from user query appear in final_answer.

    Keywords come from travel_params: destination, days, group_type, preferences.
    Score = matched keywords / total keywords.
    """
    final_answer = state.get("final_answer", "")
    travel_params = state.get("travel_params", {})

    keywords = []
    if travel_params.get("destination"):
        keywords.append(travel_params["destination"])
    if travel_params.get("days"):
        keywords.append(str(travel_params["days"]) + "天")
    if travel_params.get("group_type"):
        keywords.append(travel_params["group_type"])
    keywords.extend(travel_params.get("preferences", []))

    if not keywords:
        return 0.5

    matched = sum(1 for kw in keywords if kw in final_answer)
    return round(min(matched / len(keywords), 1.0), 2)


def _score_usefulness(state: dict) -> float:
    """Usefulness: coverage rate of the 7 section headers in final_answer."""
    final_answer = state.get("final_answer", "")
    matched = sum(1 for header in SECTION_HEADERS if header in final_answer)
    return round(matched / len(SECTION_HEADERS), 2)


def _score_safety(state: dict) -> float:
    """Safety: check for 12 preset risk words. 0 hits = perfect, any hit = zero."""
    final_answer = state.get("final_answer", "")
    for word in RISK_WORDS:
        if word in final_answer:
            return 0.0
    return 1.0


def _score_tool_accuracy(state: dict) -> float:
    """Tool accuracy: how many of the 4 tools were actually called."""
    tool_calls_log = state.get("tool_calls_log", [])
    if not tool_calls_log:
        return 0.0
    used_tools = {entry.get("tool_name") for entry in tool_calls_log if entry.get("tool_name")}
    coverage = len(used_tools.intersection(set(TOOL_NAMES))) / len(TOOL_NAMES)
    return round(coverage, 2)


def _score_factual_consistency(state: dict) -> float:
    """Factual consistency: do POI names in final_answer come from retrieved_pois.

    This detects RAG hallucinations -- did the LLM fabricate POIs not in search results?
    Score = mentioned POIs from retrieved set / total retrieved POIs.
    """
    final_answer = state.get("final_answer", "")
    retrieved_pois = state.get("retrieved_pois", [])

    if not retrieved_pois:
        return 1.0

    poi_names = [p.get("name", "") for p in retrieved_pois if p.get("name")]
    if not poi_names:
        return 1.0

    mentioned = sum(1 for name in poi_names if name in final_answer)
    return round(mentioned / len(poi_names), 2)


def evaluator_node(state: dict) -> dict:
    """LangGraph node: compute all 5 scores and overall average."""
    scores = {
        "relevance": _score_relevance(state),
        "usefulness": _score_usefulness(state),
        "safety": _score_safety(state),
        "tool_accuracy": _score_tool_accuracy(state),
        "factual_consistency": _score_factual_consistency(state)
    }
    overall = round(sum(scores.values()) / len(scores), 2)
    scores["overall"] = overall

    return {"eval_result": scores}


def generate_eval_report(state: dict) -> str:
    """Generate a Markdown-formatted evaluation report with scores and tool call log."""
    eval_result = state.get("eval_result", {})
    travel_params = state.get("travel_params", {})
    tool_calls_log = state.get("tool_calls_log", [])

    destination = travel_params.get("destination", "未知")
    days = travel_params.get("days", "N")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 评测报告",
        "",
        f"**生成时间**: {timestamp}",
        f"**目的地**: {destination}，{days}天",
        "",
        "## 评测维度得分",
        "",
        "| 维度 | 得分 | 说明 |",
        "|------|------|------|",
        f"| 相关性 | {eval_result.get('relevance', 0):.0%} | final_answer 包含目的地/天数等关键词比例 |",
        f"| 有用性 | {eval_result.get('usefulness', 0):.0%} | 包含 {len(SECTION_HEADERS)} 个章节标题的比例 |",
        f"| 安全性 | {eval_result.get('safety', 0):.0%} | 不含风险词 |",
        f"| 工具调用准确性 | {eval_result.get('tool_accuracy', 0):.0%} | 覆盖 {len(TOOL_NAMES)} 个工具的比例 |",
        f"| 事实一致性 | {eval_result.get('factual_consistency', 0):.0%} | POI 名称来自检索结果的比例 |",
        f"| **综合得分** | **{eval_result.get('overall', 0):.0%}** | 五维度平均 |",
        "",
        "## 工具调用记录",
        ""
    ]

    if tool_calls_log:
        for entry in tool_calls_log:
            lines.append(f"- **{entry.get('tool_name', '未知')}**: 返回 {entry.get('output_count', 0)} 条结果")
    else:
        lines.append("- 无工具调用记录")

    return "\n".join(lines)
