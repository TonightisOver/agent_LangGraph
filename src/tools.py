"""4 个 Mock 工具函数 — 模拟小红书搜索、POI 查询、商品推荐、预算估算。

所有数据来自本地 JSON，工具函数做关键词匹配返回结果。
LangChain 的 @tool 装饰器把普通函数注册为 LangGraph ToolNode 可调用的工具。

设计决策：工具只做关键词匹配（不做向量检索），因为：
1. 本地 Demo 不需要引入向量数据库
2. 关键词匹配速度极快（0 延迟）
3. 面试时可以展开讨论"生产环境替换为向量检索 + RAG"
"""

import json
from pathlib import Path
from langchain_core.tools import tool

DATA_DIR = Path(__file__).parent.parent / "data"


def _load_json(filename: str) -> list:
    """每次调用即时读取 JSON（不是缓存），保证数据可热更新。"""
    with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@tool
def search_notes(query: str) -> list[dict]:
    """搜索小红书笔记，对 title/content/tags/city 做关键词分词匹配，最多返回 3 条。

    匹配策略：query 按空格分词，任一 token 命中即匹配。
    这是"召回优先"策略 —— 宁可多召回也不漏掉。
    """
    if not isinstance(query, str) or not query.strip():
        return []

    notes = _load_json("notes.json")
    query_lower = query.lower()
    results = []

    for note in notes:
        searchable = " ".join([
            note.get("title", ""),
            note.get("content", ""),
            " ".join(note.get("tags", [])),
            note.get("city", "")
        ]).lower()
        if any(kw in searchable for kw in query_lower.split()):
            results.append(note)
        if len(results) >= 3:
            break

    return results


@tool
def search_poi(city: str, preference: str) -> list[dict]:
    """按城市 + 偏好标签查询 POI，返回最多 5 条。

    评分策略：对每个 POI 的 tags 与 preference 关键词做交集计数，
    按匹配度降序排列 —— 越匹配越靠前。
    """
    if not isinstance(city, str) or not isinstance(preference, str):
        return []

    pois = _load_json("poi.json")
    city_lower = city.lower()
    pref_keywords = [kw.strip().lower() for kw in preference.replace("，", ",").split(",") if kw.strip()]

    city_matches = [p for p in pois if city_lower in p.get("city", "").lower()]

    if not pref_keywords:
        return city_matches[:5]

    scored = []
    for poi in city_matches:
        poi_tags = [t.lower() for t in poi.get("tags", [])]
        score = sum(1 for kw in pref_keywords if any(kw in tag for tag in poi_tags))
        scored.append((score, poi))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [poi for _, poi in scored[:5]]


@tool
def search_products(scene: str) -> list[dict]:
    """按场景标签搜索商品/服务，返回最多 3 条。"""
    if not isinstance(scene, str) or not scene.strip():
        return []

    products = _load_json("products.json")
    scene_lower = scene.lower()
    results = []

    for product in products:
        searchable = " ".join([
            product.get("scene", ""),
            product.get("description", ""),
            " ".join(product.get("tags", []))
        ]).lower()
        if any(kw in searchable for kw in scene_lower.split()):
            results.append(product)
        if len(results) >= 3:
            break

    return results


@tool
def budget_estimator(days: int, group_size: int, budget: int) -> dict:
    """估算预算合理性并给出建议。

    估算模型（简化版）：
    - 人均机票往返: ¥2500
    - 人均住宿/天: ¥400
    - 人均日常消费/天: ¥800（餐饮+交通+门票）

    budget ≥ estimated × 0.8 → 合理
    budget < estimated × 0.6 → 偏低，建议增加
    """
    if not all(isinstance(v, int) for v in [days, group_size, budget]):
        return {"reasonable": False, "estimated_total": 0, "per_person_per_day": 0, "advice": "参数类型错误"}

    if days <= 0 or group_size <= 0 or budget <= 0:
        return {"reasonable": False, "estimated_total": 0, "per_person_per_day": 0, "advice": "参数值无效"}

    BASE_DAILY_COST = 800
    FLIGHT_COST_PER_PERSON = 2500
    HOTEL_DAILY_PER_PERSON = 400

    estimated_total = (
        FLIGHT_COST_PER_PERSON * group_size
        + HOTEL_DAILY_PER_PERSON * days * group_size
        + BASE_DAILY_COST * days * group_size
    )
    per_person_per_day = estimated_total // (group_size * days)
    reasonable = budget >= estimated_total * 0.8

    if budget < estimated_total * 0.6:
        advice = f"预算偏低，建议至少准备 {estimated_total} 元。可考虑缩短行程或减少人数。"
    elif budget < estimated_total:
        advice = f"预算略显紧张，估算总费用约 {estimated_total} 元，建议适当增加预算或精简行程。"
    elif budget < estimated_total * 1.5:
        advice = f"预算合理，估算总费用约 {estimated_total} 元，还有一定余量用于购物和特色体验。"
    else:
        advice = f"预算充裕，估算总费用约 {estimated_total} 元，可以安排高品质住宿和特色体验。"

    return {
        "reasonable": reasonable,
        "estimated_total": estimated_total,
        "per_person_per_day": per_person_per_day,
        "advice": advice
    }


TOOLS = [search_notes, search_poi, search_products, budget_estimator]
