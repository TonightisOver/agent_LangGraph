"""Memory 模块 — 进程内跨轮次用户偏好存储。

使用模块级 dict（而非外部存储），同进程内第二轮查询能读到第一轮保存的偏好。
生产环境演进：替换 _store 为 Redis/Postgres，或使用 LangGraph 的 SqliteSaver。
"""

_store: dict[str, dict] = {}


def load_user_memory(user_id: str) -> dict:
    """按 user_id 读取偏好，首次用户返回空 dict。"""
    return _store.get(user_id, {})


def save_user_memory(user_id: str, prefs: dict) -> None:
    """追加/更新偏好，使用 dict.update() 实现增量写入。"""
    if user_id not in _store:
        _store[user_id] = {}
    _store[user_id].update(prefs)


def memory_load_node(state: dict) -> dict:
    """图的第一个节点：在图起点加载用户历史偏好并注入 AgentState。"""
    user_id = state.get("user_input", "")[:20] or "default_user"
    memory = load_user_memory(user_id)
    return {"user_memory": memory}


def memory_save_node(state: dict) -> dict:
    """图的最后一个节点：从 travel_params 提取偏好字段并持久化。"""
    travel_params = state.get("travel_params", {})
    if not travel_params:
        return {}

    user_id = state.get("user_input", "")[:20] or "default_user"

    prefs = {}
    if travel_params.get("destination"):
        prefs["last_destination"] = travel_params["destination"]
    if travel_params.get("group_type"):
        prefs["preferred_group_type"] = travel_params["group_type"]
    if travel_params.get("budget"):
        prefs["typical_budget"] = travel_params["budget"]
    if travel_params.get("preferences"):
        prefs["interests"] = travel_params["preferences"]

    if prefs:
        save_user_memory(user_id, prefs)

    return {}
