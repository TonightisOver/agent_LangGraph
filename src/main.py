"""CLI 入口 + Trace/报告持久化。

支持三种运行模式：
- --case 1|2|3|all：运行预设 Case
- --query "..."：自定义查询
- --user-id：指定用户 ID，同 ID 多次运行可验证 Memory 跨轮效果
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from graph import build_graph
from evaluator import generate_eval_report

OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"
TRACES_DIR = OUTPUTS_DIR / "traces"
REPORTS_DIR = OUTPUTS_DIR / "reports"

PRESET_CASES = {
    "1": {
        "query": "我想带老婆去大阪玩5天，预算2万，喜欢美食和购物",
        "description": "情侣大阪5天美食购物游"
    },
    "2": {
        "query": "计划带爸妈去新加坡旅游4天，老人腿脚不太好，预算1.5万，希望轻松一点",
        "description": "亲子新加坡4天轻松游"
    },
    "3": {
        "query": "带6岁孩子去东京玩7天，想去迪士尼和环球影城，预算3万",
        "description": "亲子东京7天主题乐园游"
    }
}


def run_case(query: str, user_id: str, graph) -> dict:
    """执行单次 Agent 调用。

    thread_id 用作 Memory 的 user_id——同一个 thread_id 的多次调用共享偏好存储。
    """
    config = {"configurable": {"thread_id": user_id}}
    initial_state = {
        "user_input": query,
        "intent": "",
        "travel_params": {},
        "task_plan": [],
        "tool_calls_log": [],
        "retrieved_notes": [],
        "retrieved_pois": [],
        "retrieved_products": [],
        "budget_check": {},
        "final_answer": "",
        "eval_result": {},
        "user_memory": {},
        "messages": []
    }

    final_state = graph.invoke(initial_state, config=config)
    return final_state


def save_trace(state: dict, case_name: str) -> str:
    """将完整 AgentState 序列化为 JSON trace 文件。

    messages 字段包含不可序列化的 LangChain 对象，只保留 type+content。
    """
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{case_name}_{timestamp}.json"
    filepath = TRACES_DIR / filename

    serializable_state = {}
    for key, value in state.items():
        if key == "messages":
            serializable_state[key] = [
                {"type": type(m).__name__, "content": getattr(m, "content", str(m))}
                for m in (value or [])
            ]
        else:
            serializable_state[key] = value

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serializable_state, f, ensure_ascii=False, indent=2)

    return str(filepath)


def save_report(state: dict, case_name: str) -> str:
    """生成并保存 Markdown 评测报告，末尾附完整方案文本。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{case_name}_{timestamp}.md"
    filepath = REPORTS_DIR / filename

    report = generate_eval_report(state)

    final_answer = state.get("final_answer", "")
    if final_answer:
        report += f"\n\n## 生成的旅行方案\n\n{final_answer}"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report)

    return str(filepath)


def print_result(state: dict, case_name: str):
    print(f"\n{'='*60}")
    print(f"Case: {case_name}")
    print(f"{'='*60}")

    intent = state.get("intent", "unknown")
    print(f"\n[意图识别] {intent}")

    tool_calls_log = state.get("tool_calls_log", [])
    if tool_calls_log:
        print(f"\n[工具调用] 共调用 {len(tool_calls_log)} 次")
        for entry in tool_calls_log:
            print(f"  - {entry.get('tool_name')}: 返回 {entry.get('output_count', 0)} 条结果")

    final_answer = state.get("final_answer", "")
    if final_answer:
        print(f"\n[旅行方案]\n{final_answer[:500]}{'...' if len(final_answer) > 500 else ''}")

    eval_result = state.get("eval_result", {})
    if eval_result:
        print(f"\n[评测分数]")
        score_names = {
            "relevance": "相关性",
            "usefulness": "有用性",
            "safety": "安全性",
            "tool_accuracy": "工具调用准确性",
            "factual_consistency": "事实一致性",
            "overall": "综合得分"
        }
        for key, label in score_names.items():
            score = eval_result.get(key, 0)
            print(f"  {label}: {score:.0%}")


def main():
    parser = argparse.ArgumentParser(description="小红书旅游攻略 Agent")
    parser.add_argument("--case", choices=["1", "2", "3", "all"], help="运行预设 case")
    parser.add_argument("--query", type=str, help="自定义查询")
    parser.add_argument("--user-id", type=str, default="demo_user", help="用户 ID（用于记忆）")
    args = parser.parse_args()

    if not args.case and not args.query:
        parser.print_help()
        sys.exit(1)

    print("正在初始化 Agent...")
    graph = build_graph()

    if args.query:
        state = run_case(args.query, args.user_id, graph)
        case_name = "custom"
        print_result(state, case_name)
        trace_path = save_trace(state, case_name)
        report_path = save_report(state, case_name)
        print(f"\n[保存] Trace: {trace_path}")
        print(f"[保存] Report: {report_path}")

    elif args.case == "all":
        for case_id, case_info in PRESET_CASES.items():
            print(f"\n运行 Case {case_id}: {case_info['description']}")
            state = run_case(case_info["query"], f"{args.user_id}_{case_id}", graph)
            case_name = f"case{case_id}"
            print_result(state, case_info["description"])
            trace_path = save_trace(state, case_name)
            report_path = save_report(state, case_name)
            print(f"\n[保存] Trace: {trace_path}")
            print(f"[保存] Report: {report_path}")

    else:
        case_info = PRESET_CASES[args.case]
        print(f"运行 Case {args.case}: {case_info['description']}")
        state = run_case(case_info["query"], f"{args.user_id}_{args.case}", graph)
        case_name = f"case{args.case}"
        print_result(state, case_info["description"])
        trace_path = save_trace(state, case_name)
        report_path = save_report(state, case_name)
        print(f"\n[保存] Trace: {trace_path}")
        print(f"[保存] Report: {report_path}")


if __name__ == "__main__":
    main()
