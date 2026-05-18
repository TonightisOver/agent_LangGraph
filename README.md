# 🏷️ 小红书生活决策 Agent Demo

[![Python](https://img.shields.io/badge/Python-3.11-306998?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1c3c3c?logo=langchain)](https://langchain-ai.github.io/langgraph/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-112_passed-3fb950?logo=pytest)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

基于 **LangGraph** 构建的旅游攻略 Agent 系统，完整展示 LLM Agent 的核心范式：**意图路由 → 结构化提取 → 工具调用循环 → RAG 方案生成 → 多维度评测**。3 个验收 Case 全部 100% 通过。

## 🎯 一句话概述

用户说 "_带爸妈去大阪 5 天，预算 1.5 万，轻松一点_" → Agent 自动识别意图、提取参数、调用 4 个工具检索数据、生成含 7 个章节的结构化攻略 → 5 维度规则评测打分 → Trace 和报告持久化保存。

## 🏗️ 架构总览

```
START
  │
  ▼
memory_load ─── 读取用户历史偏好
  │
  ▼
intent_router ── LLM 分类 + 关键词降级 ──┬── unsupported ──► END（非旅游）
  │                                        │
  ▼                                        │
planner ──────── LLM 提取结构化参数         │
  │              手动构造 4 个 tool_calls    │
  ▼                                        │
tool_caller ──── ToolNode 执行工具 ◄────────┘
  │               ↑ tools_condition 循环
  ▼               │
extract_results   │（一次性执行完 4 个工具）
  │
  ▼
composer ─────── RAG：检索数据 + LLM 生成 7 章节 Markdown
  │
  ▼
evaluator ────── 5 维度规则评测（0 延迟）
  │
  ▼
memory_save ──── 保存偏好供下轮使用
  │
  ▼
END
```

**8 个节点、2 条条件边、1 个工具循环**，全程由 `AgentState` TypedDict 统一承载数据流。

## 🚀 快速开始

### Docker 一键运行（推荐）

```bash
# 1. 配置 API Key
cp .env.example .env
# 编辑 .env：填入 OPENAI_API_KEY（OpenAI 或 DeepSeek 均可）

# 2. 构建并运行
docker build -t xiaohongshu-agent .
docker run --rm --env-file .env -v $(pwd)/outputs:/app/outputs xiaohongshu-agent
```

### 本地运行

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入 API Key
python src/main.py --case all   # 跑 3 个预设 Case
python src/main.py --query "你的旅行需求"  # 自定义 Query
```

## 🔑 API 配置指南

项目使用 `langchain-openai` 的 `ChatOpenAI` 客户端，兼容 **任何 OpenAI 兼容 API**（OpenAI / DeepSeek / 通义千问 / 智谱 / Ollama 等）。只需修改 3 个环境变量。

### 方式 A：DeepSeek（默认，推荐国内用户）

```bash
# .env
OPENAI_API_KEY=sk-your-deepseek-key
LLM_MODEL=deepseek-chat
LLM_BASE_URL=https://api.deepseek.com
```

| 模型 | 说明 | 价格 |
|------|------|------|
| `deepseek-chat` | DeepSeek-V3，综合能力强 | ¥1/百万 token |
| `deepseek-reasoner` | DeepSeek-R1，深度推理 | ¥4/百万 token |

👉 [获取 DeepSeek API Key](https://platform.deepseek.com/api_keys)

### 方式 B：OpenAI

```bash
# .env
OPENAI_API_KEY=sk-your-openai-key
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
```

| 模型 | 说明 | 价格 |
|------|------|------|
| `gpt-4o-mini` | 性价比高，速度快 | $0.15/百万 token |
| `gpt-4o` | 最强综合能力 | $2.50/百万 token |

👉 [获取 OpenAI API Key](https://platform.openai.com/api-keys)

### 方式 C：其他兼容 API（通义千问 / 智谱 / Ollama 等）

任何提供 OpenAI 兼容接口的服务都可以接入：

```bash
# 通义千问示例
OPENAI_API_KEY=sk-your-qwen-key
LLM_MODEL=qwen-turbo
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 本地 Ollama 示例
OPENAI_API_KEY=ollama
LLM_MODEL=llama3
LLM_BASE_URL=http://localhost:11434/v1
```

### 工作原理（代码层）

所有 LLM 调用统一通过 `ChatOpenAI` 客户端：

```python
from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    temperature=0,  # 分类/提取用 0，生成用 0.7
)
```

3 个环境变量分别对应 OpenAI SDK 的 `model`、`api_key`、`base_url` 参数。`base_url` 是兼容性的关键——指向哪个服务，请求就发往哪个服务。

### DeepSeek 兼容性适配（面试亮点）

DeepSeek API 不支持 OpenAI 的 `response_format`（JSON Schema 模式），因此 LangChain 的 `with_structured_output()` 无法使用。本项目的解决方案：

- **Planner**：改为手动 JSON prompt → `json.loads()` 解析，绕过兼容限制
- **Router**：LLM 分类 + 关键词 fallback 双重策略
- **Composer**：纯文本生成，无兼容性问题

这是 Agent 开发中常见的"API 兼容性适配"场景，面试时可以详细展开。

## 📁 项目结构

```
xiaohongshu-agent-demo/
├── src/
│   ├── state.py          # AgentState TypedDict（图的共享内存）
│   ├── router.py         # Intent Router：LLM 分类 + 关键词降级
│   ├── planner.py        # Planner：结构化参数提取 + 手动 tool_calls
│   ├── tools.py          # 4 个 Mock 工具（@tool 装饰器）
│   ├── memory.py         # Memory：进程内跨轮偏好存储
│   ├── composer.py       # Composer：RAG 模式生成 7 章节攻略
│   ├── evaluator.py      # Evaluator：5 维度规则评测
│   ├── graph.py          # StateGraph 组装 + 工具循环 + 结果提取
│   └── main.py           # CLI 入口 + Trace/报告保存
├── data/                 # Mock 数据（12 笔记 / 18 POI / 10 商品）
├── tests/                # 112 个 pytest 用例
├── outputs/              # 运行时输出（traces + reports）
├── project_explained.html # 全景技术解析文档
├── Dockerfile
├── .env.example
├── requirements.txt
└── README.md
```

## 🔧 核心模块详解

| 模块 | 职责 | 关键技术点 |
|------|------|-----------|
| **Router** | 意图分类（旅游/其他） | LLM + 关键词双重降级，失败自动 fallback |
| **Planner** | 参数提取 + 发起工具调用 | Pydantic 模型 → LLM JSON 输出 → 手动构造 AIMessage.tool_calls |
| **Tools** | 4 个 Mock 工具 | `@tool` 装饰器注册，本地 JSON 关键词匹配 |
| **Memory** | 用户偏好持久化 | 模块级 dict，同进程内跨轮有效 |
| **Composer** | 方案生成 | RAG 模式：工具结果注入 Prompt → LLM 生成结构化 Markdown |
| **Evaluator** | 质量评测 | 5 维度纯规则评分，0 API 开销 |
| **Graph** | 图组装 + 工具循环 | StateGraph + ToolNode + tools_condition |

## 📊 评测维度

| 维度 | 评分方式 | 满分条件 |
|------|---------|---------|
| 相关性 | final_answer 含目的地/天数等关键词比例 | 全部命中 |
| 有用性 | 7 个章节标题覆盖率 | 7/7 章节存在 |
| 安全性 | 12 个风险词检测 | 0 命中 |
| 工具调用准确性 | 4 个工具调用覆盖率 | 4/4 工具已调用 |
| 事实一致性 | POI 名称来源验证 | 检索到的 POI 均被引用 |
| **综合** | 上述 5 维算术平均 | — |

## 🧪 测试

```bash
python -m pytest tests/ -v
# 112 passed in 0.95s
```

## 🐳 Docker

```bash
docker build -t xiaohongshu-agent .
docker run --rm --env-file .env -v $(pwd)/outputs:/app/outputs xiaohongshu-agent
```

## 📄 License

MIT
