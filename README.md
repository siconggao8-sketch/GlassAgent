# GlassAgent

企业级 AI Agent Runtime — ReAct 引擎 + 双层记忆 + 零信任沙箱 + MCP

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x-blue)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 快速开始

```bash
# 1. 安装
pip install -r requirements.txt
pip install -e .

# 2. 配置
cp .env.example .env
# 编辑 .env，填入 API Key 和模型选择

# 3. 启动
glassagent run       # 交互对话
glassagent monitor    # 实时监控面板
```

## 架构

```
glassagent/
├── core/
│   ├── agent.py          # LangGraph ReAct 引擎 + 工具熔断 + 上下文裁剪
│   ├── memory.py         # sqlite-vec 长期记忆 (RRF 混合检索)
│   ├── context.py        # 双层记忆：短期原文 + LLM 滚动摘要
│   ├── provider.py       # 多 LLM 后端适配 (DeepSeek/OpenAI/Anthropic/Ollama)
│   ├── mcp_client.py     # MCP 适配层 (stdio + HTTP 双协议)
│   ├── skill_loader.py   # 动态 Skill 懒加载 (兼容 OpenClaw/Claude Code)
│   ├── heartbeat.py      # 心跳任务调度 (时/日/周/月周期)
│   ├── logger.py         # JSONL 审计日志 (单例异步写入)
│   └── tools/
│       ├── builtins.py   # 16 个内置工具 (沙箱/记忆/任务/基础)
│       └── sandbox_tools.py # 零信任沙箱 (路径拦截 + 注入防护 + 失败分级)
├── entry/
│   ├── cli.py            # CLI 入口 (Typer)
│   ├── main.py           # 交互 REPL
│   └── monitor.py        # Rich 实时监控
└── tests/                # 8 套单元测试
```

## 核心特性

- **ReAct 引擎**：LangGraph StateGraph，工具轮数熔断、连续失败强制停止、任务感知裁剪
- **双层记忆**：短期（SQLite 近期原文 + LLM 摘要）+ 长期（sqlite-vec + embedding + RRF 混合检索）
- **零信任沙箱**：5 条正则路径拦截 + shell=False + 失败 6 类分级 + 网络瞬态自动重试
- **审计日志**：JSONL 全链路记录（LLM Input → Tool Call → Result → Response）+ Rich 实时监控
- **MCP 适配**：stdio/HTTP 双协议，S的chema 自动转换，可接入高德等外部服务
- **多模型**：DeepSeek V4 / OpenAI / Anthropic / 阿里云 DashScope / 腾讯 / Ollama
- **Skill 生态**：两阶段调用，兼容 OpenClaw / Claude Code SKILL.md 格式
- **心跳调度**：定时/周期任务，修复关机追赶风暴

## 工具生态

**内置 16 个**：沙箱操作 (4) · 记忆管理 (5) · 定时任务 (4) · 基础 (3)

**动态 Skill 4 个**：weather · web-fetch · python-runner · file-search

**MCP 外部**：高德地图 16 个工具（地理编码 / 路径规划 / POI 搜索 / 天气 / 导航）

## 配置

```env
# .env
DEFAULT_PROVIDER=other              # openai | anthropic | aliyun | tencent | ollama | other
DEFAULT_MODEL=deepseek-v4-flash
OPENAI_API_KEY=sk-your-key
OPENAI_API_BASE=https://api.deepseek.com

# Embedding (长期记忆)
EMBEDDING_API_KEY=sk-your-key
EMBEDDING_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4    # Qwen3-Embedding 0.6B
```

## License

MIT · © 2026
