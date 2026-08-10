"""
MCP 适配层 — 连接外部 MCP Server，将其工具转为 LangChain StructuredTool。

架构：
- 从 workspace/mcp_servers.json 读取服务器配置
- 通过 stdio 连接到每个 MCP Server
- 发现工具列表 → 转为 LangChain StructuredTool → 注册给 Agent
- 调用工具时通过 MCP 协议转发参数，返回结果
"""

import os
import json
import asyncio
import concurrent.futures
from typing import List, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model


# MCP 服务器配置文件路径
MCP_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "workspace", "mcp_servers.json",
)


async def _connect_and_list_tools(server_params: dict) -> List[dict]:
    """连接一个 MCP server 并返回其工具列表的原始 schema。

    支持两种传输方式：
    - stdio: 配置 command + args，启动本地子进程
    - HTTP: 配置 url，连接远程 Streamable HTTP 服务
    """
    from mcp import ClientSession

    if "url" in server_params:
        # Streamable HTTP 传输
        from mcp.client.streamable_http import streamable_http_client
        import httpx2

        url = server_params["url"]
        headers = server_params.get("headers", {})
        http_client = httpx2.AsyncClient(headers=headers) if headers else None
        async with streamable_http_client(url, http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": t.input_schema,
                    }
                    for t in result.tools
                ]
    else:
        # stdio 传输
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=server_params["command"],
            args=server_params.get("args", []),
            env=server_params.get("env"),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": t.input_schema,
                    }
                    for t in result.tools
                ]


def _build_args_schema(tool_name: str, input_schema: dict) -> type[BaseModel]:
    """将 MCP tool 的 JSON Schema 转为 Pydantic BaseModel"""
    fields = {}
    props = input_schema.get("properties", {})
    required = input_schema.get("required", [])

    for param_name, param_info in props.items():
        param_type = param_info.get("type", "string")
        param_desc = param_info.get("description", "")

        py_type = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
        }.get(param_type, str)

        default = ... if param_name in required else None
        fields[param_name] = (
            Optional[py_type] if not default == ... else py_type,
            Field(default=default, description=param_desc),
        )

    return create_model(
        f"MCP_{tool_name.replace('-', '_').replace('.', '_')}_Input",
        **fields,
    )


async def _call_mcp_tool(
    server_config: dict,
    tool_name: str,
    **kwargs,
) -> str:
    """调用远程 MCP 工具并返回结果。支持 stdio 和 HTTP 两种传输。"""
    from mcp import ClientSession

    args = {k: v for k, v in kwargs.items() if v is not None}

    if "url" in server_config:
        from mcp.client.streamable_http import streamable_http_client

        url = server_config["url"]
        headers = server_config.get("headers", {})
        async with streamable_http_client(url, headers=headers) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, args)
                return "\n".join(block.text for block in result.content)
    else:
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=server_config["command"],
            args=server_config.get("args", []),
            env=server_config.get("env"),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, args)
                return "\n".join(block.text for block in result.content)


def create_mcp_tool(
    tool_schema: dict,
    server_config: dict,
) -> StructuredTool:
    """将一个 MCP 工具 schema 转为 LangChain StructuredTool"""
    tool_name = tool_schema["name"]
    safe_name = tool_name.replace("-", "_").replace(".", "_").replace(" ", "_")

    args_model = _build_args_schema(tool_name, tool_schema.get("input_schema", {}))

    async def _runner(**kwargs):
        return await _call_mcp_tool(server_config, tool_name, **kwargs)

    def _sync_wrapper(**kwargs):
        return asyncio.run(_runner(**kwargs))

    server_label = server_config.get("url") or (
        f"{server_config.get('command', '')} {' '.join(server_config.get('args', []))}"
    )

    return StructuredTool.from_function(
        func=_sync_wrapper,
        name=safe_name,
        description=(
            f"[MCP] {tool_schema.get('description', '外部工具')}\n"
            f"MCP Server: {server_label}"
        ),
        args_schema=args_model,
    )


def load_mcp_tools(config_path: str = None) -> List[StructuredTool]:
    """
    同步入口：读取配置文件，连接所有 MCP Server，返回工具列表。

    Args:
        config_path: MCP 配置文件路径，默认 workspace/mcp_servers.json

    Returns:
        LangChain StructuredTool 列表
    """
    path = config_path or MCP_CONFIG_PATH

    if not os.path.exists(path):
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except Exception:
        return []

    servers = config.get("mcpServers", {})
    if not servers:
        return []

    # 并行连接所有 MCP Server
    async def _connect_all():
        async def _connect_one(name, cfg):
            try:
                schemas = await _connect_and_list_tools(cfg)
                return name, cfg, schemas, None
            except Exception as e:
                msg = str(e)
                if "validation error" in msg.lower() or "infocode" in msg:
                    msg = "非 MCP 协议响应，请检查 API Key 是否正确"
                return name, cfg, [], msg

        return await asyncio.gather(*[
            _connect_one(name, cfg) for name, cfg in servers.items()
        ])

    # 兼容同步和异步调用：检测是否已有运行中的 event loop
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        results = asyncio.run(_connect_all())
    else:
        # 已在事件循环中，在独立线程中跑避免冲突
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            results = pool.submit(asyncio.run, _connect_all()).result()

    tools = []
    for name, cfg, schemas, error in results:
        if error:
            print(f" [WARN] MCP '{name}' 连接失败: {error}")
        else:
            for schema in schemas:
                tools.append(create_mcp_tool(schema, cfg))
            print(f" [OK] MCP '{name}': {len(schemas)} 工具已注册")

    return tools
