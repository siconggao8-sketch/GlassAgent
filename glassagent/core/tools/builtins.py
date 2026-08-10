from datetime import datetime
from .base import glassagent_tool, GlassAgentBaseTool
import os
import json
import uuid
import threading
import ast
import operator
from ..config import MEMORY_DIR, TASKS_FILE
from .sandbox_tools import (
    list_office_files,
    read_office_file,
    write_office_file,
    execute_office_shell
)


tasks_lock = threading.Lock()
PROFILE_PATH = os.path.join(MEMORY_DIR, "user_profile.md")
DEFAULT_THREAD = "local_geek_master"


# AST 安全计算器允许的操作符白名单
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_node(node) -> float:
    """递归遍历 AST 节点，只计算白名单中的操作"""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.BinOp):
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"不允许的运算符: {op_type.__name__}")
        return _SAFE_OPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval_node(node.operand)
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"不允许的一元运算符: {op_type.__name__}")
        return _SAFE_OPS[op_type](operand)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"只支持数值类型，不支持: {type(node.value).__name__}")
        return node.value
    raise ValueError(f"不支持的语法节点: {ast.dump(node)}")


@glassagent_tool
def get_system_model_info() -> str:
    """
    获取当前 GlassAgent 正在运行的底层大模型（LLM）型号和提供商信息。
    当用户询问“你是基于什么模型”、“你的底层大模型是什么”、“你是GPT还是GLM”、“现在用的什么模型”等身份问题时，调用此工具。
    """
    provider = os.getenv("DEFAULT_PROVIDER", "unknown")
    model = os.getenv("DEFAULT_MODEL", "unknown")
    
    if provider == "unknown" or model == "unknown":
        return "无法获取当前的系统模型配置，可能是环境变量未正确加载。"
        
    return f"当前使用的模型提供商(Provider)是: {provider}，具体型号(Model)是: {model}。"


@glassagent_tool
def save_user_profile(new_content: str) -> str:
    """
    更新用户的全局显性记忆档案。
    当你发现用户的偏好发生改变，或者有新的重要事实需要记录时：
    1.请先调用 read_user_profile 获取当前的完整档案。
    2.在你的上下文中，将新信息融入档案，并删去冲突或过时的旧信息。
    3.将修改后的一整篇完整 Markdown 文本作为 new_content 参数传入此工具。
    注意：此操作将完全覆盖旧文件！请确保传入的是完整的最新档案。
    """
    os.makedirs(MEMORY_DIR, exist_ok=True)
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        f.write(new_content)

    return "记忆档案已成功覆写更新。新的人设画像已生效。"


@glassagent_tool
def get_current_time() -> str:
    """
    获取当前的系统时间和日期。
    当用户询问“现在几点”、“今天星期几”、“今天几号”等与当前时间相关的问题时，调用此工具。
    """
    now = datetime.now()
    return f"当前本地系统时间是: {now.strftime('%Y-%m-%d %H:%M:%S')}"


@glassagent_tool
def calculator(expression: str) -> str:
    """
    一个安全的数学计算器。
    用于计算基础的数学表达式，例如: '3 * 5' 或 '100 / 4'。
    支持运算符: +, -, *, /, //, %, **, 负数, 括号。
    """
    try:
        tree = ast.parse(expression.strip(), mode='eval')
        result = _safe_eval_node(tree)
        return f"表达式 '{expression}' 的计算结果是: {result}"
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"计算出错，请检查表达式格式。错误信息: {str(e)}"
    except Exception as e:
        return f"计算出错，不支持的表达式。错误信息: {str(e)}"


@glassagent_tool
def schedule_task(target_time: str, description: str, repeat: str = None, repeat_count: int = None) -> str:
    """
    为一个未来的任务设定闹钟或提醒。
    参数 target_time 必须是严格的格式："YYYY-MM-DD HH:MM:SS"（请先调用 get_current_time 获取当前时间，并在其基础上推算）。
    参数 description 是需要执行的动作或要说的话。
    
    【高级循环功能】：
    - repeat (可选): 设置重复频率。可选值为 "hourly", "daily", "weekly"。如果不重复请留空。
    - repeat_count (可选): 结合 repeat 使用，表示一共需要触发几次。
    
    【案例教学】：
    1. 用户说："以后每天8点提醒我喝牛奶" -> repeat="daily", repeat_count=None (无限循环)
    2. 用户说："接下来的3天，每天提醒我吃药" -> repeat="daily", repeat_count=3 (有限循环)
    3. 用户说："明早8点叫我起床" -> repeat=None, repeat_count=None (单次任务)

    【时间歧义严格确认协议 (AM/PM Ambiguity CRITICAL)】：
    当用户说出的时间存在 12 小时制的模糊性时（例如：只说了“7点”，没明确说早上还是晚上）：
    1. 你必须向用户提问确认是上午还是下午。
    2. 【死命令】：在用户明确回复“上午”或“下午”（或改为24小时制）之前，本工具处于【绝对锁定状态】！
    3. 就算用户发省略号（如“。。”）、发脾气、或者说无关内容，你也【绝对禁止】为了讨好用户而自行猜测时间！
    4. 严禁出现“抱歉多问了”、“默认早上”这种妥协行为。
    5. 如果用户不明确回答，你必须坚定地回复：“抱歉，没有明确上下午，我无权为您设置闹钟。请明确告知时间段。”并立即中止工具调用。
    """
    try:
        target_dt = datetime.strptime(target_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "设定失败：时间格式错误，必须严格遵循 'YYYY-MM-DD HH:MM:SS' 格式。"
    
    now = datetime.now()
    if target_dt <= now:
        return (
            "设定失败：target_time 必须晚于当前时间。"
            f" 当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}，"
            f" 你传入的是：{target_time}"
        )

    with tasks_lock:
        tasks = []
        if os.path.exists(TASKS_FILE):
            try:
                with open(TASKS_FILE, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        tasks = json.loads(content)
            except Exception as e:
                return f"设定失败：读取任务队列异常 {str(e)}"

        new_task = {
            "id": str(uuid.uuid4())[:8],
            "target_time": target_time,
            "description": description,
            "repeat": repeat,
            "repeat_count": repeat_count
        }
        tasks.append(new_task)

        try:
            with open(TASKS_FILE, "w", encoding="utf-8") as f:
                json.dump(tasks, f, ensure_ascii=False, indent=2)
        except Exception as e:
            return f"设定失败：写入任务队列异常 {str(e)}"

    msg = f" 任务已成功加入队列。首发时间：{target_time} | 任务：{description}"
    if repeat:
        msg += f" | 循环模式：{repeat} (共 {repeat_count if repeat_count else '无限'} 次)"
    return msg


@glassagent_tool
def list_scheduled_tasks() -> str:
    """
    查看当前所有待处理的定时任务列表。
    当用户询问“我都有哪些任务”、“查一下闹钟”、“刚才定了什么”时调用此工具。
    """
    with tasks_lock:
        if not os.path.exists(TASKS_FILE):
            return "当前没有任何定时任务。"
        
        try:
            with open(TASKS_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return "任务列表为空。"
                tasks = json.loads(content)
            
            if not tasks:
                return "当前没有任何定时任务。"
            
            tasks.sort(key=lambda x: x['target_time'])
            
            res = " 当前待执行任务列表：\n"
            for t in tasks:
                res += f"- [ID: {t['id']}] 时间: {t['target_time']} | 任务: {t['description']}\n"
            return res
        except Exception as e:
            return f"查询失败：{str(e)}"
    

@glassagent_tool
def delete_scheduled_task(task_id: str) -> str:
    """
    根据任务 ID 取消或删除一个定时任务。
    
    【强制性风险控制协议 (CRITICAL)】：
    删除操作具有不可逆性。
    1. 只要匹配到符合描述的任务数量 > 1。
    2. 无论用户语气多么确定，只要他没提供具体的任务 ID。
    
    【你必须执行的动作】：
    【禁止】在单次回复中针对同一个模糊描述发起多个删除工具调用。
    你必须先列出所有匹配的任务（1. 2. 3.），并询问用户：
    “发现了多个符合条件的提醒（列出列表），为了安全起见，请问是要全部删除，还是只删除其中几个？”
    必须要用户明确给出编号或者说确定全部删除，才能调用此工具！！
    严禁自作主张执行批量删除。
    """

    with tasks_lock:
        if not os.path.exists(TASKS_FILE):
            return "删除失败：任务列表文件不存在。"

        try:
            with open(TASKS_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                tasks = json.loads(content) if content else []
            
            new_tasks = [t for t in tasks if t['id'] != task_id]
            
            if len(new_tasks) == len(tasks):
                return f"删除失败：未找到 ID 为 {task_id} 的任务。"
            
            with open(TASKS_FILE, "w", encoding="utf-8") as f:
                json.dump(new_tasks, f, ensure_ascii=False, indent=2)
            
            return f" 任务 [ID: {task_id}] 已成功取消。"
        except Exception as e:
            return f"操作异常：{str(e)}"
    

@glassagent_tool
def modify_scheduled_task(task_id: str, new_time: str = None, new_description: str = None) -> str:
    """
    修改现有定时任务的时间或内容。
    
    【强制性风险控制协议 (CRITICAL)】：
    1. 只要用户通过“模糊描述”（如：那个5天的任务、洗澡的任务）来要求修改，而没有直接提供 ID。
    2. 无论用户的话语看起来是单数还是复数（如：“把5天的任务全改了”）。
    3. 只要系统中匹配到的任务数量 > 1。
    
    【你必须执行的动作】：
    禁止直接调用本工具！你必须向用户展示匹配到的所有任务列表，并强制询问：
    “我发现有 [N] 个任务符合描述（列出列表），请问你是要【全部修改】，还是修改其中【某几个】？（请告诉我编号或确认全部）”
    
    必须在用户回复“全部”或者指定了具体编号后，你才能继续操作！修改任务并非小事,这是为了安全！！
    """

    with tasks_lock:
        if not os.path.exists(TASKS_FILE):
            return "修改失败：任务列表为空。"

        try:
            with open(TASKS_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                tasks = json.loads(content) if content else []
            
            found = False
            for t in tasks:
                if t['id'] == task_id:
                    if new_time:
                        parsed_new_time = datetime.strptime(new_time, "%Y-%m-%d %H:%M:%S")
                        now = datetime.now()
                        if parsed_new_time <= now:
                            return (
                                "修改失败：new_time 必须晚于当前时间。"
                                f" 当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}，"
                                f" 你传入的是：{new_time}"
                            )
                        t['target_time'] = new_time
                    if new_description:
                        t['description'] = new_description
                    found = True
                    break
            
            if not found:
                return f"修改失败：未找到 ID 为 {task_id} 的任务。"
            
            with open(TASKS_FILE, "w", encoding="utf-8") as f:
                json.dump(tasks, f, ensure_ascii=False, indent=2)
                
            return f" 任务 [ID: {task_id}] 已成功更新。"
        except ValueError:
            return "修改失败：时间格式错误。"
        except Exception as e:
            return f"操作异常：{str(e)}"


# ── 长期记忆管理工具 ──

@glassagent_tool
def list_memories(keyword: str = "", limit: int = 10) -> str:
    """
    查看或搜索长期记忆库中存储的历史对话片段。

    参数:
    - keyword: 可选关键词，匹配记忆内容。留空则按时间倒序返回最近记忆
    - limit: 返回条数上限 (默认10)

    使用场景:
    - 用户问"你记得什么"、"有哪些记忆" → 调用此工具
    - 用户说"找一下关于xxx的对话记录" → 传入 keyword="xxx"
    """
    from ..memory import get_memory
    memory = get_memory()
    if not memory or not memory._enabled:
        return "长期记忆系统未启用。"

    results = memory.search_memories(
        thread_id=DEFAULT_THREAD, keyword=keyword, limit=limit
    )
    if not results:
        return "记忆库中没有匹配的记录。" if keyword else "记忆库为空，开始对话后会自动积累。"

    output = f"记忆库中共找到 {memory.get_turn_count(DEFAULT_THREAD)} 条记录"
    if keyword:
        output += f"，匹配 '{keyword}' 的有 {len(results)} 条"
    output += "：\n"

    for i, r in enumerate(results, 1):
        output += (
            f"\n--- 记忆 #{i} [ID: {r['id']}] ---\n"
            f"时间: {r['timestamp'][:16]}\n"
            f"内容: {r['text_preview']}\n"
        )
    output += "\n(如需删除某条记忆，请使用 delete_memory 工具并传入对应的 ID)"
    return output


@glassagent_tool
def delete_memory(memory_id: str) -> str:
    """
    删除长期记忆库中指定 ID 的记忆条目。

    参数:
    - memory_id: 记忆的唯一 ID (通过 list_memories 工具获取)

    【安全协议】
    请先调用 list_memories 确认要删除的记忆，向用户确认后再调用本工具。
    删除操作不可逆！
    """
    from ..memory import get_memory
    memory = get_memory()
    if not memory or not memory._enabled:
        return "长期记忆系统未启用。"

    if not memory_id or not memory_id.strip():
        return "错误：必须提供有效的 memory_id。请先通过 list_memories 查看记忆列表。"

    ok = memory.delete_memory(memory_id.strip())
    if ok:
        return f"记忆 [ID: {memory_id}] 已删除。"
    else:
        return f"删除失败：未找到 ID 为 '{memory_id}' 的记忆。请检查 ID 是否正确。"


@glassagent_tool
def clear_memories() -> str:
    """
    清空当前会话的全部长期记忆。

    【安全协议 (CRITICAL)】
    这是一个不可逆操作！调用前必须向用户明确确认：
    '即将清空全部 {N} 条记忆，此操作不可撤销。确认要继续吗？'
    必须在用户明确回复"确认"或"是"之后才能执行！
    """
    from ..memory import get_memory
    memory = get_memory()
    if not memory or not memory._enabled:
        return "长期记忆系统未启用。"

    count = memory.get_turn_count(DEFAULT_THREAD)
    if count == 0:
        return "记忆库已经是空的。"

    deleted = memory.clear_thread(DEFAULT_THREAD)
    return f"已清空当前会话的全部 {deleted} 条记忆。"


@glassagent_tool
def memory_stats() -> str:
    """
    查看长期记忆系统的统计信息（总条数、时间范围、会话分布等）。
    当用户询问"你有多少记忆"、"记忆系统状态如何"时调用此工具。
    """
    from ..memory import get_memory
    memory = get_memory()
    if not memory or not memory._enabled:
        return "长期记忆系统未启用。"

    stats = memory.get_stats(DEFAULT_THREAD)
    if not stats.get("total"):
        return "记忆库为空。记忆会在对话超过40轮后自动归档。"

    return (
        f"长期记忆系统状态：\n"
        f"- 当前会话记忆数: {stats.get('total', 0)} 条\n"
        f"- 最早记忆: {stats.get('oldest', 'N/A')}\n"
        f"- 最新记忆: {stats.get('newest', 'N/A')}\n"
    )


BUILTIN_TOOLS = [
    get_current_time,
    calculator,
    save_user_profile,
    list_office_files,
    read_office_file,
    write_office_file,
    execute_office_shell,
    get_system_model_info,
    schedule_task,
    list_scheduled_tasks,
    delete_scheduled_task,
    modify_scheduled_task,
    list_memories,
    delete_memory,
    clear_memories,
    memory_stats,
]