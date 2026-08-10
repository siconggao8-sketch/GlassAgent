import os
import subprocess
from .base import glassagent_tool
from ..config import OFFICE_DIR
import re
import platform
import shlex
import time
from enum import Enum

SYS_OS = platform.system()


class ShellFailure(Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    PERMISSION = "permission"
    NETWORK = "network"
    NOT_FOUND = "not_found"
    COMMAND_ERROR = "cmd_error"
    UNKNOWN = "unknown"


# 网络相关错误关键词（跨平台，用于识别瞬时故障）
_NETWORK_KW = [
    "connection refused", "connection reset", "network is unreachable",
    "could not resolve host", "couldn't resolve host", "name resolution",
    "temporary failure", "try again", "no route to host",
    "connection timed out", "connection aborted",
]

# 沙箱拦截关键词
_PERMISSION_KW = ["permission denied", "access denied", "eacces", "not permitted"]

# 命令/文件不存在
_NOT_FOUND_KW = ["command not found", "not recognized", "no such file"]


def _classify_error(command: str, exception: Exception = None,
                    returncode: int = None, stderr: str = "",
                    stdout: str = "") -> tuple[ShellFailure, str]:
    """分析失败原因，返回 (失败类型, 修复建议)"""
    if exception is not None:
        if isinstance(exception, subprocess.TimeoutExpired):
            return ShellFailure.TIMEOUT, "命令执行超过60s被熔断，建议拆分任务或使用更小范围的数据"
        if isinstance(exception, ValueError) and "shlex" in str(exception).lower():
            return ShellFailure.COMMAND_ERROR, f"命令参数格式错误，请检查引号是否配对: {exception}"
        return ShellFailure.UNKNOWN, str(exception)

    combined = (stderr + " " + stdout).lower()

    for kw in _PERMISSION_KW:
        if kw in combined:
            return ShellFailure.PERMISSION, "权限不足，无法执行该操作"

    for kw in _NOT_FOUND_KW:
        if kw in combined:
            return ShellFailure.NOT_FOUND, "命令或文件未找到，请检查命令名和路径是否正确"

    for kw in _NETWORK_KW:
        if kw in combined:
            return ShellFailure.NETWORK, f"网络连接异常(匹配: {kw})，正在自动重试..."

    if returncode is not None and returncode != 0:
        return ShellFailure.COMMAND_ERROR, f"退出码={returncode}，请检查命令参数是否正确"

    return ShellFailure.SUCCESS, ""

def _get_safe_path(relative_path: str) -> str:
    """
    将模型传入的相对路径转换为绝对路径，并死死检查它是否越界！
    如果模型尝试传入 "../../etc/passwd"，这里会直接把它拦截。
    """
    # 将 OFFICE_DIR 转化为标准绝对路径
    base_dir = os.path.abspath(OFFICE_DIR)
    # 将目标路径转化为绝对路径
    target_path = os.path.abspath(os.path.join(base_dir, relative_path))
    
    # 核心防御：目标路径必须以 OFFICE_DIR 开头！
    if not target_path.startswith(base_dir):
        raise PermissionError(f"越权拦截：你试图访问沙盒外的路径 '{relative_path}'！你只能在 office 工位内活动。")
    
    return target_path

@glassagent_tool
def list_office_files(sub_dir: str = "") -> str:
    """
    查看你的 office 工位里有哪些文件和文件夹。
    如果 sub_dir 为空，则查看工位根目录。
    """
    try:
        target_dir = _get_safe_path(sub_dir)
        if not os.path.exists(target_dir):
            return f"目录不存在：{sub_dir}"
        
        items = os.listdir(target_dir)
        if not items:
            return f"[{sub_dir if sub_dir else 'office 根目录'}] 是空的。"
        
        # 格式化输出，标注是文件还是文件夹
        result = []
        for item in items:
            item_path = os.path.join(target_dir, item)
            item_type = "📁" if os.path.isdir(item_path) else "📄"
            result.append(f"{item_type} {item}")
            
        return "\n".join(result)
    except Exception as e:
        return str(e)
    
@glassagent_tool
def read_office_file(filepath: str) -> str:
    """
    读取 office 工位里指定文件的内容。
    filepath 参数应该是相对于 office 的路径，例如 "test.py" 或 "skills/my_skill.py"。
    """
    try:
        target_path = _get_safe_path(filepath)
        if not os.path.exists(target_path):
            return f"文件不存在：{filepath}"
        
        with open(target_path, "r", encoding="utf-8") as f:
            content = f.read()
            # 防爆截断：防止读取几个 G 的日志把 Token 撑爆
            if len(content) > 10000:
                return content[:10000] + "\n\n...[内容过长，已被安全截断]..."
            return content
    except Exception as e:
        return str(e)
    
@glassagent_tool
def write_office_file(filepath: str, content: str, mode: str = "w") -> str:
    """
    在 office 工位里操作文件内容。
    
    参数说明:
    - filepath: 相对路径，例如 "spider.py" 或 "docs/readme.md"。
    - content: 要写入的具体文本或代码内容。
    - mode: 写入模式。
        - "w" (默认): 【覆盖/新建】模式。如果文件已存在，将彻底清空原内容并写入新内容！
        - "a": 【追加】模式。保留原内容，将新内容追加到文件最末尾（常用于写日志或在文件末尾新增函数）。
        
    ⚠️ 智能体操作规范：
    1. 如果你要修改一个长文件中间的某几行，目前最安全的做法是：读取原文件，在你的内存中完成替换，然后用 "w" 模式把【完整的最新代码】重写进去。
    2. 如果你需要重命名文件或删除文件，请直接使用 execute_office_shell 工具执行 `mv` 或 `rm` 命令。
    3. 禁止编写 与 跳出office工位 相关的任何语言脚本！
    """
    try:
        target_path = _get_safe_path(filepath)
        
        # 严格校验传入的 mode
        if mode not in ["w", "a"]:
             return "❌ 错误：mode 参数必须是 'w' (覆盖) 或 'a' (追加)。"
        
        # 如果模型想在子目录里写文件，确保子目录存在
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        
        with open(target_path, mode, encoding="utf-8") as f:
            # 如果是追加模式，且内容不是以换行符开头，自动补一个换行，防止代码粘连
            if mode == "a" and not content.startswith("\n"):
                f.write("\n" + content)
            else:
                f.write(content)
                
        action = "覆盖/新建" if mode == "w" else "追加"
        return f" ● 成功以 {action} 模式写入文件：{filepath} (共 {len(content)} 字符)"
    except Exception as e:
        return str(e)
    

@glassagent_tool
def execute_office_shell(command: str) -> str:
    """
    在 office 工位中执行 Shell 命令。

    ⚠️ 【极其重要的环境限制】：
    1. 💻 跨平台注意：当前宿主机可能是 Windows、Linux 或 Mac。请根据你得到的环境反馈，使用对应的原生 Shell 命令（例如 Win 用 dir/del，Linux 用 ls/rm）。如果命令报错，请自行调整重试！
    2. 这是一个非交互式终端！所有命令必须携带免确认参数（如 -y, --quiet）。
    3. 禁止使用 cd 命令跳出当前目录，你的活动范围仅限 office。
    4. [无状态警告] 每次执行都是独立的终端进程！需要进入子目录请使用"命令链"或相对路径。
    5. 禁止一切形式跳出office工位!!! 例如运行跳出或查看office路径的任何脚本以及其他高危操作。

    【自动重试策略】：
    网络瞬时故障（连接拒绝/域名解析失败等）会自动重试，最多3次，间隔递增。
    超时、权限不足、命令错误等不会自动重试——请根据返回的失败类型和修复建议调整命令。
    """

    # ── 防线1：正则拦截路径穿越 ──
    dangerous_patterns = [
        r"\.\.",                        # 杀招1：拦截所有相对路径越权 (如 ../)
        r"(?:^|\s|[<>|&;])/",           # 杀招2：Unix 拦截绝对路径 (连 cat </etc/passwd 这种黑客写法也防了)
        r"(?:^|\s|[<>|&;])~",           # 杀招3：Unix 拦截用户主目录 (防 ~/.ssh/)
        r"(?:^|\s|[<>|&;])\\",          # 杀招4：Win 拦截根目录 (防 dir \)
        r"(?i)(?:^|\s|[<>|&;])[a-z]:",  # 杀招5：Win 拦截直接跳盘符及绝对路径 (防 D:, type C:\...)
    ]
    for pattern in dangerous_patterns:
        if re.search(pattern, command):
            return (
                f"❌ [FATAL|权限拒绝] 检测到危险的目录跳转指令。\n"
                f"● 失败类型: 沙箱越权拦截\n"
                f"● 重试: 禁止（不可重试）\n"
                f"● 修复建议: 请将操作范围限制在 office 工位内"
            )

    # ── 防线2：执行 + 失败分类 + 重试 ──
    MAX_RETRIES = 3
    BASE_BACKOFF = 2  # 秒

    last_failure_type = ShellFailure.UNKNOWN
    last_hint = ""

    for attempt in range(MAX_RETRIES):
        exception = None
        stdout = ""
        stderr = ""
        returncode = None

        try:
            result = subprocess.run(
                shlex.split(command),
                cwd=OFFICE_DIR,
                capture_output=True,
                encoding='utf-8',
                errors='replace',
                timeout=60
            )
            returncode = result.returncode
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()

            failure_type, hint = _classify_error(
                command=command, returncode=returncode,
                stderr=stderr, stdout=stdout
            )

        except subprocess.TimeoutExpired as e:
            exception = e
            failure_type, hint = _classify_error(command=command, exception=e)
        except Exception as e:
            exception = e
            failure_type, hint = _classify_error(command=command, exception=e)

        # 判断是否可以重试
        RETRYABLE = {ShellFailure.NETWORK}

        if failure_type == ShellFailure.SUCCESS:
            # 成功 → 构建输出
            output = f" ● 当前系统: {SYS_OS}\n"
            output += f" ● 执行命令: `{command}`\n"
            output += f" ● 退出码: {returncode}\n"

            if returncode != 0 and ("prompt" in stderr.lower() or "y/n" in stdout.lower()):
                output += "\n💡 提示：命令可能由于交互式等待而失败。请重试并添加 -y 参数！"

            if stdout:
                output += f"\n[STDOUT]\n{stdout[-2000:] if len(stdout) > 2000 else stdout}"
            if stderr:
                output += f"\n[STDERR]\n{stderr[-2000:] if len(stderr) > 2000 else stderr}"
            if not stdout and not stderr:
                output += "\n(静默执行完毕：无终端输出)"

            return output

        last_failure_type = failure_type
        last_hint = hint

        if failure_type in RETRYABLE and attempt < MAX_RETRIES - 1:
            wait = BASE_BACKOFF * (2 ** attempt)  # 2s, 4s
            time.sleep(wait)
            continue

        # 不可重试 或 重试耗尽 → 构建分类错误输出
        break

    # ── 分类错误输出 ──
    FATAL_LABELS = {
        ShellFailure.PERMISSION:    "[FATAL|权限拒绝]",
        ShellFailure.TIMEOUT:       "[ERROR|执行超时]",
        ShellFailure.NOT_FOUND:     "[ERROR|命令未找到]",
        ShellFailure.COMMAND_ERROR: "[ERROR|命令执行失败]",
        ShellFailure.NETWORK:       "[RETRY_EXHAUSTED|网络故障]",
        ShellFailure.UNKNOWN:       "[ERROR|未知错误]",
    }

    RETRY_HINTS = {
        ShellFailure.TIMEOUT:       "请考虑拆分任务、缩小数据范围，或检查是否有死循环",
        ShellFailure.PERMISSION:    "该操作被系统安全策略禁止，请换一种方式实现",
        ShellFailure.NOT_FOUND:     "请检查命令是否已安装、拼写是否正确",
        ShellFailure.COMMAND_ERROR: "请根据 STDERR 修正命令参数",
        ShellFailure.NETWORK:       "网络持续异常，请稍后重试或检查网络连接",
        ShellFailure.UNKNOWN:       "请检查命令拼写或尝试换一种写法",
    }

    label = FATAL_LABELS.get(last_failure_type, "[ERROR]")
    hint = RETRY_HINTS.get(last_failure_type, last_hint)
    retry_info = f"已重试{MAX_RETRIES}次" if last_failure_type == ShellFailure.NETWORK else "不可重试"

    output = (
        f"❌ {label} {last_hint}\n"
        f"● 系统: {SYS_OS}\n"
        f"● 命令: `{command}`\n"
        f"● 重试策略: {retry_info}\n"
        f"● 修复建议: {hint}"
    )
    if stdout:
        output += f"\n[STDOUT]\n{stdout[-1000:] if len(stdout) > 1000 else stdout}"
    if stderr:
        output += f"\n[STDERR]\n{stderr[-1000:] if len(stderr) > 1000 else stderr}"

    return output