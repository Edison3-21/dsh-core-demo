import asyncio
import sys
from pathlib import Path

# 支持直接运行 python src/tui.py（这时项目根目录不在 sys.path 中）
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import run_agent
from src.config import CLEANED_DIR, RAW_DIR, ROOT, SAMPLE_DIR
from src.llm import LLM, LLMError
from src.log import log_enabled, set_log_level
from src.tools import TOOL_DEFINITIONS, tool_map

BANNER = """DDDD SSSS  H H
D D  S     H H
D D  SSS   HHHHH
D D    S   H H
DDDD SSSS  H H
dsh · 数据爬虫与清洗 Agent
/help 查看命令，exit 退出
"""


def fix_console_encoding():
    # Windows 终端默认是 GBK，中文和特殊符号可能乱码或报错
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


async def main(show_log=True):
    # 不传 --no-log 时，沿用 .env 里的 DSH_LOG 设置
    if not show_log:
        set_log_level("off")

    try:
        llm = LLM()
    except LLMError as e:
        print(f"\n[启动失败] {e}")
        return

    messages = []
    print(BANNER)

    while True:
        try:
            user_text = input("ubuntu@server:~/dsh-core-demo$ ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break

        cmd = user_text.strip()
        if not cmd:
            continue

        if cmd.lower() in ("exit", "quit"):
            print("再见")
            break
        if cmd == "/help":
            print("直接输入需求即可，例如：")
            print("  抓取 https://example.com 的表格并保存")
            print("  分析 data/sample/dirty_movies.csv 的数据质量")
            print("  清洗 data/sample/dirty_movies.csv")
            print("命令：/help 帮助  /log 日志  /clear 清空上下文  /files 数据文件  exit 退出")
            continue
        if cmd == "/log":
            set_log_level("off" if log_enabled() else "info")
            print(f"过程日志已{'关闭' if not log_enabled() else '开启'}")
            continue
        if cmd == "/files":
            for folder in (SAMPLE_DIR, RAW_DIR, CLEANED_DIR):
                print(f"\n[{folder.relative_to(ROOT).as_posix()}]")
                files = sorted(p for p in folder.glob("*") if p.is_file()) if folder.exists() else []
                if not files:
                    print("  (暂无文件)")
                for file in files:
                    print(f"  - {file.name}")
            continue
        if cmd == "/clear":
            messages.clear()
            print("已清空对话上下文")
            continue

        try:
            await run_agent(cmd, messages, llm, TOOL_DEFINITIONS, tool_map, max_step=8)
        except Exception as e:
            # 兜底，保证单轮出错不会让整个对话退出
            print(f"\n[错误] 本轮处理失败：{e}")


if __name__ == "__main__":
    fix_console_encoding()
    asyncio.run(main(show_log="--no-log" not in sys.argv))
