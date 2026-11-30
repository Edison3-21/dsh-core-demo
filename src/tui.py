import asyncio
import shutil
import sys
import time
import unicodedata
from pathlib import Path

# 支持直接运行 python src/tui.py（这时项目根目录不在 sys.path 中）
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import run_agent
from src.config import CLEANED_DIR, DEEPSEEK_MODEL, RAW_DIR, ROOT, SAMPLE_DIR
from src.dog_art import DOG_ANSI_LINES
from src.llm import LLM, LLMError
from src.log import log_enabled, set_log_level
from src.tools import TOOL_DEFINITIONS, tool_map
from src.ui import ANSI_ON, paint

MAX_BOX_WIDTH = 100


def text_width(text):
    """中文占两个字符宽度，计算边框对齐时要用。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def page_width():
    return max(30, min(MAX_BOX_WIDTH, shutil.get_terminal_size((80, 20)).columns - 2))


def read_question():
    # 管道或关闭颜色时退化成普通输入，避免边框错位
    if not ANSI_ON:
        return input("dsh ❯ ")

    width = page_width()
    title = "─ 你的问题 "
    top = "╭" + title + "─" * (width - text_width(title)) + "╮"
    bottom = "╰" + "─" * width + "╯"

    print(paint(top, "cyan"))
    sys.stdout.write(paint("│ ", "cyan") + paint("❯ ", "bold", "magenta"))
    # 先把右边框画到行尾，再把光标移回输入位置
    sys.stdout.write("\0337" + f"\033[{width + 2}G" + paint("│", "cyan") + "\0338")
    sys.stdout.flush()

    text = input()
    print(paint(bottom, "cyan"))
    return text

DOG = r"""
       ___
     _/   \_
    /  o o  \
   |    ^    |
    \  \_/  /
     \_____/
      /   \
     /     \
    /_______\
"""

EXAMPLES = [
    "搜索广州天气，并告诉我数据来自哪些后端",
    "抓取 https://example.com 的正文",
    "提取 https://example.com 页面里的表格",
    "分析 data/sample/dirty_movies.csv 的数据质量",
    "清洗 data/sample/dirty_movies.csv",
]

HELP = """示例：
  搜索广州天气，并告诉我数据来自哪些后端
  抓取 https://example.com 的正文
  提取 https://example.com 页面里的表格
  分析 data/sample/dirty_movies.csv 的数据质量
  清洗 data/sample/dirty_movies.csv

命令：
  /help    查看帮助
  /files   查看 data 下的数据文件
  /log     开启或关闭过程日志
  /clear   清空对话上下文
  exit     退出程序"""


def print_banner():
    width = page_width()
    print(paint("━" * width, "cyan"))

    left = [
        ("  dsh  ·  数据爬虫与清洗 Agent", ("bold", "cyan")),
        ("  DATA AGENT", ("dim",)),
        ("  SEARCH / FETCH / EXTRACT / CLEAN", ("dim",)),
        ("", ()),
        (f"  模型 {DEEPSEEK_MODEL}", ()),
        (f"  工具 {len(TOOL_DEFINITIONS)} 个  ·  数据目录 data/", ()),
        ("", ()),
        ("  汪！今天想抓点什么数据？", ("yellow",)),
        ("", ()),
        ("  直接输入需求，例如：", ("bold",)),
        ("    · 搜索广州天气，并告诉我数据来自哪些后端", ()),
        ("    · 抓取 https://example.com 的正文", ()),
        ("    · 分析 data/sample/dirty_movies.csv", ()),
        ("    · 清洗 data/sample/dirty_movies.csv", ()),
        ("", ()),
        ("  命令：/help 帮助   /files 文件", ("dim",)),
        ("       /log 日志   /clear 清空   exit 退出", ("dim",)),
    ]

    if ANSI_ON and width >= 96:
        # 左边是文字说明，右边是彩色像素小狗
        for i in range(max(len(left), len(DOG_ANSI_LINES))):
            plain, styles = left[i] if i < len(left) else ("", ())
            text = paint(plain, *styles)
            text += " " * max(0, 62 - text_width(plain))
            dog = DOG_ANSI_LINES[i] if i < len(DOG_ANSI_LINES) else ""
            print(text + "  " + dog)
    else:
        for plain, styles in left:
            print(paint(plain, *styles))
        print()
        print(paint(DOG.strip("\n"), "bold"))

    print(paint("━" * width, "cyan"))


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
        print(paint(f"\n[启动失败] {e}", "red"))
        return

    messages = []
    print_banner()

    while True:
        try:
            user_text = read_question()
        except (EOFError, KeyboardInterrupt):
            print(paint("\n再见", "dim"))
            break

        cmd = user_text.strip()
        if not cmd:
            continue

        if cmd.lower() in ("exit", "quit"):
            print(paint("再见", "dim"))
            break
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/log":
            set_log_level("off" if log_enabled() else "info")
            state = "关闭" if not log_enabled() else "开启"
            print(paint(f"过程日志已{state}", "green" if log_enabled() else "dim"))
            continue
        if cmd == "/files":
            for folder in (SAMPLE_DIR, RAW_DIR, CLEANED_DIR):
                print(paint(f"\n[{folder.relative_to(ROOT).as_posix()}]", "cyan"))
                files = sorted(p for p in folder.glob("*") if p.is_file()) if folder.exists() else []
                if not files:
                    print(paint("  (暂无文件)", "dim"))
                for file in files:
                    size = file.stat().st_size / 1024
                    print(f"  - {file.name} {paint(f'({size:.1f} KB)', 'dim')}")
            continue
        if cmd == "/clear":
            messages.clear()
            print(paint("已清空对话上下文", "green"))
            continue

        print(paint("\n" + "─" * page_width(), "dim"))
        started = time.time()
        try:
            answer = await run_agent(cmd, messages, llm, TOOL_DEFINITIONS, tool_map, max_step=8)
            if answer is not None:
                print(paint(f"[完成] 本轮用时 {time.time() - started:.1f} 秒", "green"))
        except KeyboardInterrupt:
            print(paint("\n[已取消] 本轮请求已中断", "yellow"))
        except Exception as e:
            # 兜底，保证单轮出错不会让整个对话退出
            print(paint(f"\n[错误] 本轮处理失败：{e}", "red"))


if __name__ == "__main__":
    fix_console_encoding()
    asyncio.run(main(show_log="--no-log" not in sys.argv))
