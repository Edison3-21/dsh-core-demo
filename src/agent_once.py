import asyncio
import contextlib
import io
import sys

from src.agent import run_agent
from src.llm import LLM
from src.log import set_log_level
from src.tools import TOOL_DEFINITIONS, tool_map


async def main():
    # 支持两种传参：命令行参数，或者标准输入
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = sys.stdin.read().strip()
    if not question:
        print("没有收到问题。")
        return

    set_log_level("off")
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            answer = await run_agent(
                question, [], LLM(), TOOL_DEFINITIONS, tool_map, max_step=8
            )
    except Exception as e:
        print(f"运行失败：{e}")
        return

    if answer:
        print(answer)
    else:
        # run_agent 出错时会打印中文提示，这里把它转出来
        print(captured.getvalue().strip() or "没有生成回答。")


if __name__ == "__main__":
    asyncio.run(main())
