import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import time

from src.agent import run_agent
from src.llm import LLM
from src.log import set_log_level
from src.tools import TOOL_DEFINITIONS, tool_map

HARNESS_PROMPT = """你是检索问答 Agent，负责在评测中回答事实性问题。
工作方式：
1. 先判断题目问的具体信息，例如日期、数字、学历、名称。
2. 需要时调用 web-search 或 web-fetch 查证，只使用工具返回的真实内容。
3. 第一句直接给出答案，问什么答什么，不要写“需要说明”“没有单一答案”之类的铺垫。
4. 如果题目问“最早提出者的学历/身份”，从搜索结果中选择最直接、最早提出该说法的人，只回答其学历或身份，不要列出多个候选。
5. 答案后可以附一行来源链接，不要长篇解释。"""


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--baseurl", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("command")
    parser.add_argument("text")
    args = parser.parse_args()
    if args.command != "prompt":
        parser.error("只支持 prompt 子命令")
    return args


def write_answer_log(prompt, answer):
    # Runner 的临时目录会被清理，所以默认写到固定的 /tmp 文件
    path = os.environ.get("HB_LOG_PATH", "/tmp/harness_answers.jsonl")
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    record = {"time": int(time.time() * 1000), "prompt": prompt, "answer": answer}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_trace(prompt, answer):
    # Runner 在自己的临时目录启动 Agent，脚本会通过 HB_WORKDIR 把目录传进来
    workdir = os.environ.get("HB_WORKDIR") or os.getcwd()
    trace_path = os.path.abspath(os.path.join(workdir, "harness_trace.jsonl"))
    now = int(time.time() * 1000)
    records = [
        {"seq": 0, "turn": 1, "time": now, "role": "user", "content": prompt},
        {"seq": 1, "turn": 1, "time": now + 1, "role": "assistant", "content": answer},
    ]
    with open(trace_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return trace_path


async def main():
    args = parse_args()
    set_log_level("off")

    # 平台会提供临时模型地址和凭据，不能再用项目自己的 key
    model = os.getenv("HB_MODEL", "default")
    llm = LLM(
        api_key=args.key,
        base_url=args.baseurl,
        model=model,
        system_prompt=HARNESS_PROMPT,
    )

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        answer = await run_agent(
            args.text, [], llm, TOOL_DEFINITIONS, tool_map, max_step=8
        )

    if not answer:
        print(captured.getvalue().strip() or "Agent 没有生成答案。", file=sys.stderr)
        return 1

    write_answer_log(args.text, answer)
    trace_path = write_trace(args.text, answer)
    result = {"answer": answer, "outputs": [], "trace": trace_path}

    print("<hb_result>")
    print(json.dumps(result, ensure_ascii=False))
    print("</hb_result>")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
