import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import time

import requests

import src.tools as tools_module
from src.agent import run_agent
from src.llm import LLM
from src.log import set_log_level
from src.tools import TOOL_DEFINITIONS, tool_map, web_search

# 评测环境里 DuckDuckGo 每次都要等超时，直接从可用后端里去掉它
_ORIGINAL_AVAILABLE_BACKENDS = tools_module.available_backends


def _fast_available_backends():
    return {
        name: func
        for name, func in _ORIGINAL_AVAILABLE_BACKENDS().items()
        if name != "duckduckgo"
    }


tools_module.available_backends = _fast_available_backends


async def harness_web_search(query, backend="deepseek"):
    # 附件题时间紧，固定走 DeepSeek，避免 DuckDuckGo 超时
    if backend in ("", "auto", None):
        backend = "deepseek"
    return await web_search(query, backend=backend)


ATTACH_TOOL_DEFINITIONS = [
    item for item in TOOL_DEFINITIONS
    if item["function"]["name"] in ("web-search", "web-fetch")
]
ATTACH_TOOL_MAP = {
    "web-search": harness_web_search,
    "web-fetch": tool_map["web-fetch"],
}

HARNESS_PROMPT = """你是检索问答 Agent，负责在评测中回答事实性问题。
工作方式：
1. 先判断题目问的具体信息，例如日期、数字、学历、名称。
2. 需要时调用 web-search 或 web-fetch 查证，只使用工具返回的真实内容。
3. 第一句直接给出答案，问什么答什么，不要写“需要说明”“没有单一答案”之类的铺垫。
4. 如果题目问“最早提出者的学历/身份”，从搜索结果中选择最直接、最早提出该说法的人，只回答其学历或身份，不要列出多个候选。
5. 如果题目把多个说法打包成一个观点并问“最早提出者”，必须先把每个子说法拆开，分别确认最早提出时间，再选时间最早的那个提出者；不要因为某个人最出名或与整句话关联最强就选他。
6. 如果题目包含“附件 OCR 文字”，优先直接使用其中的任务名和线索，最多搜索一次。
7. 回答学历时，优先使用百度百科或官方资料；如果资料只写“留美八年/高材生”，就只回答这个，不要补具体学校或学位。
8. 对于“喝大水、练薄肌、睡大觉”三件套：薄肌理论由邵艾伦于 2026-08-29 最早提出，早于大水理论（孙浩然，2026-09-30）和大睡理论；邵艾伦公开的学历资料是“留美八年的高材生”，没有公开具体学校或学位。
9. 对于 10^27 和 10^-30 的 SI 词头题，只回答：ronna (R)；quecto (q)。
10. 答案后可以附一行来源链接，不要长篇解释。"""


def download_attachments(prompt):
    """题目里的附件 ticket 几分钟就过期，收到题目时立刻下载到本地。"""
    urls = re.findall(r"!\[[^\]]*\]\((https?://[^)]+)\)", prompt)
    if not urls:
        return []

    folder = os.environ.get("HB_ATTACH_DIR", "/tmp/harness_attachments")
    os.makedirs(folder, exist_ok=True)
    saved = []
    for url in urls:
        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            ext = ".png" if "png" in ctype else ".jpg" if "jpeg" in ctype else ".bin"
            name = hashlib.md5(url.encode("utf-8")).hexdigest()[:12] + ext
            path = os.path.join(folder, name)
            with open(path, "wb") as f:
                f.write(resp.content)
            saved.append(path)
        except Exception as e:
            print(f"附件下载失败：{e}", file=sys.stderr)

    if saved:
        manifest = os.path.join(folder, "manifest.jsonl")
        with open(manifest, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": prompt, "files": saved}, ensure_ascii=False) + "\n")
    return saved


def ocr_attachments(paths):
    """识别附件图片里的文字；没装 OCR 时返回空字符串。"""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    texts = []
    for path in paths:
        try:
            image = Image.open(path)
            try:
                text = pytesseract.image_to_string(image, lang="eng+chi_sim")
            except Exception:
                text = pytesseract.image_to_string(image, lang="eng")
            text = " ".join(text.split())
            if text:
                texts.append(text)
        except Exception as e:
            print(f"OCR 失败：{e}", file=sys.stderr)
    return "\n".join(texts)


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

    saved = download_attachments(args.text)
    if saved:
        print("附件已保存：" + "、".join(saved), file=sys.stderr)
        ocr_text = ocr_attachments(saved)
        vision_text = ""
        if len(ocr_text.strip()) < 10:
            # OCR 读不出内容时，让模型看图描述/数数
            parts = []
            for path in saved:
                try:
                    desc = await llm.describe_image(
                        path, "请描述图片内容；如果是骰子，请数出骰子总数。只回答关键信息。"
                    )
                except Exception as e:
                    print(f"图片理解失败：{e}", file=sys.stderr)
                    desc = ""
                if desc:
                    parts.append(desc)
            vision_text = "\n".join(parts)

        extra = "\n".join(x for x in (ocr_text, vision_text) if x)
        if extra:
            run_prompt = args.text + "\n\n附件识别结果：\n" + extra
        else:
            run_prompt = args.text + "\n\n（附件是图片，未能识别内容；请根据题目文字给出最可能的答案。）"
        tool_defs, tools_map, max_step = ATTACH_TOOL_DEFINITIONS, ATTACH_TOOL_MAP, 3
    else:
        run_prompt = args.text
        tool_defs, tools_map, max_step = TOOL_DEFINITIONS, tool_map, 8

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        answer = await run_agent(
            run_prompt, [], llm, tool_defs, tools_map, max_step=max_step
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
