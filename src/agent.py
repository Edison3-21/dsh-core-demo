import asyncio
import inspect
import json

from src.llm import LLMError
from src.log import log

MAX_MESSAGES = 30          # 最多保留的消息条数，防止上下文无限膨胀
# 单条工具结果最长保留多少字。browser-fetch 的图片链接/页面链接放在正文之后，
# 上限太低会把链接整段截掉，所以放宽到 12000，由各个工具自己控制输出长度。
MAX_TOOL_RESULT_CHARS = 12000
STOP_HINT = "（系统提示）已经达到最大工具调用轮数。请停止调用工具，直接根据前面的结果给出完整的中文答案。"
LLM_RETRIES = 2            # 模型调用失败时的总尝试次数
LLM_RETRY_DELAY = 1.0      # 重试前等待秒数（按尝试次数线性增加）

_ERROR_PREFIXES = (
    "搜索失败", "抓取失败", "工具调用失败", "图片分析失败", "图片下载失败",
    "图片分析不可用", "浏览器抓取失败", "浏览器抓取次数", "微博检索失败",
    "微博时间线抓取失败", "未找到", "翻到第",
)
_STRUCTURAL_PREFIXES = (
    "搜索后端：", "部分后端失败", "标题：", "URL：", "页面描述：", "页面源码字段：",
    "渲染后正文：", "图片链接：", "页面链接：", "（页面被登录墙拦截", "帖子链接：",
    "OCR识别文字：", "视觉分析：", "PDF：",
)


def trim_messages(messages, max_messages=MAX_MESSAGES):
    """历史太长时丢掉最早的几轮对话。"""
    if len(messages) <= max_messages:
        return

    start = len(messages) - max_messages

    # 截断点必须落在 user 消息上，否则可能把 assistant(tool_calls) 和 tool 结果拆开
    while start < len(messages) and messages[start].get("role") != "user":
        start += 1

    # 如果当前这一轮本身就超长，就保留整轮，只删更早的历史
    last_user = 0
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user = i
    start = min(start, last_user)

    if start > 0:
        del messages[:start]
        log(f"[上下文] 已省略最早 {start} 条消息，保留最近 {len(messages)} 条", color="dim")


def parse_arguments(raw):
    """把模型给的 JSON 字符串转成字典，失败时返回中文错误。"""
    if not raw:
        return {}, None
    try:
        args = json.loads(raw)
    except json.JSONDecodeError:
        return None, "工具参数不是合法的 JSON。"
    if not isinstance(args, dict):
        return None, "工具参数必须是 JSON 对象。"
    return args, None


def to_text(result):
    """工具结果统一转成字符串，并限制长度。"""
    if not isinstance(result, str):
        try:
            result = json.dumps(result, ensure_ascii=False)
        except TypeError:
            result = str(result)
    if len(result) > MAX_TOOL_RESULT_CHARS:
        result = result[:MAX_TOOL_RESULT_CHARS] + "\n...[结果过长已截断]"
    return result


def answer_text(msg):
    return (msg.get("content") or "").strip() or "抱歉，模型没有返回有效内容，请重试。"


async def generate_with_retry(llm, messages, tools, attempts=LLM_RETRIES):
    """调用模型，临时性错误自动重试；不可重试的错误（如密钥无效）直接抛出。"""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return await llm.generate(messages, tools=tools)
        except LLMError as e:
            last_error = e
            retryable = getattr(e, "retryable", True)
            if attempt >= attempts or not retryable:
                raise
            log(f"[模型] 第 {attempt} 次调用失败：{e}，{LLM_RETRY_DELAY * attempt:.1f} 秒后重试", color="yellow")
            await asyncio.sleep(LLM_RETRY_DELAY * attempt)
    raise last_error


def rollback_turn(messages):
    """失败时删除本轮从最后一条 user 消息开始的内容，避免留下悬空的 tool_calls。"""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            del messages[i:]
            return


def fallback_answer(messages):
    """模型彻底不可用时，从已拿到的工具结果里抽取一个尽量可用的答案。"""
    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("综合回答："):
                value = stripped[len("综合回答："):].strip()
                if value:
                    return value[:200]
        if content.startswith(_ERROR_PREFIXES):
            continue
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(_STRUCTURAL_PREFIXES):
                continue
            if stripped.startswith(("- ", "http://", "https://")) or stripped[:1].isdigit():
                continue
            return stripped[:200]
    return ""


async def best_effort_answer(llm, messages, error):
    """出错时先尝试不带工具再问一次模型，再退回到工具结果里提取。"""
    if getattr(error, "retryable", True):
        try:
            msg = await llm.generate(messages, tools=None)
            if (msg.get("content") or "").strip():
                return msg
        except Exception as e:
            log(f"[模型] 兜底回答失败：{e}", color="yellow")
    text = fallback_answer(messages)
    if text:
        return {"role": "assistant", "content": text}
    return None


async def run_agent(user_input, messages, llm, tool_definitions, tool_map, max_step=8):
    messages.append({"role": "user", "content": user_input})
    trim_messages(messages)

    for step in range(1, max_step + 1):
        log(f"\n[第 {step}/{max_step} 步] 正在思考...", color="cyan")

        try:
            msg = await generate_with_retry(llm, messages, tool_definitions)
        except LLMError as e:
            # 模型报错时不要直接放弃：先尝试不带工具再要一次答案，再退回到工具结果
            final = await best_effort_answer(llm, messages, e)
            if final is None:
                rollback_turn(messages)
                print(f"\n[错误] {e}")
                print("本轮已中断，可以修改问题后重试。")
                return None
            messages.append(final)
            answer = answer_text(final)
            print(f"\n{answer}\n")
            return answer

        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []

        # 没有工具调用 = 模型已经可以回答了，本轮结束
        if not tool_calls:
            answer = answer_text(msg)
            print(f"\n{answer}\n")
            return answer

        log(f"[工具] 模型请求调用 {len(tool_calls)} 个工具", color="yellow")

        # 逐个执行本轮所有工具，并把结果写回上下文
        for index, tc in enumerate(tool_calls):
            name = tc["function"]["name"]
            call_id = tc.get("id") or f"call_{step}_{index}"
            args, error = parse_arguments(tc["function"].get("arguments"))

            if error:
                result = f"工具调用失败：{error}"
            elif name not in tool_map:
                result = f"工具调用失败：不存在名为 {name} 的工具。"
            else:
                log(f"   -> {name} {json.dumps(args, ensure_ascii=False)}", color="dim")
                try:
                    result = tool_map[name](**args)
                    # 工具既可以是 async 函数，也可以是普通函数
                    if inspect.isawaitable(result):
                        result = await result
                except TypeError as e:
                    result = f"工具调用失败：参数不匹配（{e}）。"
                except Exception as e:
                    result = f"工具调用失败：{e}"

            result = to_text(result)
            log(f"   <- {name} 返回 {len(result)} 字", color="dim")
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            })

        # 关键：这里不 return，继续下一轮，让模型拿到工具结果后自动汇总

    # 一直调用工具直到步数用完，强制模型不调用工具、直接汇总
    log("\n[提示] 已达到最大工具调用轮数，停止搜索并汇总答案...", color="yellow")
    messages.append({"role": "user", "content": STOP_HINT})
    try:
        final_msg = await generate_with_retry(llm, messages, None)
    except LLMError as e:
        messages.pop()          # 先移除提示语，再兜底
        final_msg = await best_effort_answer(llm, messages, e)
        if final_msg is None:
            rollback_turn(messages)
            print(f"\n[错误] {e}")
            return None
    else:
        messages.pop()          # 提示语只用于这一次调用，不留在历史里

    messages.append(final_msg)
    answer = answer_text(final_msg)
    print(f"\n{answer}\n")
    return answer
