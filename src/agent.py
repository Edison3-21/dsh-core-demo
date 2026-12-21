import asyncio
import inspect
import json
import time

from src.llm import LLMError
from src.log import log

MAX_MESSAGES = 30          # 最多保留的消息条数，防止上下文无限膨胀
# 单条工具结果最长保留多少字。browser-fetch 的图片链接/页面链接放在正文之后，
# 上限太低会把链接整段截掉，所以放宽到 12000，由各个工具自己控制输出长度。
MAX_TOOL_RESULT_CHARS = 12000
STOP_HINT = "（系统提示）已经达到最大工具调用轮数。请停止调用工具，直接根据前面的结果给出完整的中文答案。"
TIME_HINT = "（系统提示）本题剩余时间不足，请停止调用工具，直接根据前面的结果给出完整的中文答案。"
LLM_RETRIES = 2            # 模型调用失败时的总尝试次数
LLM_RETRY_DELAY = 1.0      # 重试前等待秒数（按尝试次数线性增加）

# 时间预算：deadline 是 time.monotonic() 时间戳；剩余不足 FINAL_RESERVE 时不再调工具，直接汇总
FINAL_RESERVE = 25.0       # 留给最终汇总答案的时间（秒）
MIN_SUMMARY_SECONDS = 15.0  # 截止时间已过时，最终汇总仍至少给这么多秒，避免直接交白卷
DEFAULT_TOOL_TIMEOUT = 45.0
TOOL_TIMEOUTS = {          # 个别慢工具的单独超时上限（秒）
    "browser-fetch": 50.0,
    "weibo-find-post": 80.0,
    "analyze-image": 100.0,
}
# Playwright 持久化 profile 不能并发启动，浏览器工具必须串行
SERIAL_TOOLS = {"browser-fetch"}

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


async def generate_with_retry(llm, messages, tools, attempts=LLM_RETRIES, deadline=None):
    """调用模型，临时性错误自动重试；不可重试的错误（如密钥无效）直接抛出。

    传入 deadline 时每次尝试最多等到截止时间，且临近截止时不再重试。
    """
    last_error = None
    for attempt in range(1, attempts + 1):
        timeout = None
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 3:
                raise LLMError("请求超时：剩余时间不足。")
            timeout = remaining
        error = None
        try:
            coro = llm.generate(messages, tools=tools)
            if timeout is not None:
                return await asyncio.wait_for(coro, timeout=timeout)
            return await coro
        except asyncio.TimeoutError:
            error = LLMError("请求超时，请检查网络后重试。")
        except LLMError as e:
            error = e
        last_error = error
        retryable = getattr(error, "retryable", True)
        if attempt >= attempts or not retryable:
            raise last_error
        if deadline is not None and deadline - time.monotonic() <= 5:
            raise last_error
        log(f"[模型] 第 {attempt} 次调用失败：{error}，{LLM_RETRY_DELAY * attempt:.1f} 秒后重试", color="yellow")
        await asyncio.sleep(LLM_RETRY_DELAY * attempt)
    raise last_error


def cache_key(name, args):
    """同参数的工具调用使用同一个缓存键，参数顺序不同也视为同一次调用。"""
    return name + "|" + json.dumps(args or {}, ensure_ascii=False, sort_keys=True)


async def execute_tool_calls(tool_calls, step, tool_map, cache=None, deadline=None,
                             tool_timeout=DEFAULT_TOOL_TIMEOUT):
    """执行一轮里的全部工具调用，返回 [(call_id, 结果文本), ...]（保持原顺序）。

    - 相同参数的重复调用只执行一次，其余复用结果（本轮内去重 + 跨轮缓存）
    - 非浏览器工具并发执行；browser-fetch 等串行工具逐个执行
    - 每个工具都有超时，且不会超过本题剩余时间
    """
    cache = cache if cache is not None else {}
    prepared = []
    for index, tc in enumerate(tool_calls):
        call_id = tc.get("id") or f"call_{step}_{index}"
        name = tc["function"]["name"]
        args, error = parse_arguments(tc["function"].get("arguments"))
        prepared.append({"call_id": call_id, "name": name, "args": args, "error": error, "index": index})

    results = {}
    pending = {}
    for item in prepared:
        if item["error"]:
            results[item["index"]] = f"工具调用失败：{item['error']}"
            continue
        name = item["name"]
        if name not in tool_map:
            results[item["index"]] = f"工具调用失败：不存在名为 {name} 的工具。"
            continue
        key = cache_key(name, item["args"])
        if key in cache:
            results[item["index"]] = "（缓存结果，参数与之前相同）\n" + cache[key]
            continue
        pending.setdefault(key, []).append(item)

    async def run_one(item):
        name, args = item["name"], item["args"]
        log(f"   -> {name} {json.dumps(args, ensure_ascii=False)}", color="dim")
        timeout = TOOL_TIMEOUTS.get(name, tool_timeout)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "工具调用失败：本题时间预算已用完，请直接根据已有结果回答。"
            timeout = min(timeout, remaining)
        try:
            result = tool_map[name](**args)
            # 工具既可以是 async 函数，也可以是普通函数
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, timeout=timeout)
        except asyncio.TimeoutError:
            result = f"工具调用失败：调用超时（超过 {timeout:.0f} 秒），请改用其他工具或根据已有结果回答。"
        except TypeError as e:
            result = f"工具调用失败：参数不匹配（{e}）。"
        except Exception as e:
            result = f"工具调用失败：{e}"
        if not isinstance(result, str):
            try:
                result = json.dumps(result, ensure_ascii=False)
            except TypeError:
                result = str(result)
        log(f"   <- {name} 返回 {len(result)} 字", color="dim")
        return result

    concurrent_items = []
    serial_items = []
    for key, items in pending.items():
        first = items[0]
        if first["name"] in SERIAL_TOOLS:
            serial_items.append((key, first))
        else:
            concurrent_items.append((key, first))

    if concurrent_items:
        outputs = await asyncio.gather(*[run_one(item) for _key, item in concurrent_items])
        for (key, _item), output in zip(concurrent_items, outputs):
            cache[key] = output
            for dup in pending[key]:
                results[dup["index"]] = output

    for key, item in serial_items:
        output = await run_one(item)
        cache[key] = output
        for dup in pending[key]:
            results[dup["index"]] = output

    return [(item["call_id"], results[item["index"]]) for item in prepared]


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


async def best_effort_answer(llm, messages, error, deadline=None):
    """出错时先尝试不带工具再问一次模型，再退回到工具结果里提取。"""
    if getattr(error, "retryable", True):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is None or remaining > 3:
            try:
                coro = llm.generate(messages, tools=None)
                if remaining is not None:
                    msg = await asyncio.wait_for(coro, timeout=remaining)
                else:
                    msg = await coro
                if (msg.get("content") or "").strip():
                    return msg
            except Exception as e:
                log(f"[模型] 兜底回答失败：{e}", color="yellow")
    text = fallback_answer(messages)
    if text:
        return {"role": "assistant", "content": text}
    return None


async def run_agent(user_input, messages, llm, tool_definitions, tool_map, max_step=8,
                    deadline=None, tool_timeout=DEFAULT_TOOL_TIMEOUT):
    """执行一轮对话。

    deadline: time.monotonic() 时间戳；剩余时间不足 FINAL_RESERVE 时停止调工具、直接汇总。
    """
    messages.append({"role": "user", "content": user_input})
    trim_messages(messages)
    cache = {}
    forced_reason = None

    for step in range(1, max_step + 1):
        if deadline is not None and deadline - time.monotonic() <= FINAL_RESERVE:
            forced_reason = TIME_HINT
            break

        log(f"\n[第 {step}/{max_step} 步] 正在思考...", color="cyan")

        try:
            msg = await generate_with_retry(llm, messages, tool_definitions, deadline=deadline)
        except LLMError as e:
            # 模型报错时不要直接放弃：先尝试不带工具再要一次答案，再退回到工具结果
            final = await best_effort_answer(llm, messages, e, deadline=deadline)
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

        # 剩余时间不够再跑工具：给每个 tool_call 补一条说明，然后去强制汇总
        if deadline is not None and deadline - time.monotonic() <= FINAL_RESERVE:
            for index, tc in enumerate(tool_calls):
                call_id = tc.get("id") or f"call_{step}_{index}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "（本题剩余时间不足，已跳过该工具调用，请直接根据已有结果回答）",
                })
            forced_reason = TIME_HINT
            break

        results = await execute_tool_calls(
            tool_calls, step, tool_map, cache=cache,
            deadline=deadline, tool_timeout=tool_timeout,
        )
        for call_id, result in results:
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": to_text(result),
            })

        # 关键：这里不 return，继续下一轮，让模型拿到工具结果后自动汇总

    # 步数用完或时间不足：强制模型不调用工具、直接汇总
    hint = forced_reason or STOP_HINT
    if forced_reason == TIME_HINT:
        log("\n[提示] 剩余时间不足，停止调用工具并汇总答案...", color="yellow")
    else:
        log("\n[提示] 已达到最大工具调用轮数，停止搜索并汇总答案...", color="yellow")
    summary_deadline = deadline
    if deadline is not None and deadline - time.monotonic() < MIN_SUMMARY_SECONDS:
        summary_deadline = time.monotonic() + MIN_SUMMARY_SECONDS
    messages.append({"role": "user", "content": hint})
    try:
        final_msg = await generate_with_retry(llm, messages, None, deadline=summary_deadline)
    except LLMError as e:
        messages.pop()          # 先移除提示语，再兜底
        final_msg = await best_effort_answer(llm, messages, e, deadline=summary_deadline)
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
