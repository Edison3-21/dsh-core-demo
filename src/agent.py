import inspect
import json

from src.llm import LLMError
from src.log import log

MAX_MESSAGES = 30          # 最多保留的消息条数，防止上下文无限膨胀
MAX_TOOL_RESULT_CHARS = 4000  # 单条工具结果最长保留多少字
STOP_HINT = "（系统提示）已经达到最大工具调用轮数。请停止调用工具，直接根据前面的结果给出完整的中文答案。"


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


async def run_agent(user_input, messages, llm, tool_definitions, tool_map, max_step=8):
    messages.append({"role": "user", "content": user_input})
    trim_messages(messages)

    for step in range(1, max_step + 1):
        log(f"\n[第 {step}/{max_step} 步] 正在思考...", color="cyan")

        try:
            msg = await llm.generate(messages, tools=tool_definitions)
        except LLMError as e:
            messages.pop()  # 回滚本轮提问，避免历史里留下没人回答的 user 消息
            print(f"\n[错误] {e}")
            print("本轮已中断，可以修改问题后重试。")
            return None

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
        final_msg = await llm.generate(messages, tools=None)
    except LLMError as e:
        messages.pop()
        print(f"\n[错误] {e}")
        return None

    messages.pop()          # 提示语只用于这一次调用，不留在历史里
    messages.append(final_msg)
    answer = answer_text(final_msg)
    print(f"\n{answer}\n")
    return answer
