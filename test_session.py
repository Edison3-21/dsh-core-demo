import asyncio
from pathlib import Path

import pandas as pd

from src.agent import run_agent, trim_messages
from src.core.event import SessionEvent
from src.core.session import Session
from src.data_tools import clean_data, profile_data
from src.log import set_log_level
from src.tools import _key_ready, extract_page_content, merge_results, parse_html_tables

set_log_level("off")

SAMPLE = "data/sample/dirty_movies.csv"


class FakeLLM:
    """测试用的假模型，按顺序返回预先写好的消息，不联网。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def generate(self, messages, tools=None):
        self.calls.append(tools)
        if not self.replies:
            return {"role": "assistant", "content": "兜底回答"}
        return self.replies.pop(0)


def tool_call(call_id, name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def test_session_core():
    s = Session()
    events_received = []
    s.subscribe(lambda e: events_received.append(e))

    s.append(SessionEvent("user/message", {"role": "user", "content": "你好"}))
    s.append(SessionEvent("tool/call", {"name": "search", "args": {"q": "test"}}))
    s.append(SessionEvent("assistant/message", {"role": "assistant", "content": "你好"}))

    assert len(events_received) == 3, "监听器失效"
    assert len(s.derive_messages()) == 2, "消息投影过滤失败"
    assert len(s.take_snapshot()) == 3, "快照获取失败"
    print("[通过] core/session 测试通过")


def test_trim_messages():
    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})

    trim_messages(messages, max_messages=6)

    assert len(messages) <= 6
    assert messages[0]["role"] == "user", "截断后必须从 user 消息开始"
    print("[通过] 上下文裁剪测试通过")


def test_profile_data():
    text = profile_data(SAMPLE)
    assert "形状：11 行 x 5 列" in text
    assert "重复行：2 行" in text
    assert "缺失值" in text
    print("[通过] profile-data 数据质量分析测试通过")


def test_clean_data():
    output = Path("data/cleaned/pytest_cleaned.csv")
    try:
        text = clean_data(SAMPLE, output_name="pytest_cleaned.csv")
        assert output.exists(), "清洗结果没有保存"
        assert "输出文件：data/cleaned/pytest_cleaned.csv" in text

        df = pd.read_csv(output)
        assert len(df) == 8, f"清洗后应有 8 行，实际 {len(df)} 行"
        assert df["电影名"].isna().sum() == 0
        assert df["评分"].isna().sum() == 0
        assert df["票房(万元)"].isna().sum() == 0
    finally:
        if output.exists():
            output.unlink()
    print("[通过] clean-data 清洗测试通过")


def test_clean_with_units_and_header():
    sample = Path("data/sample/pytest_units.csv")
    output = Path("data/cleaned/pytest_units_cleaned.csv")
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text(
        "城市,最低气温,最高气温,天气\n"
        "城市,最低,最高,天气\n"
        "广州,12°C,20°C,晴\n"
        "北京,-3℃,7℃,晴\n"
        "广州,12°C,20°C,晴\n",
        encoding="utf-8",
    )
    try:
        text = clean_data(
            str(sample),
            output_name="pytest_units_cleaned.csv",
            drop_first_rows=1,
            rename_columns={"最低气温": "最低温度"},
        )
        assert "跳过前 1 行" in text
        assert "重命名列：最低气温 -> 最低温度" in text

        df = pd.read_csv(output)
        assert len(df) == 2, f"去掉表头残留和重复行后应有 2 行，实际 {len(df)} 行"
        assert df["最低温度"].isna().sum() == 0
        assert sorted(df["最低温度"].tolist()) == [-3, 12]
        assert "最低温度" in text and "转为数值的列" in text
    finally:
        if sample.exists():
            sample.unlink()
        if output.exists():
            output.unlink()
    print("[通过] 表头残留 + 单位清洗测试通过")


def test_path_guard():
    try:
        profile_data(".env")
        assert False, "不应该允许读取 data 目录以外的文件"
    except ValueError as e:
        assert "data 目录" in str(e)
    print("[通过] 文件路径限制测试通过")


def test_page_parser():
    html = """<html><head><title>测试页面</title></head><body>
      <script>alert(1)</script>
      <h1>数据清洗</h1>
      <p>第一段</p>
      <a href="/more">更多</a>
    </body></html>"""
    title, text, links = extract_page_content(html, "https://example.com/page")

    assert title == "测试页面"
    assert "数据清洗" in text and "alert" not in text
    assert links == ["- 更多: https://example.com/more"]
    print("[通过] 网页正文提取测试通过")


def test_table_parser():
    html = """<table>
      <tr><th>城市</th><th>温度</th></tr>
      <tr><td>广州</td><td>25</td></tr>
    </table>"""
    tables = parse_html_tables(html)

    assert len(tables) == 1
    assert list(tables[0].columns) == ["城市", "温度"]
    assert tables[0].iloc[0]["城市"] == "广州"
    print("[通过] HTML 表格解析测试通过")


def test_placeholder_key_ignored():
    assert _key_ready("sk-abc123")
    assert not _key_ready("")
    assert not _key_ready("你的密钥")
    print("[通过] 占位符密钥过滤测试通过")


def test_merge_search_results():
    groups = [
        ("tavily", [
            {"title": "A", "url": "https://a.com/", "content": "a"},
            {"title": "B", "url": "https://b.com", "content": "b"},
        ]),
        ("duckduckgo", [
            {"title": "A2", "url": "https://a.com", "content": "a2"},
            {"title": "C", "url": "https://c.com", "content": "c"},
        ]),
    ]
    merged = merge_results(groups)

    assert len(merged) == 3
    assert merged[0]["url"] == "https://a.com/"
    assert merged[0]["backends"] == ["tavily", "duckduckgo"]
    assert [item["url"] for item in merged] == [
        "https://a.com/", "https://b.com", "https://c.com"
    ]
    print("[通过] 多后端搜索结果合并测试通过")


async def test_tool_then_summarize():
    async def fake_tool(query):
        return f"搜索结果：{query}今天是晴天"

    messages = []
    llm = FakeLLM([
        tool_call("call_1", "web-search", '{"query": "广州天气"}'),
        {"role": "assistant", "content": "广州今天是晴天。"},
    ])
    answer = await run_agent(
        "广州天气怎么样", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=3,
    )

    assert answer == "广州今天是晴天。"
    assert messages[-1] == {"role": "assistant", "content": "广州今天是晴天。"}
    assert any(m["role"] == "tool" and "晴天" in m["content"] for m in messages)
    assert len(llm.calls) == 2, "工具调用后应自动再问一次模型"
    print("[通过] 工具调用后自动汇总测试通过")


async def test_max_step_forces_summary():
    async def fake_tool(query):
        return "结果"

    replies = [tool_call(f"call_{i}", "web-search", '{"query": "x"}') for i in range(2)]
    replies.append({"role": "assistant", "content": "这是最终汇总。"})
    llm = FakeLLM(replies)
    messages = []

    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=2,
    )

    assert answer == "这是最终汇总。"
    assert llm.calls[-1] is None, "强制汇总时不应该再传 tools"
    assert all("系统提示" not in str(m.get("content", "")) for m in messages), "提示语污染了历史"
    print("[通过] 最大步数强制汇总测试通过")


async def test_bad_tool_arguments():
    async def fake_tool(query):
        return "结果"

    messages = []
    llm = FakeLLM([
        tool_call("call_1", "web-search", "这不是JSON"),
        {"role": "assistant", "content": "参数有误，我直接回答。"},
    ])

    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=2,
    )

    assert answer == "参数有误，我直接回答。"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert tool_msgs and "JSON" in tool_msgs[0]["content"]
    print("[通过] 非法工具参数测试通过")


async def test_sync_tool_support():
    def sync_tool(file_path):
        return "同步工具返回的数据质量结果"

    messages = []
    llm = FakeLLM([
        tool_call("call_1", "profile-data", '{"file_path": "data/sample/dirty_movies.csv"}'),
        {"role": "assistant", "content": "分析完成。"},
    ])

    answer = await run_agent(
        "分析数据", messages, llm, [{"type": "function"}],
        {"profile-data": sync_tool}, max_step=2,
    )

    assert answer == "分析完成。"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert tool_msgs and "同步工具返回" in tool_msgs[0]["content"]
    print("[通过] 同步工具调用测试通过")


async def test_unknown_tool_and_multi_turn():
    async def fake_tool(query):
        return "结果"

    messages = []
    llm = FakeLLM([
        tool_call("call_1", "not-exist", "{}"),
        {"role": "assistant", "content": "第一轮回答"},
        {"role": "assistant", "content": "第二轮回答"},
    ])

    first = await run_agent(
        "第一轮", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=2,
    )
    second = await run_agent(
        "第二轮", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=2,
    )

    assert first == "第一轮回答"
    assert second == "第二轮回答"
    assert messages[0] == {"role": "user", "content": "第一轮"}
    assert messages[-1] == {"role": "assistant", "content": "第二轮回答"}
    print("[通过] 未知工具 + 多轮输入测试通过")


async def test_web_search_fallback():
    import src.tools as tools

    async def ok_backend(query):
        return "", [{"title": "OK", "url": "https://example.com/ok", "content": "good"}]

    async def bad_backend(query):
        raise RuntimeError("network down")

    original = tools.available_backends
    tools.available_backends = lambda: {"bad": bad_backend, "ok": ok_backend}
    try:
        text = await tools.web_search("测试", backend="auto")
    finally:
        tools.available_backends = original

    assert "搜索后端：ok" in text
    assert "https://example.com/ok" in text
    assert "部分后端失败" in text
    assert "bad" in text
    print("[通过] 多后端失败回退测试通过")


async def main():
    test_session_core()
    test_trim_messages()
    test_profile_data()
    test_clean_data()
    test_clean_with_units_and_header()
    test_path_guard()
    test_page_parser()
    test_table_parser()
    test_placeholder_key_ignored()
    test_merge_search_results()
    await test_tool_then_summarize()
    await test_max_step_forces_summary()
    await test_bad_tool_arguments()
    await test_sync_tool_support()
    await test_unknown_tool_and_multi_turn()
    await test_web_search_fallback()
    print("\n全部测试通过")


if __name__ == "__main__":
    asyncio.run(main())
