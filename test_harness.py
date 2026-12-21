import asyncio
import json
import os
import tempfile
import time

from PIL import Image

import src.agent as agent_module
import src.harness_agent as ha
import src.tools as tools_module
from src.agent import MAX_TOOL_RESULT_CHARS, run_agent, to_text
from src.llm import LLMError

agent_module.LLM_RETRY_DELAY = 0


class FakeLLM:
    """按顺序返回预设消息；raise_times > 0 时先抛若干次 LLMError。"""

    def __init__(self, replies, raise_times=0, retryable=True):
        self.replies = list(replies)
        self.raise_times = raise_times
        self.retryable = retryable
        self.calls = []

    async def generate(self, messages, tools=None):
        self.calls.append(tools)
        if self.raise_times > 0:
            self.raise_times -= 1
            raise LLMError("模型服务暂时不可用", retryable=self.retryable)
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


def multi_tool_call(calls):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for call_id, name, arguments in calls
        ],
    }


# ---------- P0-1 工具结果截断 ----------

def test_browser_output_keeps_links_before_body():
    text = ("很长的正文内容" * 900)[: ha.BROWSER_MAX_TEXT]
    imgs = [{"src": f"https://wx1.sinaimg.cn/large/pic{i}.jpg", "alt": "榜单"} for i in range(20)]
    anchors = [{"href": f"https://m.weibo.cn/detail/{i}", "text": f"帖子{i}"} for i in range(30)]
    fields = [f"nickname: 测试用户{i}" for i in range(20)]

    out = ha.compose_browser_output(
        "测试页", "https://m.weibo.cn/detail/1", "页面描述", fields, text, imgs, anchors, False
    )
    trimmed = to_text(out)

    assert "https://wx1.sinaimg.cn/large/pic0.jpg" in trimmed
    assert "https://wx1.sinaimg.cn/large/pic19.jpg" in trimmed
    assert "https://m.weibo.cn/detail/0" in trimmed
    assert "https://m.weibo.cn/detail/29" in trimmed
    assert "已截断" not in trimmed, "完整输出不应该超过工具结果上限"
    assert trimmed.index("图片链接：") < trimmed.index("渲染后正文："), "链接必须在正文前面"
    assert trimmed.index("页面链接：") < trimmed.index("渲染后正文：")
    print("[通过] browser-fetch 链接前置 + 预算测试通过")


def test_to_text_limit():
    long_text = "a" * (MAX_TOOL_RESULT_CHARS + 500)
    out = to_text(long_text)
    assert out.endswith("...[结果过长已截断]")
    assert len(out) <= MAX_TOOL_RESULT_CHARS + 30
    assert MAX_TOOL_RESULT_CHARS >= 12000
    print("[通过] 工具结果长度上限测试通过")


# ---------- P0-2 视觉链路 ----------

def test_image_headers_referer():
    assert ha._image_headers("https://wx1.sinaimg.cn/large/abc.jpg")["Referer"] == "https://weibo.com/"
    assert ha._image_headers("https://pic1.zhimg.com/abc.jpg")["Referer"] == "https://www.zhihu.com/"
    assert "Referer" not in ha._image_headers("https://example.com/a.png")
    print("[通过] 图片下载 Referer 测试通过")


def test_looks_like_image():
    assert ha._looks_like_image(b"\xff\xd8\xff\xe0" + b"0" * 10)
    assert ha._looks_like_image(b"\x89PNG\r\n\x1a\n" + b"0" * 10)
    assert ha._looks_like_image(b"GIF89a" + b"0" * 10)
    assert not ha._looks_like_image("<html>请登录</html>".encode("utf-8"))
    assert not ha._looks_like_image(b"")
    print("[通过] 图片内容校验测试通过")


def test_prepare_image_tiles():
    with tempfile.TemporaryDirectory() as tmp:
        # 长图：4000px 高，底部有红色标记
        long_path = os.path.join(tmp, "long.png")
        img = Image.new("RGB", (300, 4000), "white")
        for y in range(3900, 4000):
            for x in range(0, 300, 30):
                img.putpixel((x, y), (255, 0, 0))
        img.save(long_path)

        tiles = ha.prepare_image_tiles(long_path, max_height=1600, overlap=120, max_tiles=4)
        assert len(tiles) >= 3
        for tile in tiles:
            with Image.open(tile) as t:
                assert t.height <= 1600
                assert t.format == "JPEG"
        with Image.open(tiles[-1]) as last:
            r, g, _b = last.convert("RGB").getpixel((0, last.height - 1))
            assert r > 120 and g < 80 and r - g > 80, "最后一张切片必须覆盖图片底部"

        # 小图只生成一张
        small_path = os.path.join(tmp, "small.png")
        Image.new("RGB", (300, 400), "white").save(small_path)
        assert len(ha.prepare_image_tiles(small_path)) == 1

        # 超长图先等比缩小，保证不超过 max_tiles 张
        huge_path = os.path.join(tmp, "huge.png")
        Image.new("RGB", (300, 9000), "white").save(huge_path)
        huge_tiles = ha.prepare_image_tiles(huge_path, max_tiles=4)
        assert len(huge_tiles) == 4
    print("[通过] 长图切片测试通过")


def test_vision_prompt():
    ranking = ha.build_vision_prompt("排名第一的粉丝昵称是什么？")
    assert "榜单/表格" in ranking
    assert "折线图" not in ranking
    chart = ha.build_vision_prompt("折线图中哪个月数值最高")
    assert "折线图" in chart
    print("[通过] 视觉提示词按题型生成测试通过")


# ---------- P0-3 微博直连接口 ----------

def test_normalize_month_and_keyword():
    assert ha.normalize_month_text("九月粉丝榜") == "9月粉丝榜"
    assert ha.normalize_month_text("十二月榜") == "12月榜"
    assert ha.normalize_month_text("09月榜") == "9月榜"

    assert ha.keyword_matches("9月粉丝互动榜来啦", "9月互动")
    assert ha.keyword_matches("【九月粉丝互动榜】公布", "9月互动")
    assert ha.keyword_matches("9月粉丝互动榜", "9月 互动")
    assert ha.keyword_matches("2026年9月粉丝互动榜", "2026年9月互动")
    assert ha.keyword_matches("任意内容", "")
    assert not ha.keyword_matches("8月粉丝互动榜", "9月互动")
    assert not ha.keyword_matches("9月粉丝互动榜", "10月互动")
    assert not ha.keyword_matches("2025年9月粉丝互动榜", "2026年9月互动")
    print("[通过] 微博关键词模糊匹配测试通过")


def test_extract_weibo_post():
    mblog = {
        "id": "123456",
        "created_at": "Tue Sep 01 12:00:00 +0800 2026",
        "text": "9月粉丝互动榜来啦<br />第一名：<a href='/n/abc'>@测试昵称</a>&nbsp;",
        "pics": [{"large": {"url": "https://wx1.sinaimg.cn/large/a.jpg"}}],
        "retweeted_status": {"pics": [{"url": "https://wx2.sinaimg.cn/large/b.jpg"}]},
        "page_info": {"page_pic": {"url": "https://wx3.sinaimg.cn/large/c.jpg"}},
    }
    post = ha.extract_weibo_post(mblog)
    assert post["id"] == "123456"
    assert "9月粉丝互动榜" in post["text"]
    assert "<" not in post["text"] and "&nbsp;" not in post["text"]
    assert post["pics"] == [
        "https://wx1.sinaimg.cn/large/a.jpg",
        "https://wx2.sinaimg.cn/large/b.jpg",
        "https://wx3.sinaimg.cn/large/c.jpg",
    ]
    assert post["link"] == "https://m.weibo.cn/detail/123456"
    print("[通过] 微博帖子解析（含转发/文章图）测试通过")


def test_parse_timeline_payload():
    ok_data = {
        "ok": 1,
        "data": {"cards": [{"mblog": {"id": "1", "text": "9月粉丝互动榜", "pics": []}}]},
    }
    status, posts = ha.parse_timeline_payload(ok_data)
    assert status == "ok" and len(posts) == 1

    status, posts = ha.parse_timeline_payload({"ok": 0, "msg": "请先登录"})
    assert status == "login_wall" and posts == []

    status, posts = ha.parse_timeline_payload({"ok": 0, "msg": "这里还没有内容"})
    assert status == "empty" and posts == []

    assert ha.parse_timeline_payload("not dict") == ("not_json", [])
    print("[通过] 微博时间线接口状态解析测试通过")


def test_find_uid_in_search():
    data = {
        "data": {"cards": [{"card_group": [{"user": {"screen_name": "测试博主", "id": 777}}]}]}
    }
    assert ha.find_uid_in_search(data, "测试博主") == "777"
    assert ha.find_uid_in_search(data, "不存在的博主") is None
    print("[通过] 微博 UID 查找测试通过")


async def test_weibo_find_post_flow():
    pages = {
        1: ("ok", [{"id": "1", "created_at": "t1", "text": "8月粉丝互动榜", "pics": [], "link": ""}], ""),
        2: ("ok", [{
            "id": "2",
            "created_at": "t2",
            "text": "9月粉丝互动榜公布",
            "pics": ["https://wx1.sinaimg.cn/large/rank.jpg"],
            "link": "https://m.weibo.cn/detail/2",
        }], ""),
        3: ("ok", [], ""),
    }
    originals = (ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page)
    ha._weibo_warmup = lambda cookies: None
    ha._weibo_cookie_dict = lambda: {}
    ha._fetch_timeline_page = lambda uid, page, cookies: pages.get(page, ("ok", [], ""))
    try:
        out = await ha.weibo_find_post("123456", "9月互动", max_pages=10)
    finally:
        ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page = originals

    assert "9月粉丝互动榜" in out
    assert "https://wx1.sinaimg.cn/large/rank.jpg" in out
    assert "https://m.weibo.cn/detail/2" in out
    assert "8月粉丝互动榜" not in out
    print("[通过] 微博时间线并发翻页 + 命中即停测试通过")


async def test_weibo_find_post_login_wall():
    originals = (ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page)
    ha._weibo_warmup = lambda cookies: None
    ha._weibo_cookie_dict = lambda: {}
    ha._fetch_timeline_page = lambda uid, page, cookies: ("login_wall", [], "")
    try:
        out = await ha.weibo_find_post("123456", "9月互动", max_pages=10)
    finally:
        ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page = originals
    assert "登录" in out
    print("[通过] 微博登录墙提示测试通过")


# ---------- P0-4 模型报错重试与兜底 ----------

async def test_llm_retry_success():
    llm = FakeLLM([{"role": "assistant", "content": "重试后成功"}], raise_times=1)
    messages = []
    answer = await run_agent("问题", messages, llm, [], {}, max_step=1)
    assert answer == "重试后成功"
    assert len(llm.calls) == 2
    assert messages[-1] == {"role": "assistant", "content": "重试后成功"}
    print("[通过] 模型临时错误自动重试测试通过")


async def test_llm_non_retryable():
    llm = FakeLLM([], raise_times=5, retryable=False)
    messages = [{"role": "user", "content": "旧问题"}, {"role": "assistant", "content": "旧回答"}]
    answer = await run_agent("新问题", messages, llm, [], {}, max_step=1)
    assert answer is None
    assert len(llm.calls) == 1, "不可重试错误不应重试或兜底再调模型"
    assert messages == [{"role": "user", "content": "旧问题"}, {"role": "assistant", "content": "旧回答"}]
    print("[通过] 不可重试错误回滚测试通过")


async def test_llm_failure_falls_back_to_tool_result():
    async def fake_tool(query):
        return (
            "综合回答：测试昵称\n"
            "搜索后端：deepseek\n"
            "1. [deepseek] 9月粉丝互动榜\n"
            "   https://example.com/post\n"
            "   9月粉丝互动榜公布"
        )

    class DeadLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                return tool_call("c1", "web-search", '{"query": "9月互动榜"}')
            raise LLMError("请求超时")

    messages = []
    llm = DeadLLM()
    answer = await run_agent(
        "9月互动榜第一是谁", messages, llm, [{"type": "function"}],
        {"web-search": fake_tool}, max_step=3,
    )
    assert answer == "测试昵称"
    assert messages[-1] == {"role": "assistant", "content": "测试昵称"}
    assert llm.calls == 1 + agent_module.LLM_RETRIES + 1
    print("[通过] 模型失败时从工具结果兜底测试通过")


async def test_failure_mid_turn_rolls_back_cleanly():
    async def broken_tool(query):
        return "搜索失败：所有后端都没有返回结果。"

    class HalfLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                return tool_call("c1", "web-search", '{"query": "x"}')
            raise LLMError("请求超时")

    messages = []
    answer = await run_agent(
        "问题", messages, HalfLLM(), [{"type": "function"}],
        {"web-search": broken_tool}, max_step=3,
    )
    assert answer is None
    assert messages == [], "失败后不应留下悬空的 tool_calls"
    print("[通过] 回合中途失败回滚测试通过")


# ---------- P1 时间预算 / 并发 / 缓存 ----------

def test_cache_key_ignores_arg_order():
    assert agent_module.cache_key("web-search", {"a": 1, "b": 2}) == agent_module.cache_key(
        "web-search", {"b": 2, "a": 1}
    )
    assert agent_module.cache_key("web-search", {"a": 1}) != agent_module.cache_key("web-fetch", {"a": 1})
    print("[通过] 工具缓存键归一化测试通过")


async def test_tools_run_concurrently():
    active = 0
    peak = 0

    async def slow_tool(query):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.2)
        active -= 1
        return f"结果：{query}"

    llm = FakeLLM([
        multi_tool_call([
            ("c1", "web-search", '{"query": "a"}'),
            ("c2", "web-search", '{"query": "b"}'),
            ("c3", "web-search", '{"query": "c"}'),
        ]),
        {"role": "assistant", "content": "汇总"},
    ])
    start = time.monotonic()
    messages = []
    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": slow_tool}, max_step=3,
    )
    elapsed = time.monotonic() - start
    assert answer == "汇总"
    assert peak == 3, f"三个搜索工具应并发执行，实际峰值 {peak}"
    assert elapsed < 0.45, f"并发执行应明显快于串行，实际 {elapsed:.2f}s"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3"]
    assert [m["content"] for m in tool_msgs] == ["结果：a", "结果：b", "结果：c"]
    print("[通过] 非浏览器工具并发执行测试通过")


async def test_browser_tool_stays_serial():
    active = 0
    peak = 0

    async def browser_fetch(url):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return f"页面：{url}"

    llm = FakeLLM([
        multi_tool_call([
            ("b1", "browser-fetch", '{"url": "https://a.com"}'),
            ("b2", "browser-fetch", '{"url": "https://b.com"}'),
        ]),
        {"role": "assistant", "content": "汇总"},
    ])
    answer = await run_agent(
        "问题", [], llm, [{"type": "function"}],
        {"browser-fetch": browser_fetch}, max_step=3,
    )
    assert answer == "汇总"
    assert peak == 1, "browser-fetch 必须串行执行"
    print("[通过] 浏览器工具串行执行测试通过")


async def test_duplicate_calls_cached():
    calls = 0

    async def counting_tool(query):
        nonlocal calls
        calls += 1
        return f"第{calls}次结果：{query}"

    llm = FakeLLM([
        multi_tool_call([
            ("c1", "web-search", '{"query": "同一个"}'),
            ("c2", "web-search", '{"query": "同一个"}'),
        ]),
        tool_call("c3", "web-search", '{"query": "同一个"}'),
        {"role": "assistant", "content": "汇总"},
    ])
    messages = []
    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": counting_tool}, max_step=4,
    )
    assert answer == "汇总"
    assert calls == 1, f"同参数重复调用应只执行一次，实际执行 {calls} 次"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == tool_msgs[1]["content"] == "第1次结果：同一个"
    assert "缓存结果" in tool_msgs[2]["content"]
    print("[通过] 重复工具调用去重与缓存测试通过")


async def test_tool_timeout():
    async def hanging_tool(query):
        await asyncio.sleep(5)
        return "不该返回"

    llm = FakeLLM([
        tool_call("c1", "web-search", '{"query": "慢"}'),
        {"role": "assistant", "content": "超时后的汇总"},
    ])
    start = time.monotonic()
    messages = []
    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": hanging_tool}, max_step=3, tool_timeout=0.05,
    )
    elapsed = time.monotonic() - start
    assert answer == "超时后的汇总"
    assert elapsed < 1.0
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert "超时" in tool_msgs[0]["content"]
    print("[通过] 工具调用超时测试通过")


async def test_deadline_forces_summary_without_tools():
    class SlowFakeLLM(FakeLLM):
        async def generate(self, messages, tools=None):
            await asyncio.sleep(0.1)
            return await super().generate(messages, tools)

    async def never_called(query):
        raise AssertionError("时间不足时不应再调用工具")

    # 第 1 步模型调用耗掉 0.1s 后，剩余时间落到 FINAL_RESERVE 以内 → 跳过工具直接汇总
    llm = SlowFakeLLM([
        tool_call("c1", "web-search", '{"query": "x"}'),
        {"role": "assistant", "content": "时间不足后的汇总"},
    ])
    messages = []
    deadline = time.monotonic() + agent_module.FINAL_RESERVE + 0.05
    answer = await run_agent(
        "问题", messages, llm, [{"type": "function"}],
        {"web-search": never_called}, max_step=3, deadline=deadline,
    )
    assert answer == "时间不足后的汇总"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert tool_msgs and "时间不足" in tool_msgs[0]["content"]
    assert tool_msgs[0]["tool_call_id"] == "c1"
    assert llm.calls[-1] is None, "强制汇总时不应再传 tools"

    # 一开始就超时：不进入工具循环，直接汇总
    llm2 = FakeLLM([{"role": "assistant", "content": "直接汇总"}])
    messages2 = []
    answer2 = await run_agent(
        "问题", messages2, llm2, [{"type": "function"}],
        {"web-search": never_called}, max_step=3, deadline=time.monotonic() - 1,
    )
    assert answer2 == "直接汇总"
    assert llm2.calls == [None]
    assert not any(m["role"] == "tool" for m in messages2)
    print("[通过] 时间不足跳过工具并强制汇总测试通过")


# ---------- P1 第二批：多后端搜索 / 附件 OCR / 答案后处理 / trace ----------

async def test_web_search_backends_concurrent():
    async def slow_backend(query):
        await asyncio.sleep(0.2)
        return "", [{"title": "A", "url": "https://a.com/1", "content": "a"}]

    async def fast_backend(query):
        return "综合", [{"title": "B", "url": "https://b.com/2", "content": "b"}]

    async def hang_backend(query):
        await asyncio.sleep(2)
        return "", [{"title": "C", "url": "https://c.com/3", "content": "c"}]

    original_available = tools_module.available_backends
    original_timeout = tools_module.BACKEND_TIMEOUT
    try:
        tools_module.available_backends = lambda: {"slow": slow_backend, "fast": fast_backend}
        start = time.monotonic()
        text = await tools_module.web_search("测试", backend="auto")
        elapsed = time.monotonic() - start
        assert elapsed < 0.35, f"多后端应并发执行，实际 {elapsed:.2f}s"
        assert "搜索后端：slow、fast" in text
        assert "https://a.com/1" in text and "https://b.com/2" in text
        assert "综合回答：综合" in text

        tools_module.available_backends = lambda: {"hang": hang_backend, "fast": fast_backend}
        tools_module.BACKEND_TIMEOUT = 0.05
        start = time.monotonic()
        text2 = await tools_module.web_search("测试", backend="auto")
        elapsed2 = time.monotonic() - start
        assert elapsed2 < 0.5, f"单个后端超时不应拖住整体，实际 {elapsed2:.2f}s"
        assert "部分后端失败" in text2 and "超时" in text2
        assert "https://b.com/2" in text2
    finally:
        tools_module.available_backends = original_available
        tools_module.BACKEND_TIMEOUT = original_timeout
    print("[通过] 多后端搜索并发与单后端超时测试通过")


def test_harness_tool_definitions_filter_backends():
    original = tools_module.available_backends
    tools_module.available_backends = lambda: {
        "deepseek": object(), "tavily": object(), "duckduckgo": object()
    }
    try:
        defs = ha.harness_tool_definitions()
    finally:
        tools_module.available_backends = original
    search_def = next(d for d in defs if d["function"]["name"] == "web-search")
    enum = search_def["function"]["parameters"]["properties"]["backend"]["enum"]
    assert enum == ["auto", "deepseek", "tavily"], f"枚举应按可用后端裁剪，实际 {enum}"
    original_def = next(d for d in ha.TOOL_DEFINITIONS if d["function"]["name"] == "web-search")
    assert "duckduckgo" in original_def["function"]["parameters"]["properties"]["backend"]["enum"]
    print("[通过] 搜索后端枚举按可用后端裁剪测试通过")


def test_extract_attachment_urls():
    prompt = (
        "看图 ![img](https://cdn.example.com/a.png?ticket=1) 以及 "
        "https://cdn.example.com/b.jpg 还有重复 https://cdn.example.com/a.png?ticket=1"
    )
    urls = ha.extract_attachment_urls(prompt)
    assert urls == ["https://cdn.example.com/a.png?ticket=1", "https://cdn.example.com/b.jpg"]
    assert ha.extract_attachment_urls("没有图片的问题") == []
    print("[通过] 附件链接提取测试通过")


def test_ocr_text_usable():
    assert ha.ocr_text_usable("9月粉丝互动榜 第一名 测试昵称", True)
    assert ha.ocr_text_usable("Ranking 2026 TOP 1 nickname", True)
    assert not ha.ocr_text_usable("9 TOP 1", False)
    assert not ha.ocr_text_usable("", True)
    assert not ha.ocr_text_usable("   ", True)
    assert ha.ocr_text_usable("This is an English screenshot with enough text 2026", False)
    print("[通过] OCR 结果可信度过滤测试通过")


def test_normalize_answer():
    assert ha.normalize_answer("答案：来偷浮生的半日闲") == "来偷浮生的半日闲"
    assert ha.normalize_answer("最终答案：「测试昵称」。") == "测试昵称"
    assert ha.normalize_answer("根据搜索结果，答案是：2026年9月1日（来源：某网站）") == "2026年9月1日"
    assert ha.normalize_answer("**答案：** 42\n\n说明：……") == "42"
    assert ha.normalize_answer("第一行就是答案\n第二行是解释") == "第一行就是答案"
    assert ha.normalize_answer("“带引号的答案”") == "带引号的答案"
    assert ha.normalize_answer("") == ""
    print("[通过] 答案后处理测试通过")


def test_answer_is_grounded():
    tool_texts = ["搜索后端：deepseek\n1. [deepseek] 9月粉丝互动榜\n   第一名：来偷浮生的半日闲"]
    assert ha.answer_is_grounded("来偷浮生的半日闲", tool_texts)
    assert ha.answer_is_grounded("“来偷浮生的半日闲”。", tool_texts)
    assert not ha.answer_is_grounded("完全不存在的昵称", tool_texts)
    assert ha.answer_is_grounded("随便", [])
    print("[通过] 答案依据匹配测试通过")


async def test_maybe_verify_answer():
    messages = [
        {"role": "user", "content": "问题"},
        {"role": "tool", "tool_call_id": "c1", "content": "资料：正确答案是 测试昵称"},
        {"role": "assistant", "content": "错误答案"},
    ]

    llm = FakeLLM([{"role": "assistant", "content": "答案：测试昵称"}])
    result = await ha.maybe_verify_answer("错误答案", messages, llm, deadline=time.monotonic() + 100)
    assert result == "测试昵称"
    assert len(llm.calls) == 1 and llm.calls[0] is None

    llm2 = FakeLLM([])
    result2 = await ha.maybe_verify_answer("测试昵称", messages, llm2, deadline=time.monotonic() + 100)
    assert result2 == "测试昵称"
    assert llm2.calls == []

    llm3 = FakeLLM([{"role": "assistant", "content": "不该调用"}])
    result3 = await ha.maybe_verify_answer("错误答案", messages, llm3, deadline=time.monotonic() + 5)
    assert result3 == "错误答案"
    assert llm3.calls == []
    print("[通过] 答案依据自查测试通过")


def test_write_trace_records_tool_calls():
    with tempfile.TemporaryDirectory() as tmp:
        original = os.environ.get("HB_WORKDIR")
        os.environ["HB_WORKDIR"] = tmp
        try:
            messages = [
                {"role": "user", "content": "问题+OCR"},
                tool_call("c1", "web-search", '{"query": "x"}'),
                {"role": "tool", "tool_call_id": "c1", "content": "搜索结果"},
                {"role": "assistant", "content": "最终答案"},
            ]
            path = ha.write_trace("原始问题", "最终答案", messages)
            with open(path, encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]

            # 不传 messages 时保持旧的 2 行格式
            path2 = ha.write_trace("问题", "答案", None)
            with open(path2, encoding="utf-8") as f:
                legacy = [json.loads(line) for line in f if line.strip()]
        finally:
            if original is None:
                os.environ.pop("HB_WORKDIR", None)
            else:
                os.environ["HB_WORKDIR"] = original
    assert [r["role"] for r in records] == ["user", "assistant", "tool", "assistant"]
    assert records[0]["content"] == "原始问题"
    assert records[1]["tool_calls"][0]["name"] == "web-search"
    assert records[2]["name"] == "web-search" and records[2]["tool_call_id"] == "c1"
    assert records[-1]["content"] == "最终答案"
    assert [r["role"] for r in legacy] == ["user", "assistant"]
    print("[通过] trace 记录工具调用测试通过")


# ---------- P2 边界测试 ----------

def test_load_cookie_file_boundaries():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cookies.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([
                {"name": "SUB", "value": "abc", "domain": ".weibo.com", "sameSite": "bad"},
                {"name": "", "value": "x"},
                {"name": "keep", "value": "v", "domain": ".zhihu.com"},
                "not-a-dict",
            ], f)
        original = os.environ.get("HB_WEIBO_COOKIES")
        os.environ["HB_WEIBO_COOKIES"] = path
        try:
            cookies = ha.load_cookie_file()
        finally:
            if original is None:
                os.environ.pop("HB_WEIBO_COOKIES", None)
            else:
                os.environ["HB_WEIBO_COOKIES"] = original

        assert len(cookies) == 2
        assert cookies[0]["name"] == "SUB"
        assert cookies[0]["domain"] == ".weibo.cn", "微博 cookie 域名要统一成 .weibo.cn"
        assert cookies[0]["sameSite"] == "Lax"
        assert cookies[1]["domain"] == ".zhihu.com", "非微博 cookie 域名应保留"
    print("[通过] cookie 文件解析边界测试通过")


def test_guess_image_ext():
    assert ha._guess_image_ext("image/jpeg", "https://a.com/x") == ".jpg"
    assert ha._guess_image_ext("image/webp", "https://a.com/x") == ".webp"
    assert ha._guess_image_ext("application/octet-stream", "https://a.com/x.PNG?q=1") == ".png"
    assert ha._guess_image_ext("", "https://a.com/x.jpeg") == ".jpg"
    assert ha._guess_image_ext("", "https://a.com/x") == ".png"
    print("[通过] 图片扩展名推断测试通过")


def test_compose_browser_output_filters():
    out = ha.compose_browser_output(
        title="页面",
        url="https://example.com",
        meta_desc="",
        field_lines=[],
        text="正文",
        imgs=[
            {"src": "https://a.com/1.jpg", "alt": "图1"},
            {"src": "https://a.com/1.jpg", "alt": "重复"},
            {"src": "javascript:void(0)", "alt": "非法"},
        ],
        anchors=[
            {"href": "https://example.com/passport/login", "text": "登录"},
            {"href": "https://example.com/post/1", "text": "帖子1"},
            {"href": "https://example.com/post/1", "text": "重复"},
        ],
        blocked=True,
    )
    assert out.count("https://a.com/1.jpg") == 1
    assert "javascript" not in out
    assert "passport" not in out
    assert out.count("https://example.com/post/1") == 1
    assert "页面被登录墙拦截" in out
    print("[通过] browser-fetch 输出过滤与去重边界测试通过")


async def test_weibo_find_post_all_pages_error():
    originals = (ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page)
    ha._weibo_warmup = lambda cookies: None
    ha._weibo_cookie_dict = lambda: {}
    ha._fetch_timeline_page = lambda uid, page, cookies: ("error", [], "HTTP 432")
    try:
        out = await ha.weibo_find_post("123456", "9月互动", max_pages=10)
    finally:
        ha._weibo_warmup, ha._weibo_cookie_dict, ha._fetch_timeline_page = originals
    assert "微博时间线抓取失败" in out and "HTTP 432" in out
    print("[通过] 微博接口全部失败时的报错测试通过")


def test_normalize_answer_edges():
    assert ha.normalize_answer("答案： 「A」。 ") == "A"
    assert ha.normalize_answer("结论: 42（参考：某站）") == "42"
    long_first_line = "这是一段超过一百个字的说明文字" * 10
    result = ha.normalize_answer(long_first_line + "\n答案：最终值")
    assert result == "最终值"
    print("[通过] 答案后处理边界测试通过")


def test_answer_is_grounded_long():
    tool_texts = ["资料里提到：2026年9月粉丝互动榜第一名是测试昵称"]
    long_answer = "根据榜单，2026年9月粉丝互动榜第一名是测试昵称"
    assert ha.answer_is_grounded(long_answer, tool_texts)
    assert not ha.answer_is_grounded("完全无关的一段很长很长的结论内容", tool_texts)
    print("[通过] 长答案依据匹配边界测试通过")


async def main():
    test_browser_output_keeps_links_before_body()
    test_to_text_limit()
    test_image_headers_referer()
    test_looks_like_image()
    test_prepare_image_tiles()
    test_vision_prompt()
    test_normalize_month_and_keyword()
    test_extract_weibo_post()
    test_parse_timeline_payload()
    test_find_uid_in_search()
    await test_weibo_find_post_flow()
    await test_weibo_find_post_login_wall()
    await test_llm_retry_success()
    await test_llm_non_retryable()
    await test_llm_failure_falls_back_to_tool_result()
    await test_failure_mid_turn_rolls_back_cleanly()
    test_cache_key_ignores_arg_order()
    await test_tools_run_concurrently()
    await test_browser_tool_stays_serial()
    await test_duplicate_calls_cached()
    await test_tool_timeout()
    await test_deadline_forces_summary_without_tools()
    await test_web_search_backends_concurrent()
    test_harness_tool_definitions_filter_backends()
    test_extract_attachment_urls()
    test_ocr_text_usable()
    test_normalize_answer()
    test_answer_is_grounded()
    await test_maybe_verify_answer()
    test_write_trace_records_tool_calls()
    test_load_cookie_file_boundaries()
    test_guess_image_ext()
    test_compose_browser_output_filters()
    await test_weibo_find_post_all_pages_error()
    test_normalize_answer_edges()
    test_answer_is_grounded_long()
    print("\n全部测试通过")


if __name__ == "__main__":
    asyncio.run(main())
