import asyncio
import io
import re
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient

from src.config import RAW_DIR, TAVILY_API_KEY
from src.data_tools import DATA_TOOL_DEFINITIONS, DATA_TOOL_MAP
from src.log import log

MAX_RESULTS = 3
MAX_CONTENT_CHARS = 500
MAX_PAGE_CHARS = 3000
MAX_LINKS = 10
MAX_TABLES = 3
PREVIEW_ROWS = 5
REQUEST_TIMEOUT = 15
HEADERS = {
    "User-Agent": "Mozilla/5.0 (course-project; data-crawling-demo) AppleWebKit/537.36"
}

_client = None


def _get_client():
    # 第一次真正用到搜索时才创建客户端，没配密钥也不会影响程序启动
    global _client
    if _client is None:
        _client = TavilyClient(api_key=TAVILY_API_KEY)
    return _client


async def web_search(query: str) -> str:
    query = (query or "").strip()
    if not query:
        return "搜索失败：搜索关键词不能为空。"
    if not TAVILY_API_KEY:
        return "搜索失败：未配置 TAVILY_API_KEY，请在 .env 文件中填写搜索服务密钥。"

    try:
        # TavilyClient 是同步库，放到线程里跑，避免卡住整个异步事件循环
        res = await asyncio.to_thread(
            _get_client().search,
            query=query,
            max_results=MAX_RESULTS,
            include_answer=True,
        )
    except Exception as e:
        log(f"[工具] web-search 异常：{e}", "debug")
        return f"搜索失败：{str(e)[:200]}，可能是网络问题或搜索服务异常。"

    if not isinstance(res, dict):
        return "搜索失败：搜索服务返回了无法识别的数据。"

    lines = []
    answer = (res.get("answer") or "").strip()
    if answer:
        lines.append(f"综合回答：{answer}")

    for i, item in enumerate(res.get("results", []), 1):
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        content = (item.get("content") or "").strip().replace("\n", " ")
        if len(content) > MAX_CONTENT_CHARS:
            content = content[:MAX_CONTENT_CHARS] + "..."
        lines.append(f"{i}. {title}\n   {url}\n   {content}")

    if not lines:
        return "没有搜到相关结果，可以换个关键词再试。"
    return "\n".join(lines)


def extract_page_content(html: str, url: str):
    """从 HTML 中提取标题、正文和链接，单独拆出来方便测试。"""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    text = soup.get_text("\n", strip=True)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + "\n...[正文过长已截断]"

    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(url, a["href"].strip())
        if not href.startswith(("http://", "https://")) or href in seen:
            continue
        seen.add(href)
        label = a.get_text(" ", strip=True)[:40] or href
        links.append(f"- {label}: {href}")
        if len(links) >= MAX_LINKS:
            break

    return title, text, links


def fetch_url(url: str):
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or resp.encoding
    return resp


async def fetch_page(url: str) -> str:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "抓取失败：URL 必须以 http:// 或 https:// 开头。"

    try:
        resp = await asyncio.to_thread(fetch_url, url)
    except requests.exceptions.Timeout:
        return "抓取失败：请求超时，请稍后重试或换一个网址。"
    except requests.exceptions.RequestException as e:
        return f"抓取失败：{str(e)[:150]}，请检查网址是否可访问。"

    title, text, links = extract_page_content(resp.text, resp.url or url)
    if not text:
        return f"页面 {resp.url or url} 没有提取到正文，内容可能是 JavaScript 动态生成的。"

    parts = [f"标题：{title or '(无标题)'}", f"URL：{resp.url or url}", "", text]
    if links:
        parts += ["", "页面链接："] + links
    return "\n".join(parts)


def parse_html_tables(html: str):
    try:
        return pd.read_html(io.StringIO(html))
    except ValueError:
        return []
    except Exception as e:
        log(f"[工具] 表格解析失败：{e}", "debug")
        return []


async def extract_tables(url: str) -> str:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "抓取失败：URL 必须以 http:// 或 https:// 开头。"

    try:
        resp = await asyncio.to_thread(fetch_url, url)
    except requests.exceptions.Timeout:
        return "抓取失败：请求超时，请稍后重试或换一个网址。"
    except requests.exceptions.RequestException as e:
        return f"抓取失败：{str(e)[:150]}，请检查网址是否可访问。"

    tables = await asyncio.to_thread(parse_html_tables, resp.text)
    if not tables:
        return "页面中没有找到 HTML 表格，可以先用 web-fetch 看看页面内容。"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    host = re.sub(r"[^a-zA-Z0-9_.-]", "_", urlparse(resp.url or url).netloc) or "page"

    details = []
    for i, table in enumerate(tables[:MAX_TABLES], 1):
        table = table.dropna(axis=1, how="all")
        if table.empty:
            continue
        filename = f"{host}_table{i}.csv"
        table.to_csv(RAW_DIR / filename, index=False, encoding="utf-8-sig")

        preview = table.head(PREVIEW_ROWS).to_string(index=False)
        if len(preview) > 1200:
            preview = preview[:1200] + "..."
        details.append(f"\ndata/raw/{filename}：{len(table)} 行 x {len(table.columns)} 列\n{preview}")

    if not details:
        return "页面中找到了表格，但内容都是空的。"

    return f"共找到 {len(tables)} 个表格，保存 {len(details)} 个到 data/raw/：" + "\n".join(details)


web_search_definition = {
    "type": "function",
    "function": {
        "name": "web-search",
        "description": "联网搜索实时信息或公开数据页面，天气、新闻、数据来源等",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"}
            },
            "required": ["query"],
        },
    },
}

fetch_page_definition = {
    "type": "function",
    "function": {
        "name": "web-fetch",
        "description": "抓取网页的标题、正文和页面链接。适合阅读文章、公告、数据说明页；需要表格时用 extract-tables。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "完整网址，必须以 http:// 或 https:// 开头"}
            },
            "required": ["url"],
        },
    },
}

extract_tables_definition = {
    "type": "function",
    "function": {
        "name": "extract-tables",
        "description": "抓取网页中的所有 HTML 表格，保存为 CSV 到 data/raw/，并返回表格预览和文件路径。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "包含表格的网页地址"}
            },
            "required": ["url"],
        },
    },
}

TOOL_DEFINITIONS = [
    web_search_definition,
    fetch_page_definition,
    extract_tables_definition,
] + DATA_TOOL_DEFINITIONS

tool_map = {
    "web-search": web_search,
    "web-fetch": fetch_page,
    "extract-tables": extract_tables,
}
tool_map.update(DATA_TOOL_MAP)
