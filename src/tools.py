import asyncio
import io
import re
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient

from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    RAW_DIR,
    SERPER_API_KEY,
    TAVILY_API_KEY,
)
from src.data_tools import DATA_TOOL_DEFINITIONS, DATA_TOOL_MAP
from src.log import log

MAX_RESULTS = 3
MAX_MERGED_RESULTS = 5
SEARCH_BACKENDS = ("auto", "deepseek", "tavily", "serper", "duckduckgo")
MAX_CONTENT_CHARS = 500
MAX_PAGE_CHARS = 3000
MAX_LINKS = 30
MAX_TABLES = 3
PREVIEW_ROWS = 5
REQUEST_TIMEOUT = 15
BACKEND_TIMEOUT = 12.0  # 单个搜索后端的超时时间（秒），各后端并发执行，互不拖累
HEADERS = {
    "User-Agent": "Mozilla/5.0 (course-project; data-crawling-demo) AppleWebKit/537.36"
}

_client = None


def _key_ready(key: str) -> bool:
    """密钥必须是配置好的 ASCII 字符串，中文占位符不算配置。"""
    return bool(key) and key.isascii() and "你的" not in key


def _get_client():
    # 第一次真正用到搜索时才创建客户端，没配密钥也不会影响程序启动
    global _client
    if _client is None:
        _client = TavilyClient(api_key=TAVILY_API_KEY)
    return _client


def _clean_result(title, url, content):
    """把不同后端返回的字段整理成统一格式。"""
    content = (content or "").strip().replace("\n", " ")
    if len(content) > MAX_CONTENT_CHARS:
        content = content[:MAX_CONTENT_CHARS] + "..."
    return {
        "title": (title or "").strip() or "(无标题)",
        "url": (url or "").strip(),
        "content": content,
    }


async def search_deepseek(query: str):
    """DeepSeek 官方搜索接口，复用 DEEPSEEK_API_KEY，不需要另外注册。"""
    if not _key_ready(DEEPSEEK_API_KEY):
        return "", []

    def call():
        resp = requests.post(
            DEEPSEEK_BASE_URL.rstrip("/") + "/v1/tools/search",
            headers={
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"query": query, "count": MAX_RESULTS, "need_content": False},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()

    data = await asyncio.to_thread(call)
    results = []
    for item in (data.get("results") or [])[:MAX_RESULTS]:
        url = (item.get("url") or "").strip()
        if url:
            snippet = item.get("summary") or item.get("snippet") or item.get("content")
            results.append(_clean_result(item.get("title"), url, snippet))
    return "", results


async def search_tavily(query: str):
    """Tavily 后端，返回 (综合回答, 结果列表)。"""
    # TavilyClient 是同步库，放到线程里跑，避免卡住整个异步事件循环
    res = await asyncio.to_thread(
        _get_client().search,
        query=query,
        max_results=MAX_RESULTS,
        include_answer=True,
    )
    if not isinstance(res, dict):
        return "", []

    answer = (res.get("answer") or "").strip()
    results = []
    for item in res.get("results", []):
        url = (item.get("url") or "").strip()
        if url:
            results.append(_clean_result(item.get("title"), url, item.get("content")))
    return answer, results


async def search_serper(query: str):
    """Serper 后端，返回 (综合回答, 结果列表)。"""
    if not _key_ready(SERPER_API_KEY):
        return "", []

    def call():
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": SERPER_API_KEY,
                "Content-Type": "application/json",
            },
            json={"q": query, "num": MAX_RESULTS},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()

    data = await asyncio.to_thread(call)
    results = []
    for item in (data.get("organic") or [])[:MAX_RESULTS]:
        url = (item.get("link") or "").strip()
        if url:
            results.append(_clean_result(item.get("title"), url, item.get("snippet")))
    return "", results


async def search_duckduckgo(query: str):
    """DuckDuckGo 后端，不需要 API 密钥。"""
    def call():
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError:
                raise RuntimeError("未安装 ddgs，请执行 pip install -r requirements.txt") from None
        return list(DDGS().text(query, max_results=MAX_RESULTS) or [])

    items = await asyncio.to_thread(call)
    results = []
    for item in items:
        url = (item.get("href") or "").strip()
        if url:
            results.append(_clean_result(item.get("title"), url, item.get("body")))
    return "", results


def available_backends():
    """返回当前可用的后端；DuckDuckGo 不需要密钥，所以总会加入。"""
    backends = {}
    if _key_ready(DEEPSEEK_API_KEY):
        backends["deepseek"] = search_deepseek
    if _key_ready(TAVILY_API_KEY):
        backends["tavily"] = search_tavily
    if _key_ready(SERPER_API_KEY):
        backends["serper"] = search_serper
    backends["duckduckgo"] = search_duckduckgo
    return backends


def merge_results(groups):
    """把多个后端的结果按 URL 去重合并，保留第一次出现的顺序。"""
    merged = []
    index = {}
    for backend, results in groups:
        for item in results:
            url = (item.get("url") or "").strip()
            key = url.rstrip("/").lower()
            if not key:
                continue
            if key in index:
                existing = merged[index[key]]
                if backend not in existing["backends"]:
                    existing["backends"].append(backend)
                continue
            index[key] = len(merged)
            merged.append({
                "title": item.get("title") or "(无标题)",
                "url": url,
                "content": item.get("content") or "",
                "backends": [backend],
            })
    return merged


async def _run_backend(name, func, query):
    """执行单个搜索后端，返回 (后端名, 综合回答, 结果列表, 错误信息)。"""
    try:
        answer, results = await asyncio.wait_for(func(query), timeout=BACKEND_TIMEOUT)
        return name, answer, results, None
    except asyncio.TimeoutError:
        return name, "", [], f"{name}: 请求超时（超过 {BACKEND_TIMEOUT:.0f} 秒）"
    except Exception as e:
        return name, "", [], f"{name}: {str(e)[:80]}"


async def web_search(query: str, backend: str = "auto") -> str:
    query = (query or "").strip()
    if not query:
        return "搜索失败：搜索关键词不能为空。"

    backend = str(backend or "auto").strip().lower()
    if backend not in SEARCH_BACKENDS:
        return f"搜索失败：不支持的后端 {backend}，可选 auto、deepseek、tavily、serper、duckduckgo。"

    all_backends = available_backends()
    if backend == "auto":
        selected = all_backends
    elif backend in all_backends:
        selected = {backend: all_backends[backend]}
    else:
        return f"搜索失败：后端 {backend} 未配置。请检查 .env 中的密钥，或改用 auto。"

    # 各后端并发执行，按配置顺序合并结果；单个后端超时或失败不影响整体
    outcomes = await asyncio.gather(*[
        _run_backend(name, func, query) for name, func in selected.items()
    ])

    answers = []
    groups = []
    errors = []
    used = []
    for name, answer, results, error in outcomes:
        if error:
            errors.append(error)
            log(f"[工具] {name} 搜索失败：{error}", "debug")
            continue
        if answer:
            answers.append(answer)
        if results:
            groups.append((name, results))
            used.append(name)

    if not groups:
        message = "搜索失败：所有后端都没有返回结果。"
        if errors:
            message += " 错误：" + "；".join(errors)
        return message

    merged = merge_results(groups)[:MAX_MERGED_RESULTS]
    lines = []
    if answers:
        lines.append("综合回答：" + " ".join(answers))
    lines.append("搜索后端：" + "、".join(used))
    for i, item in enumerate(merged, 1):
        backend_text = "/".join(item["backends"])
        lines.append(
            f"{i}. [{backend_text}] {item['title']}\n"
            f"   {item['url']}\n"
            f"   {item['content']}"
        )
    if errors:
        lines.append("部分后端失败：" + "；".join(errors))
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
    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or "").strip()
        if not src:
            continue
        src = urljoin(url, src)
        if not src.startswith(("http://", "https://")) or src in seen:
            continue
        seen.add(src)
        alt = (img.get("alt") or "图片").strip()[:40]
        links.append(f"- 图片[{alt}]: {src}")
        if len(links) >= MAX_LINKS:
            break

    for a in soup.find_all("a", href=True):
        if len(links) >= MAX_LINKS:
            break
        href = urljoin(url, a["href"].strip())
        if not href.startswith(("http://", "https://")) or href in seen:
            continue
        seen.add(href)
        label = a.get_text(" ", strip=True)[:40] or href
        links.append(f"- {label}: {href}")

    return title, text, links


def fetch_url(url: str):
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or resp.encoding
    return resp


def extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return "PDF 解析不可用：请安装 pypdf。"
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages[:10]]
        text = "\n".join(pages).strip()
        if not text:
            return "PDF 中没有提取到文本。"
        return text[:MAX_PAGE_CHARS] + ("\n...[PDF 内容过长已截断]" if len(text) > MAX_PAGE_CHARS else "")
    except Exception as e:
        return f"PDF 解析失败：{e}"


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

    content_type = resp.headers.get("Content-Type", "").lower()
    if "pdf" in content_type or url.lower().split("?")[0].endswith(".pdf"):
        text = await asyncio.to_thread(extract_pdf_text, resp.content)
        return f"PDF：{resp.url or url}\n\n{text}"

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
        "description": "联网搜索实时信息或公开数据页面，支持 DeepSeek、Tavily、Serper、DuckDuckGo 多个后端，默认自动融合结果。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "backend": {
                    "type": "string",
                    "enum": ["auto", "deepseek", "tavily", "serper", "duckduckgo"],
                    "description": "搜索后端，默认 auto：使用所有可用后端并合并去重",
                },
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
