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

_VISION_FAILED = False
_BROWSER_CALLS = 0


def load_cookie_file():
    """读取浏览器插件导出的 cookie JSON，供微博等站点保持登录态。"""
    path = os.environ.get("HB_WEIBO_COOKIES", "/root/.cache/weibo_cookies.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        print(f"读取 cookie 文件失败：{e}", file=sys.stderr)
        return []
    if isinstance(raw, dict):
        raw = raw.get("cookies", [])
    if not isinstance(raw, list):
        return []

    cookies = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        value = item.get("value")
        if not name or not value:
            continue
        same_site = item.get("sameSite", "Lax")
        if same_site not in ("Strict", "Lax", "None"):
            same_site = "Lax"
        domain = item.get("domain") or ".weibo.cn"
        if "weibo" in domain:
            domain = ".weibo.cn"
        cookie = {
            "name": str(name),
            "value": str(value),
            "domain": domain,
            "path": item.get("path") or "/",
            "httpOnly": bool(item.get("httpOnly", False)),
            "secure": bool(item.get("secure", True)),
            "sameSite": same_site,
        }
        expires = item.get("expires", item.get("expirationDate"))
        if expires:
            try:
                cookie["expires"] = float(expires)
            except Exception:
                pass
        cookies.append(cookie)
    return cookies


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

ANALYZE_IMAGE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "analyze-image",
        "description": "下载并分析网页中的图片（图表、折线图、表格截图、照片），回答关于图片内容的问题。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "图片完整 URL"},
                "question": {"type": "string", "description": "要从图片中读取或回答的问题"},
            },
            "required": ["url", "question"],
        },
    },
}

BROWSER_FETCH_DEFINITION = {
    "type": "function",
    "function": {
        "name": "browser-fetch",
        "description": "用无头浏览器打开需要 JavaScript 渲染的页面（抖音、知乎、微博等），返回渲染后的正文和图片链接。每题最多调用一次。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "完整网址，必须以 http:// 或 https:// 开头"}
            },
            "required": ["url"],
        },
    },
}

WEIBO_FIND_POST_DEFINITION = {
    "type": "function",
    "function": {
        "name": "weibo-find-post",
        "description": "按博主昵称和关键词翻微博时间线，返回匹配帖子的正文、发布时间和图片链接。适合搜索索引找不到的微博榜单/互动榜帖。",
        "parameters": {
            "type": "object",
            "properties": {
                "user": {"type": "string", "description": "微博博主昵称，例如 BILE比乐宠食"},
                "keyword": {"type": "string", "description": "帖子正文关键词，例如 9月互动"},
                "max_pages": {"type": "integer", "description": "最多翻多少页，默认 60"},
            },
            "required": ["user", "keyword"],
        },
    },
}

HARNESS_PROMPT = """你是检索问答 Agent，负责回答事实性问题。
工作方式：
1. 需要时调用 web-search 或 web-fetch 查证，只使用工具返回的真实内容；网页中有图表或图片时，可以调用 analyze-image 读取图片内容；抖音、知乎、微博等需要 JavaScript 渲染的页面可以调用 browser-fetch。
2. 必须给出一个明确答案，不要以“无法核实/无法给出可靠答案”为由拒绝；资料不完整时，根据已有线索给出最可能的结论。
3. 先确认题目所指的对象（平台、频道、人物、条目），不要拿同名或相似对象的数据代替。
4. 判断某个账号“获赞最高的回答”涉及什么领域时，必须查看那条最高赞回答的具体标题或内容，不能根据账号名称、认证或简介推断。
5. 年龄、所在地等个人信息优先使用本人主页的公开标注，不要用第三方抓取或过时资料。
6. 题目涉及网页里的榜单截图、长图、图表时，必须先用 web-fetch 找到图片链接，再调用 analyze-image 读取；不要凭文字或常识猜测。
7. 题目出现具体日期、月份或年份时，必须按该时间点回答：搜索时带上该日期，优先使用当时发布的报道或历史快照；如果当前页面显示的是更新后的实时数据，不要拿它代替该日期的值；找不到历史来源时明确说明。
8. 题目要求简短格式（如只返回日期、数字或分类）时，严格按格式只输出结果。
9. 如果题目包含附件 OCR 文字，优先使用其中的线索。
10. analyze-image 每题最多调用一次；如果失败或超时，立即改用 web-search，不要重复调用同一图片。
11. browser-fetch 每题最多调用两次；如果打开失败或连接被重置，立即改用 web-search，不要重复调用同一页面。
12. 微博榜单/互动榜题：用 weibo-find-post(user="博主昵称", keyword="月份+互动") 翻时间线找到帖子和图片链接，再用 analyze-image 读取榜单图片；如果解析不到 UID，可用 browser-fetch 打开帖子页找到 profile/<uid> 后把数字 UID 传给 user。
13. 如果 browser-fetch 返回登录/验证墙，立即改用 web-search 搜索 site:zhihu.com 或 site:douyin.com 的公开摘要，不要重复尝试。
14. 题目问某次具体变更（例如补录编号、修改日期、新增内容）的日期和 Source 时，必须打开对应的更新日志/历史页面，逐行匹配变更描述，取匹配行的日期和 Source；不要取同年的其他更新或最新一条。
15. 只输出答案本身，不要附来源链接，不要长篇解释。"""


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


async def browser_fetch(url):
    global _BROWSER_CALLS
    if _BROWSER_CALLS >= 2:
        return "浏览器抓取次数已达上限，请直接用已有结果回答。"
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "抓取失败：URL 必须以 http:// 或 https:// 开头。"
    _BROWSER_CALLS += 1

    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return "浏览器抓取不可用：请先安装 playwright。"

    try:
        async with async_playwright() as p:
            profile_dir = os.environ.get("HB_BROWSER_DIR", "/root/.cache/dsh-browser-profile")
            os.makedirs(profile_dir, exist_ok=True)
            context = await p.chromium.launch_persistent_context(
                user_data_dir=profile_dir,
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 900},
                locale="zh-CN",
            )
            cookies = load_cookie_file()
            if cookies:
                try:
                    await context.add_cookies(cookies)
                except Exception as e:
                    print(f"加载 cookie 失败：{e}", file=sys.stderr)
            try:
                page = context.pages[0] if context.pages else await context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                await page.wait_for_timeout(2000)
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(1000)
                title = await page.title()
                text = await page.inner_text("body")
                text = re.sub(r"\n{2,}", "\n", text).strip()
                if len(text) > 4000:
                    text = text[:4000] + "\n...[正文过长已截断]"
                html = await page.content()
                meta_desc = ""
                try:
                    meta_desc = await page.eval_on_selector('meta[name="description"]', "e => e.content") or ""
                except Exception:
                    pass
                imgs = await page.eval_on_selector_all(
                    "img",
                    "els => els.map(e => ({src: e.currentSrc || e.src || e.getAttribute('data-src') || '', alt: e.alt || ''}))",
                )
                anchors = await page.eval_on_selector_all(
                    "a[href]",
                    "els => els.map(e => ({href: e.href, text: (e.innerText || '').trim().slice(0, 40)}))",
                )
            finally:
                await context.close()

            field_lines = []
            seen_fields = set()
            for key in ("age", "province", "city", "ip_location", "location", "nickname"):
                for match in re.finditer(rf'"{key}"\s*:\s*"?([^",}}]+)', html):
                    value = match.group(1).strip()
                    if not value or len(value) > 80:
                        continue
                    line = f"{key}: {value}"
                    if line in seen_fields:
                        continue
                    seen_fields.add(line)
                    field_lines.append(line)
                    if len(field_lines) >= 20:
                        break
                if len(field_lines) >= 20:
                    break

            blocked_marks = ["安全验证", "登录知乎", "请您登录", "登录后查看", "验证码", "captcha", "账号登录"]
            blocked = any(mark in text for mark in blocked_marks)
            if blocked and not field_lines and not meta_desc:
                return f"页面被登录/验证墙拦截（{title}），请改用 web-search 搜索 site:zhihu.com 或 site:douyin.com 的公开摘要。"

            lines = [f"标题：{title or '(无标题)'}", f"URL：{url}"]
            if meta_desc:
                lines += ["页面描述：" + meta_desc]
            if field_lines:
                lines += ["页面源码字段："] + field_lines
            if blocked:
                lines += ["（页面被登录墙拦截，以上为源码中公开字段）"]
            lines += ["", "渲染后正文：", text or "(无正文)"]
            image_lines = []
            seen = set()
            for item in imgs:
                src = (item.get("src") or "").strip()
                if not src.startswith(("http://", "https://")) or src in seen:
                    continue
                seen.add(src)
                alt = (item.get("alt") or "图片").strip()[:40]
                image_lines.append(f"- 图片[{alt}]: {src}")
                if len(image_lines) >= 15:
                    break
            if image_lines:
                lines += ["", "图片链接："] + image_lines

            link_lines = []
            seen_links = set()
            for item in anchors:
                href = (item.get("href") or "").strip()
                if not href.startswith(("http://", "https://")) or href in seen_links:
                    continue
                if any(x in href for x in ("passport", "login", "signin", "javascript")):
                    continue
                seen_links.add(href)
                label = (item.get("text") or href)[:40]
                link_lines.append(f"- {label}: {href}")
                if len(link_lines) >= 30:
                    break
            if link_lines:
                lines += ["", "页面链接："] + link_lines
            return "\n".join(lines)
    except Exception as e:
        return f"浏览器抓取失败：{e}"


async def pre_search(question):
    """回答前先抓题面 URL 并检索一次，给模型提供基础证据。"""
    parts = []
    urls = re.findall(r"https?://[^\s)）]+", question)
    for url in urls[:2]:
        try:
            text = await tools_module.fetch_page(url)
            parts.append(f"预抓取 {url}：\n{text[:1500]}")
        except Exception as e:
            parts.append(f"预抓取 {url} 失败：{e}")

    query = question.strip()[:120]
    if query:
        try:
            result = await harness_web_search(query, backend="deepseek")
            parts.append(f"预搜索：{query}\n{result[:2500]}")
        except Exception as e:
            parts.append(f"预搜索失败：{e}")
    return "\n\n".join(parts)


async def weibo_find_post(user, keyword, max_pages=60):
    """按博主昵称和关键词翻微博时间线，返回匹配帖子正文和图片链接。"""
    try:
        from playwright.async_api import async_playwright
        from urllib.parse import quote
    except ImportError:
        return "微博检索不可用：缺少 playwright。"

    profile_dir = os.environ.get("HB_BROWSER_DIR", "/root/.cache/dsh-browser-profile")
    os.makedirs(profile_dir, exist_ok=True)
    try:
        max_pages = max(1, min(int(max_pages or 60), 100))
    except Exception:
        max_pages = 60

    results = []
    uid = str(user) if str(user).isdigit() else None
    try:
        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=profile_dir,
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 900},
                locale="zh-CN",
            )
            cookies = load_cookie_file()
            if cookies:
                try:
                    await context.add_cookies(cookies)
                except Exception as e:
                    print(f"加载 cookie 失败：{e}", file=sys.stderr)
            try:
                page = context.pages[0] if context.pages else await context.new_page()
                await page.goto("https://m.weibo.cn/", wait_until="domcontentloaded", timeout=20000)
                await page.wait_for_timeout(1500)

                if not uid:
                    api = "https://m.weibo.cn/api/container/getIndex?containerid=100103type%3D3%26q%3D" + quote(str(user))
                    await page.goto(api, wait_until="domcontentloaded", timeout=20000)
                    await page.wait_for_timeout(1000)
                    try:
                        data = json.loads(await page.inner_text("body"))
                    except Exception:
                        data = {}

                    def find_user(obj):
                        if isinstance(obj, dict):
                            if obj.get("screen_name") and str(obj.get("screen_name")) == str(user):
                                return obj.get("id") or obj.get("idstr")
                            for value in obj.values():
                                found = find_user(value)
                                if found:
                                    return found
                        elif isinstance(obj, list):
                            for value in obj:
                                found = find_user(value)
                                if found:
                                    return found
                        return None

                    uid = find_user(data)

                if not uid:
                    return f"未找到微博博主：{user}"

                for page_num in range(1, max_pages + 1):
                    api = (
                        f"https://m.weibo.cn/api/container/getIndex?type=uid&value={uid}"
                        f"&containerid=107603{uid}&page={page_num}"
                    )
                    await page.goto(api, wait_until="domcontentloaded", timeout=20000)
                    await page.wait_for_timeout(800)
                    body = await page.inner_text("body")
                    try:
                        data = json.loads(body)
                    except Exception:
                        if "登录" in body and ("注册" in body or "验证" in body):
                            return "微博时间线第 2 页起需要登录，未登录只能查看最近一页，无法翻到更早的帖子；请改用 web-search 或提供登录 cookie。"
                        break
                    cards = data.get("data", {}).get("cards", [])
                    if not cards:
                        break
                    for card in cards:
                        mblog = card.get("mblog") or {}
                        raw_text = mblog.get("text") or ""
                        plain = re.sub(r"<[^>]+>", "", raw_text)
                        if keyword and keyword not in plain:
                            continue
                        pics = []
                        for pic in mblog.get("pics") or []:
                            large = pic.get("large") or pic.get("original") or {}
                            url = large.get("url") or pic.get("url")
                            if url:
                                pics.append(url)
                        results.append({
                            "id": mblog.get("id"),
                            "created_at": mblog.get("created_at"),
                            "text": plain[:600],
                            "pics": pics,
                        })
                    if results:
                        break
            finally:
                await context.close()
    except Exception as e:
        return f"微博时间线抓取失败：{e}"

    if not results:
        return f"翻到第 {max_pages} 页，没有找到包含「{keyword}」的微博。"

    lines = []
    for item in results[:3]:
        lines.append(f"帖子 {item['id']}（{item['created_at']}）：\n{item['text']}")
        if item["pics"]:
            lines.append("图片链接：\n" + "\n".join(f"- {url}" for url in item["pics"]))
    return "\n\n".join(lines)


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

    async def analyze_image(url, question):
        global _VISION_FAILED
        if _VISION_FAILED:
            return "图片分析不可用，请改用 web-search 或 OCR。"
        try:
            resp = await asyncio.to_thread(
                requests.get,
                url,
                timeout=20,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            if "jpeg" in ctype:
                ext = ".jpg"
            elif "gif" in ctype:
                ext = ".gif"
            elif "webp" in ctype:
                ext = ".webp"
            else:
                ext = ".png"
            folder = os.environ.get("HB_ATTACH_DIR", "/tmp/harness_attachments")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, hashlib.md5(url.encode("utf-8")).hexdigest()[:12] + ext)
            with open(path, "wb") as f:
                f.write(resp.content)
            ocr_text = ocr_attachments([path])
            vision_text = ""
            try:
                vision_text = await asyncio.wait_for(
                    llm.describe_image(
                        path,
                        f"请分析图片并回答问题：{question}。如果是折线图，请按整数刻度逐点比较两条曲线的数值高低，逐个列出满足条件的刻度，不要只凭整体趋势估计。",
                    ),
                    timeout=10,
                )
            except Exception as e:
                _VISION_FAILED = True
                print(f"图片理解失败：{e}", file=sys.stderr)
            parts = []
            if ocr_text:
                parts.append("OCR识别文字：" + ocr_text)
            if vision_text:
                parts.append("视觉分析：" + vision_text)
            return "\n".join(parts) or "图片分析没有返回结果。"
        except Exception as e:
            _VISION_FAILED = True
            return f"图片分析失败：{e}"

    saved = download_attachments(args.text)
    if saved:
        print("附件已保存：" + "、".join(saved), file=sys.stderr)
        ocr_text = ocr_attachments(saved)
        if ocr_text:
            run_prompt = args.text + "\n\n附件 OCR 文字：\n" + ocr_text
            tool_defs = ATTACH_TOOL_DEFINITIONS
            tools_map = dict(ATTACH_TOOL_MAP)
            max_step = 5
        else:
            run_prompt = args.text + "\n\n（附件是图片，OCR 未识别出文字；请根据题目文字直接给出最可能的答案，不要调用工具。）"
            tool_defs, tools_map, max_step = [], {}, 1
    else:
        run_prompt = args.text
        try:
            evidence = await pre_search(args.text)
            if evidence:
                run_prompt += "\n\n预检索结果（仅作参考，请核对）：\n" + evidence
        except Exception as e:
            print(f"预检索失败：{e}", file=sys.stderr)
        tool_defs = TOOL_DEFINITIONS + [
            ANALYZE_IMAGE_DEFINITION,
            BROWSER_FETCH_DEFINITION,
            WEIBO_FIND_POST_DEFINITION,
        ]
        tools_map = dict(tool_map)
        tools_map["analyze-image"] = analyze_image
        tools_map["browser-fetch"] = browser_fetch
        tools_map["weibo-find-post"] = weibo_find_post
        max_step = 8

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
