import argparse
import asyncio
import contextlib
import copy
import hashlib
import html
import io
import json
import os
import re
import sys
import time
from urllib.parse import quote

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

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
BROWSER_MAX_TEXT = 3500
BROWSER_MAX_IMAGES = 20
BROWSER_MAX_LINKS = 30

VISION_TILE_HEIGHT = 1600
VISION_TILE_OVERLAP = 120
VISION_MAX_TILES = 4
VISION_TILE_TIMEOUT = 35
VISION_TOTAL_TIMEOUT = 75.0   # 单次 analyze-image 所有切片合计最多花多久

_PROCESS_START = time.monotonic()
DEFAULT_DEADLINE_SECONDS = 210.0

WEIBO_BATCH = 4
WEIBO_MAX_PAGES = 60
WEIBO_TIME_BUDGET = 75.0
WEIBO_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Referer": "https://m.weibo.cn/",
    "Accept": "application/json, text/plain, */*",
    "X-Requested-With": "XMLHttpRequest",
    "MWeibo-Pwa": "1",
}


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


async def harness_web_search(query, backend="auto"):
    if backend in ("", None):
        backend = "auto"
    return await web_search(query, backend=backend)


def available_search_backends():
    """评测环境实际可用的搜索后端（已去掉 DuckDuckGo）。"""
    return ["auto"] + [name for name in tools_module.available_backends() if name != "duckduckgo"]


def harness_tool_definitions():
    """按实际可用后端裁剪 web-search 的 backend 枚举，避免模型选到不可用的后端。"""
    allowed = available_search_backends()
    defs = []
    for item in TOOL_DEFINITIONS:
        if item["function"]["name"] == "web-search":
            item = copy.deepcopy(item)
            props = item["function"]["parameters"]["properties"]
            props["backend"]["enum"] = allowed
            props["backend"]["description"] = "搜索后端，默认 auto：并发使用所有可用后端并合并去重"
        defs.append(item)
    return defs


def attach_tool_definitions():
    return [
        item for item in harness_tool_definitions()
        if item["function"]["name"] in ("web-search", "web-fetch")
    ]


ATTACH_TOOL_DEFINITIONS = attach_tool_definitions()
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
                "user": {"type": "string", "description": "微博博主昵称或数字 UID"},
                "keyword": {"type": "string", "description": "帖子正文关键词，例如“9月 互动”，会按词语匹配"},
                "max_pages": {"type": "integer", "description": "最多翻多少页，默认 60"},
            },
            "required": ["user", "keyword"],
        },
    },
}

HARNESS_PROMPT = """你是检索问答 Agent，负责回答事实性问题。只依据工具返回的真实内容作答，不编造。

答题要求：
1. 必须给出明确答案；资料不完整时根据已有线索给出最可能的结论，不要以“无法核实”为由拒绝。
2. 只输出答案本身，不附来源链接、不要长篇解释；题目要求简短格式（日期、数字、分类等）时严格按格式输出。
3. 先确认题目所指的对象（平台、频道、人物、条目），不要用同名或相似对象的数据代替。
4. 题目涉及具体日期、月份或年份时，按该时间点作答：搜索时带上时间词，优先当时发布的报道或历史版本，不要用更新后的实时数据代替。
5. 需要核对具体条目（某条最高赞回答、某次更新记录、某个榜单名次等）时，必须打开原始页面或原图，定位到对应条目逐条核对，不能根据名称、简介或最新一条推断。
6. 题目附带 OCR 文字时，优先使用其中的线索。

工具使用：
7. 先用 web-search 查证；需要细读页面用 web-fetch，需要表格用 extract-tables。网页里的图表、榜单截图先用 web-fetch 拿到图片链接，再调用 analyze-image 读取。
8. analyze-image 每题最多调用一次，失败或超时立即改用 web-search；browser-fetch 用于需要 JavaScript 渲染或登录态的页面，每题最多两次，遇到登录/验证墙立即改用 web-search 搜索公开摘要。
9. 微博榜单/互动榜类题目：用 weibo-find-post(user=博主昵称或数字 UID, keyword=月份+关键词) 找帖子和图片链接，再用 analyze-image 读图；找不到 UID 时可用 browser-fetch 打开帖子页找 profile/<uid>。
10. 工具报错、超时或结果为空时，换关键词或换工具重试，不要重复调用同一失败请求。"""


def extract_attachment_urls(prompt):
    """从题目里提取附件图片链接：支持 Markdown 图片，也支持裸的图片 URL。"""
    text = prompt or ""
    urls = re.findall(r"!\[[^\]]*\]\((https?://[^)\s]+)\)", text)
    bare = re.findall(
        r"https?://[^\s)\]>\"']+\.(?:png|jpe?g|gif|webp)(?:\?[^\s)\]>\"']*)?",
        text,
        flags=re.IGNORECASE,
    )
    for url in bare:
        if url not in urls:
            urls.append(url)
    return urls


def download_attachments(prompt):
    """题目里的附件 ticket 几分钟就过期，收到题目时立刻下载到本地。"""
    urls = extract_attachment_urls(prompt)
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


def ocr_text_usable(text, has_chinese_lang=True):
    """判断 OCR 结果是否可信。

    没装 chi_sim 时回退到 eng 识别中文截图，往往只吐出一两个数字/字母，
    这种结果不能当成“OCR 成功”，否则会把乱码塞进提示词并跳过后续兜底。
    """
    compact = re.sub(r"\s+", "", text or "")
    if len(compact) < 6:
        return False
    cjk = len(re.findall(r"[\u4e00-\u9fff]", compact))
    alnum = len(re.findall(r"[A-Za-z0-9]", compact))
    if cjk >= 4:
        return True
    if not has_chinese_lang:
        return len(compact) >= 20 and alnum >= 12
    return alnum >= 6


def ocr_attachments(paths):
    """识别附件图片里的文字；没装 OCR 或识别结果不可信时返回空字符串。"""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    has_chinese = True
    texts = []
    for path in paths:
        try:
            image = Image.open(path)
            if has_chinese:
                try:
                    text = pytesseract.image_to_string(image, lang="eng+chi_sim")
                except Exception as e:
                    if "chi_sim" not in str(e).lower():
                        raise
                    has_chinese = False
                    text = pytesseract.image_to_string(image, lang="eng")
            else:
                text = pytesseract.image_to_string(image, lang="eng")
            text = " ".join(text.split())
            if ocr_text_usable(text, has_chinese):
                texts.append(text)
        except Exception as e:
            print(f"OCR 失败：{e}", file=sys.stderr)
    return "\n".join(texts)


def compose_browser_output(title, url, meta_desc="", field_lines=None, text="",
                           imgs=None, anchors=None, blocked=False):
    """拼装 browser-fetch 的返回文本。

    图片链接和页面链接放在正文前面：正文再长也不会把链接挤到截断线之外，
    模型才能按提示词继续调用 analyze-image 或打开帖子页。
    """
    field_lines = field_lines or []
    imgs = imgs or []
    anchors = anchors or []

    image_lines = []
    seen = set()
    for item in imgs:
        src = (item.get("src") or "").strip()
        if not src.startswith(("http://", "https://")) or src in seen:
            continue
        seen.add(src)
        alt = (item.get("alt") or "图片").strip()[:40]
        image_lines.append(f"- 图片[{alt}]: {src}")
        if len(image_lines) >= BROWSER_MAX_IMAGES:
            break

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
        if len(link_lines) >= BROWSER_MAX_LINKS:
            break

    lines = [f"标题：{title or '(无标题)'}", f"URL：{url}"]
    if meta_desc:
        lines += ["页面描述：" + meta_desc]
    if field_lines:
        lines += ["页面源码字段："] + field_lines
    if blocked:
        lines += ["（页面被登录墙拦截，以上为源码中公开字段）"]
    if image_lines:
        lines += ["", "图片链接："] + image_lines
    if link_lines:
        lines += ["", "页面链接："] + link_lines
    lines += ["", "渲染后正文：", text or "(无正文)"]
    return "\n".join(lines)


def _image_headers(url):
    """下载图片时按站点补 Referer，避免新浪图床等防盗链直接返回 403。"""
    headers = {"User-Agent": BROWSER_UA}
    host = (url or "").lower()
    if "sinaimg.cn" in host or "weibo" in host:
        headers["Referer"] = "https://weibo.com/"
    elif "zhimg.com" in host:
        headers["Referer"] = "https://www.zhihu.com/"
    elif "douyinpic.com" in host or "byteimg.com" in host:
        headers["Referer"] = "https://www.douyin.com/"
    elif "qpic.cn" in host or "weixin" in host:
        headers["Referer"] = "https://mp.weixin.qq.com/"
    return headers


def _looks_like_image(data):
    if not data:
        return False
    if data[:3] == b"\xff\xd8\xff":
        return True
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return True
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    return data[:2] == b"BM"


def _guess_image_ext(content_type, url):
    ctype = (content_type or "").lower()
    if "jpeg" in ctype or "jpg" in ctype:
        return ".jpg"
    if "gif" in ctype:
        return ".gif"
    if "webp" in ctype:
        return ".webp"
    if "png" in ctype:
        return ".png"
    path = (url or "").split("?")[0].lower()
    for ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
        if path.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".png"


def _download_image(url, folder):
    """下载图片到本地，返回文件路径；返回的不是图片（如登录页）时抛异常。"""
    resp = requests.get(url, timeout=20, headers=_image_headers(url))
    resp.raise_for_status()
    data = resp.content
    if not _looks_like_image(data):
        ctype = resp.headers.get("Content-Type", "") or "未知类型"
        raise ValueError(f"返回内容不是图片（{ctype}）")
    ext = _guess_image_ext(resp.headers.get("Content-Type", ""), url)
    path = os.path.join(folder, hashlib.md5(url.encode("utf-8")).hexdigest()[:12] + ext)
    with open(path, "wb") as f:
        f.write(data)
    return path


def prepare_image_tiles(path, max_height=VISION_TILE_HEIGHT, overlap=VISION_TILE_OVERLAP,
                        max_tiles=VISION_MAX_TILES):
    """把图片转成适合视觉模型的 JPEG 切片。

    长榜单图整张发给模型时字太小、容易超时；按高度切片并保留重叠，
    保证每张切片里的文字足够大。图片超高时先等比缩小到 max_tiles 张能覆盖的范围。
    """
    from PIL import Image

    folder = os.path.dirname(path) or "."
    base = os.path.splitext(os.path.basename(path))[0]
    with Image.open(path) as raw:
        img = raw.convert("RGB")
        width, height = img.size
        cover = max_tiles * max_height - (max_tiles - 1) * overlap
        if height > cover:
            scale = cover / float(height)
            img = img.resize((max(1, int(width * scale)), int(cover)), Image.LANCZOS)
            width, height = img.size

        if height <= max_height:
            out_path = os.path.join(folder, base + "_vision.jpg")
            img.save(out_path, "JPEG", quality=88)
            return [out_path]

        starts = [0]
        while starts[-1] + max_height < height and len(starts) < max_tiles:
            nxt = starts[-1] + (max_height - overlap)
            if nxt + max_height >= height:
                nxt = max(0, height - max_height)
                if nxt <= starts[-1]:
                    break
            starts.append(nxt)

        tiles = []
        for i, top in enumerate(starts):
            bottom = min(height, top + max_height)
            tile = img.crop((0, top, width, bottom))
            out_path = os.path.join(folder, f"{base}_tile{i}.jpg")
            tile.save(out_path, "JPEG", quality=88)
            tiles.append(out_path)
        return tiles


def build_vision_prompt(question):
    """根据问题类型补充视觉模型的读取要求，不再对所有图片硬套折线图提示。"""
    question = (question or "").strip()
    prompt = f"请仔细查看这张图片并回答问题：{question}"
    if any(k in question for k in ("折线", "曲线", "趋势", "坐标", "轴")):
        prompt += "。这是图表题：请按整数刻度逐点比较两条曲线的数值高低，逐个列出满足条件的刻度，不要只凭整体趋势估计。"
    elif any(k in question for k in ("榜", "排名", "第一", "昵称", "名单", "表", "第几")):
        prompt += "。这是榜单/表格题：先确认表头和列，再按行逐行读取，找到问题对应的那一行，原样给出其中的文字或数字，不要改写或猜测。"
    prompt += "。只依据图片中可见的内容回答；如果图片里没有相关信息，请直接说明。"
    return prompt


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
                if len(text) > BROWSER_MAX_TEXT:
                    text = text[:BROWSER_MAX_TEXT] + "\n...[正文过长已截断]"
                page_html = await page.content()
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
                for match in re.finditer(rf'"{key}"\s*:\s*"?([^",}}]+)', page_html):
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

            return compose_browser_output(
                title=title,
                url=url,
                meta_desc=meta_desc,
                field_lines=field_lines,
                text=text,
                imgs=imgs,
                anchors=anchors,
                blocked=blocked,
            )
    except Exception as e:
        return f"浏览器抓取失败：{e}"


def _weibo_cookie_dict():
    cookies = {}
    for item in load_cookie_file():
        name = item.get("name")
        if name:
            cookies[name] = item.get("value", "")
    return cookies


def _weibo_warmup(cookies):
    """未登录时先访问一次首页，拿到访客 cookie（SUB 等）再请求接口。"""
    try:
        session = requests.Session()
        session.headers.update(WEIBO_HEADERS)
        session.get("https://m.weibo.cn/", timeout=8)
        for cookie in session.cookies:
            cookies.setdefault(cookie.name, cookie.value)
    except Exception as e:
        print(f"微博预热失败：{e}", file=sys.stderr)


def find_uid_in_search(obj, user):
    """在用户搜索接口返回的 JSON 里递归找昵称完全匹配的用户 UID。"""
    target = str(user or "").strip()
    if not target:
        return None
    if isinstance(obj, dict):
        if str(obj.get("screen_name") or "") == target:
            uid = obj.get("id") or obj.get("idstr")
            if uid:
                return str(uid)
        for value in obj.values():
            found = find_uid_in_search(value, target)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_uid_in_search(value, target)
            if found:
                return found
    return None


def extract_weibo_post(mblog):
    """把接口里的 mblog 转成统一格式，图片同时兼容转发内容和文章封面。"""
    raw_text = mblog.get("text") or ""
    plain = html.unescape(re.sub(r"<[^>]+>", "", raw_text))
    plain = re.sub(r"\s+", " ", plain).strip()

    pics = []

    def add_pics(source):
        if not isinstance(source, dict):
            return
        for pic in source.get("pics") or []:
            if not isinstance(pic, dict):
                continue
            large = pic.get("large") or pic.get("original") or {}
            url = large.get("url") or pic.get("url")
            if url and url not in pics:
                pics.append(url)

    add_pics(mblog)
    add_pics(mblog.get("retweeted_status") or {})
    page_info = mblog.get("page_info") or {}
    if isinstance(page_info, dict):
        page_pic = page_info.get("page_pic")
        url = page_pic.get("url") if isinstance(page_pic, dict) else page_pic
        if url and url not in pics:
            pics.append(url)

    post_id = mblog.get("id")
    return {
        "id": post_id,
        "created_at": mblog.get("created_at"),
        "text": plain[:600],
        "pics": pics,
        "link": f"https://m.weibo.cn/detail/{post_id}" if post_id else "",
    }


def parse_timeline_payload(data):
    """解析一页时间线接口返回，返回 (状态, 帖子列表)。"""
    if not isinstance(data, dict):
        return "not_json", []
    if data.get("ok") == 0:
        msg = str(data.get("msg") or "")
        if any(mark in msg for mark in ("登录", "注册", "验证")):
            return "login_wall", []
        return "empty", []
    cards = ((data.get("data") or {}).get("cards")) or []
    posts = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        mblog = card.get("mblog")
        if isinstance(mblog, dict):
            posts.append(extract_weibo_post(mblog))
    return "ok", posts


_CN_MONTHS = {
    "一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6",
    "七": "7", "八": "8", "九": "9", "十": "10", "十一": "11", "十二": "12",
}


def normalize_month_text(text):
    """把“九月”“09月”统一成“9月”，避免模型和帖子写法不一致导致匹配失败。"""
    def repl(match):
        return _CN_MONTHS.get(match.group(1), match.group(1)) + "月"

    text = re.sub(r"(十[一二]|[一二三四五六七八九十])月", repl, str(text or ""))
    return re.sub(r"(?<!\d)0(\d)月", r"\1月", text)


def keyword_matches(text, keyword):
    """关键词匹配：先精确子串，再按词段拆分。

    例如关键词“9月互动”可以匹配“9月粉丝互动榜”：拆成“9月”“互动”后都出现即可，
    中间允许插入“粉丝”这类修饰词；月份会先统一成阿拉伯数字。
    """
    if not keyword or not str(keyword).strip():
        return True
    text_n = normalize_month_text(re.sub(r"\s+", "", str(text or "")).lower())
    kw_n = normalize_month_text(re.sub(r"\s+", "", str(keyword)).lower())
    if not kw_n:
        return True
    if kw_n in text_n:
        return True
    segments = re.findall(r"\d+月|[a-z0-9]+|[\u4e00-\u9fff]+", kw_n)
    required = [seg for seg in segments if len(seg) >= 2] or segments
    if len(required) <= 1:
        return False
    return all(seg in text_n for seg in required)


def _weibo_get_json(url, cookies, timeout=12):
    resp = requests.get(url, headers=WEIBO_HEADERS, cookies=cookies, timeout=timeout)
    resp.raise_for_status()
    try:
        return resp.json(), None
    except ValueError:
        body = resp.text or ""
        if any(mark in body for mark in ("登录", "注册", "验证", "passport")):
            return None, "login_wall"
        return None, "not_json"


def _weibo_find_uid(user, cookies):
    url = (
        "https://m.weibo.cn/api/container/getIndex?containerid=100103type%3D3%26q%3D"
        + quote(str(user)) + "&page_type=searchall"
    )
    try:
        data, err = _weibo_get_json(url, cookies)
    except Exception:
        return None
    if err or not isinstance(data, dict):
        return None
    return find_uid_in_search(data, user)


def _fetch_timeline_page(uid, page, cookies):
    url = (
        f"https://m.weibo.cn/api/container/getIndex?type=uid&value={uid}"
        f"&containerid=107603{uid}&page={page}"
    )
    try:
        data, err = _weibo_get_json(url, cookies)
    except Exception as e:
        return "error", [], str(e)[:80]
    if err:
        return err, [], ""
    status, posts = parse_timeline_payload(data)
    return status, posts, ""


async def weibo_find_post(user, keyword, max_pages=WEIBO_MAX_PAGES):
    """按博主昵称和关键词翻微博时间线，返回匹配帖子正文和图片链接。

    直接请求 m.weibo.cn 的 JSON 接口（不再每次启动浏览器），按批并发翻页，
    并受总时长预算约束。
    """
    user_text = str(user or "").strip()
    keyword_text = str(keyword or "").strip()
    if not user_text:
        return "微博检索失败：缺少博主昵称。"
    try:
        max_pages = max(1, min(int(max_pages or WEIBO_MAX_PAGES), 100))
    except Exception:
        max_pages = WEIBO_MAX_PAGES
    try:
        budget = float(os.environ.get("HB_WEIBO_SECONDS", WEIBO_TIME_BUDGET))
    except Exception:
        budget = WEIBO_TIME_BUDGET
    deadline = time.monotonic() + max(10.0, budget)

    cookies = _weibo_cookie_dict()
    await asyncio.to_thread(_weibo_warmup, cookies)

    uid = user_text if user_text.isdigit() else await asyncio.to_thread(_weibo_find_uid, user_text, cookies)
    if not uid:
        return f"未找到微博博主：{user_text}（可改用数字 UID，或用 web-search 搜索该博主的帖子）"

    results = []
    status = "ok"
    last_error = ""
    pages_scanned = 0
    page = 1
    while page <= max_pages:
        if time.monotonic() >= deadline:
            status = "timeout"
            break
        batch = list(range(page, min(page + WEIBO_BATCH, max_pages + 1)))
        outcomes = await asyncio.gather(*[
            asyncio.to_thread(_fetch_timeline_page, uid, p, cookies) for p in batch
        ])
        any_ok = False
        batch_errors = []
        for p, (st, posts, err) in zip(batch, outcomes):
            pages_scanned = p
            if st == "ok":
                if not posts:
                    status = "end"
                    break
                any_ok = True
                for post in posts:
                    if keyword_matches(post["text"], keyword_text):
                        results.append(post)
                if results:
                    break
            elif st in ("login_wall", "not_json"):
                status = st
                break
            elif st == "empty":
                status = "end"
                break
            elif st == "error":
                batch_errors.append(err or "请求失败")
        if results or status != "ok":
            break
        if not any_ok:
            if batch_errors:
                status = "error"
                last_error = batch_errors[0]
            else:
                status = "end"
            break
        page = batch[-1] + 1

    if results:
        lines = []
        for item in results[:3]:
            lines.append(f"帖子 {item['id']}（{item['created_at']}）：\n{item['text']}")
            if item["pics"]:
                lines.append("图片链接：\n" + "\n".join(f"- {url}" for url in item["pics"]))
            if item["link"]:
                lines.append(f"帖子链接：{item['link']}")
        return "\n\n".join(lines)

    if status == "login_wall":
        return (
            f"翻到第 {pages_scanned} 页时遇到微博登录/验证墙，未找到包含「{keyword_text}」的帖子；"
            "请改用 web-search 搜索，或确认 HB_WEIBO_COOKIES 登录 cookie 是否有效。"
        )
    if status == "timeout":
        return (
            f"微博时间线检索超时（已翻 {pages_scanned} 页），未找到包含「{keyword_text}」的帖子；"
            "请换更短的关键词（例如只保留月份）或改用 web-search。"
        )
    if status == "error":
        return (
            f"微博时间线抓取失败：{last_error}（已翻 {pages_scanned} 页）。"
            "请改用 web-search 搜索该博主的帖子。"
        )
    return (
        f"翻到第 {pages_scanned} 页，没有找到包含「{keyword_text}」的帖子"
        "（可换更短的关键词重试，例如只保留月份）。"
    )


def _time_budget():
    """单题总时间预算（秒），可用 HB_DEADLINE_SECONDS 覆盖。"""
    try:
        value = float(os.environ.get("HB_DEADLINE_SECONDS", DEFAULT_DEADLINE_SECONDS))
    except Exception:
        value = DEFAULT_DEADLINE_SECONDS
    return max(30.0, value)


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


_ANSWER_PREFIXES = (
    "最终答案：", "最终答案:", "答案是：", "答案是:", "答案如下：", "答案：", "答案:",
    "答：", "答:", "结论：", "结论:", "answer:",
)
_QUOTE_PAIRS = (("“", "”"), ('"', '"'), ("'", "'"), ("「", "」"), ("『", "』"), ("‘", "’"))
_SOURCE_SUFFIX = re.compile(
    r"[（(]\s*(?:来源|参考|链接|资料来源|出处|via)[^）)]*[）)]\s*$", re.IGNORECASE
)
_MATCH_NOISE = re.compile(r"[\s，。,.!！?？:：;；\"'“”‘’「」『』（）()\[\]【】《》<>]")


def normalize_answer(answer):
    """清理模型答案的前后缀、引号和来源标注，方便评测做精确匹配。"""
    original = (answer or "").strip()
    if not original:
        return original

    lines = [ln.strip().strip("*").strip() for ln in original.splitlines() if ln.strip()]
    picked = None
    for line in lines:
        lower = line.lower()
        for prefix in _ANSWER_PREFIXES:
            if lower.startswith(prefix.lower()) and len(line) > len(prefix):
                picked = line[len(prefix):].strip()
                break
        if picked is not None:
            break
    if picked is not None:
        text = picked
    elif lines and len(lines[0]) <= 100:
        text = lines[0]
    else:
        text = original

    text = text.strip().strip("*").strip()
    # “根据搜索结果，答案是：X”这类前缀
    stripped = re.sub(r"^.*?(?:最终答案|答案|答)\s*(?:是|为)?\s*[：:]\s*", "", text, count=1).strip()
    if stripped:
        text = stripped
    for _ in range(4):
        before = text
        text = _SOURCE_SUFFIX.sub("", text).strip()
        text = text.rstrip("。.!！ ").strip()
        for left, right in _QUOTE_PAIRS:
            if len(text) >= 2 and text.startswith(left) and text.endswith(right):
                text = text[len(left):len(text) - len(right)].strip()
        if text == before:
            break
    return text or original


def _norm_for_match(text):
    return _MATCH_NOISE.sub("", text or "").lower()


def answer_is_grounded(answer, tool_texts):
    """答案核心内容是否在工具结果中出现过（宽松匹配，用于触发答案自查）。"""
    core = _norm_for_match(answer)
    if len(core) < 2:
        return True
    blob = _norm_for_match("\n".join(tool_texts or []))
    if not blob:
        return True
    if core in blob:
        return True
    if len(core) > 12:
        for i in range(0, len(core) - 4, 4):
            if core[i:i + 4] in blob:
                return True
    return False


VERIFY_HINT = (
    "（系统提示）请核对上面的工具结果：你刚才的答案是「{answer}」。"
    "如果资料不支持这个答案，请根据资料给出最可能的答案；如果支持，原样返回该答案。只输出答案本身。"
)
VERIFY_MIN_REMAINING = 45.0
VERIFY_MAX_ANSWER_CHARS = 60


async def maybe_verify_answer(answer, messages, llm, deadline=None):
    """短答案在工具结果里找不到依据时，让模型对照资料自查一次；时间不够就跳过。"""
    answer = (answer or "").strip()
    if not answer or len(answer) > VERIFY_MAX_ANSWER_CHARS:
        return answer
    tool_texts = [m.get("content") or "" for m in messages if m.get("role") == "tool"]
    if not tool_texts or answer_is_grounded(answer, tool_texts):
        return answer
    timeout = None
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining < VERIFY_MIN_REMAINING:
            return answer
        timeout = remaining
    check_messages = list(messages) + [
        {"role": "user", "content": VERIFY_HINT.format(answer=answer)}
    ]
    try:
        coro = llm.generate(check_messages, tools=None)
        msg = await asyncio.wait_for(coro, timeout=timeout) if timeout else await coro
        checked = normalize_answer(msg.get("content") or "")
        if checked:
            return checked
    except Exception as e:
        print(f"答案自查失败：{e}", file=sys.stderr)
    return answer


def write_trace(prompt, answer, messages=None):
    """把本轮完整对话（含工具调用、结果）写到 harness_trace.jsonl，方便复盘失败题。"""
    # Runner 在自己的临时目录启动 Agent，脚本会通过 HB_WORKDIR 把目录传进来
    workdir = os.environ.get("HB_WORKDIR") or os.getcwd()
    trace_path = os.path.abspath(os.path.join(workdir, "harness_trace.jsonl"))
    now = int(time.time() * 1000)

    records = []
    tool_names = {}
    for msg in (messages or []):
        role = msg.get("role")
        content = msg.get("content") or ""
        record = {"role": role, "content": content}
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                tool_names[tc.get("id")] = fn.get("name")
                calls.append({
                    "id": tc.get("id"),
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments"),
                })
            record["tool_calls"] = calls
        if role == "tool":
            call_id = msg.get("tool_call_id")
            record["tool_call_id"] = call_id
            record["name"] = tool_names.get(call_id, "")
            if len(content) > 4000:
                record["content"] = content[:4000] + "\n...[trace 截断]"
        records.append(record)

    if not records:
        records = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    else:
        # 第一条 user 消息用原始题目（run_prompt 里可能拼了 OCR 文本）
        if records[0].get("role") == "user":
            records[0]["content"] = prompt
        if records[-1].get("role") != "assistant" or records[-1].get("content") != answer:
            records.append({"role": "assistant", "content": answer})

    for seq, record in enumerate(records):
        record["seq"] = seq
        record["turn"] = 1
        record["time"] = now + seq
    with open(trace_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return trace_path


async def main():
    global _VISION_FAILED, _BROWSER_CALLS
    args = parse_args()
    set_log_level("off")
    # 每个进程只跑一题；同进程复用时要清掉上一题留下的熔断和计数
    _VISION_FAILED = False
    _BROWSER_CALLS = 0
    # 时间预算从进程启动算起（包含附件下载、OCR、模型思考、工具调用）
    deadline = _PROCESS_START + _time_budget()

    # 平台会提供临时模型地址和凭据，不能再用项目自己的 key
    model = os.getenv("HB_MODEL", "default")
    if not tools_module._key_ready(tools_module.DEEPSEEK_API_KEY) and args.key:
        # 评测机没有 .env 时，搜索复用 runner 传入的凭据，避免 web-search 整体不可用
        tools_module.DEEPSEEK_API_KEY = args.key
        tools_module.DEEPSEEK_BASE_URL = args.baseurl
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
        folder = os.environ.get("HB_ATTACH_DIR", "/tmp/harness_attachments")
        os.makedirs(folder, exist_ok=True)

        # 下载失败只影响这一张图（换链接还能重试），不能触发视觉熔断
        try:
            path = await asyncio.to_thread(_download_image, url, folder)
        except Exception as e:
            return f"图片下载失败：{e}。请换一个图片链接再试，或改用 web-search。"

        try:
            ocr_text = await asyncio.to_thread(ocr_attachments, [path])
        except Exception:
            ocr_text = ""

        vision_parts = []
        vision_error = ""
        try:
            tiles = await asyncio.to_thread(prepare_image_tiles, path)
        except Exception as e:
            print(f"图片切片失败：{e}", file=sys.stderr)
            tiles = [path]

        prompt = build_vision_prompt(question)
        vision_deadline = min(deadline, time.monotonic() + VISION_TOTAL_TIMEOUT)
        for index, tile in enumerate(tiles, 1):
            remaining = vision_deadline - time.monotonic()
            if remaining <= 5:
                vision_error = vision_error or "剩余时间不足，未读取全部切片"
                break
            try:
                vision_text = await asyncio.wait_for(
                    llm.describe_image(tile, prompt),
                    timeout=min(VISION_TILE_TIMEOUT, remaining),
                )
            except Exception as e:
                # 只有模型本身失败/超时才熔断，避免一题里反复超时
                _VISION_FAILED = True
                vision_error = f"{type(e).__name__}: {str(e)[:120]}"
                print(f"图片理解失败：{e}", file=sys.stderr)
                break
            if vision_text:
                if len(tiles) > 1:
                    vision_parts.append(f"[第 {index}/{len(tiles)} 张切片]\n{vision_text}")
                else:
                    vision_parts.append(vision_text)

        parts = []
        if ocr_text:
            parts.append("OCR识别文字：" + ocr_text)
        if vision_parts:
            parts.append("视觉分析：" + "\n\n".join(vision_parts))
            if vision_error:
                parts.append(f"（后续切片视觉分析失败：{vision_error}）")
        elif vision_error:
            parts.append(f"（视觉分析失败：{vision_error}）")
        return "\n".join(parts) or "图片分析没有返回结果。"

    saved = download_attachments(args.text)
    if saved:
        print("附件已保存：" + "、".join(saved), file=sys.stderr)
        ocr_text = ocr_attachments(saved)
        if ocr_text:
            run_prompt = args.text + "\n\n附件 OCR 文字：\n" + ocr_text
            tool_defs = attach_tool_definitions()
            tools_map = dict(ATTACH_TOOL_MAP)
            max_step = 5
        else:
            run_prompt = (
                args.text
                + "\n\n（附件是图片，OCR 未识别出可用文字；请用 web-search 或 web-fetch 根据题目线索查证后再回答，不要凭空猜测。）"
            )
            tool_defs = attach_tool_definitions()
            tools_map = dict(ATTACH_TOOL_MAP)
            max_step = 4
    else:
        run_prompt = args.text
        tool_defs = harness_tool_definitions() + [
            ANALYZE_IMAGE_DEFINITION,
            BROWSER_FETCH_DEFINITION,
            WEIBO_FIND_POST_DEFINITION,
        ]
        tools_map = dict(tool_map)
        tools_map["analyze-image"] = analyze_image
        tools_map["browser-fetch"] = browser_fetch
        tools_map["weibo-find-post"] = weibo_find_post
        max_step = 8

    messages = []
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        answer = await run_agent(
            run_prompt, messages, llm, tool_defs, tools_map,
            max_step=max_step, deadline=deadline,
        )

    if not answer:
        print(captured.getvalue().strip() or "Agent 没有生成答案。", file=sys.stderr)
        return 1

    answer = normalize_answer(answer)
    answer = await maybe_verify_answer(answer, messages, llm, deadline=deadline)
    write_answer_log(args.text, answer)
    trace_path = write_trace(args.text, answer, messages)
    result = {"answer": answer, "outputs": [], "trace": trace_path}

    print("<hb_result>")
    print(json.dumps(result, ensure_ascii=False))
    print("</hb_result>")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
