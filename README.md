# dsh · 数据爬虫与清洗 Agent

一个基于 DeepSeek 函数调用（Function Calling）的命令行 Agent。你用自然语言提出数据需求，Agent 会自动选择工具，完成网页搜索、网页抓取、表格提取、数据质量分析和数据清洗。

项目基于课程 `dsh-core-demo` 脚手架扩展，重点实现了 `web-fetch`、`extract-tables`、`profile-data`、`clean-data` 等数据工具，以及完整的命令行 Agent 循环。

同一套 Agent 循环也被复用为 **WebSearch Bench 评测适配器**（`src/harness_agent.py`），支持联网检索、动态页面抓取、图片/榜单读取、微博时间线检索、时间预算与并发工具调用。

## 功能

- 联网搜索公开数据页面，支持 DeepSeek、Tavily、Serper、DuckDuckGo 多个后端融合
- 抓取网页标题、正文和页面链接
- 提取网页 HTML 表格并保存为 CSV
- 分析数据质量：行列数、重复行、缺失值、字段类型、前 5 行
- 清洗数据：表头残留、空行空列、重复行、首尾空格、单位转换、缺失值填充、列重命名
- 多轮对话，自动执行工具并汇总结果
- 过程日志开关、中文错误提示、数据目录访问限制

## 工具列表

| 工具名 | 作用 | 输出 |
|---|---|---|
| `web-search` | 多后端融合搜索公开信息或数据页面 | 最多 5 条去重结果和摘要 |
| `web-fetch` | 抓取网页标题、正文和链接 | 页面文本预览 |
| `extract-tables` | 提取网页中的 HTML 表格 | CSV 保存到 `data/raw/` |
| `profile-data` | 查看数据质量 | 行列数、重复行、缺失值、字段类型、前 5 行 |
| `clean-data` | 清洗数据文件 | CSV 保存到 `data/cleaned/` |

### 多后端搜索融合

`web-search` 默认使用 `backend="auto"`，会同时请求所有已配置的后端：

| 后端 | 是否需要额外密钥 |
|---|---|
| DeepSeek Search | 复用 `DEEPSEEK_API_KEY`，无需额外申请 |
| Tavily | 需要 `TAVILY_API_KEY` |
| Serper | 需要 `SERPER_API_KEY` |
| DuckDuckGo | 不需要密钥，但部分网络环境可能超时 |

融合逻辑在 `src/tools.py`：

- `available_backends()`：根据 `.env` 中配置的密钥决定启用哪些后端
- `merge_results()`：按 URL 去重合并，保留第一次出现的顺序，并记录每条结果来自哪些后端
- 单个后端失败不会影响整体搜索，最后会提示“部分后端失败”
- 也可以手动指定后端，例如 `backend="deepseek"` 或 `backend="tavily"`


`clean-data` 支持的主要参数：

| 参数 | 说明 |
|---|---|
| `file_path` | 要清洗的文件，必须在 `data/` 目录下 |
| `output_name` | 输出文件名，默认在原文件名后加 `_cleaned` |
| `fill_missing` | 是否填充缺失值，默认 `true` |
| `drop_first_rows` | 跳过前 N 行，适合网页表头被拆成多行的情况 |
| `strip_units` | 转数值前去掉 `°C`、`℃`、`%` 等单位，默认 `true` |
| `rename_columns` | 重命名列，例如 `{"氣溫": "最低氣溫", "氣溫.1": "最高氣溫"}` |

## 评测 Agent（harness）

`src/harness_agent.py` 是单题单进程的评测入口，由 Runner 以命令行方式调用：

```powershell
.venv\Scripts\python.exe -m src.harness_agent --baseurl <模型地址> --key <临时密钥> prompt "题目文本"
```

输出为 `<hb_result>{...json...}</hb_result>`，同时把本轮对话写入 `harness_trace.jsonl`（可用 `HB_WORKDIR` 指定目录）。

评测版在课程工具之外增加了 3 个工具：

| 工具名 | 作用 |
|---|---|
| `analyze-image` | 下载网页图片（自动补 Referer、校验图片内容、长图切片）并做 OCR + 视觉分析 |
| `browser-fetch` | 用 Playwright 打开需要 JavaScript 渲染的页面，返回正文、图片链接和页面链接 |
| `weibo-find-post` | 直连 `m.weibo.cn` JSON 接口翻博主时间线，按关键词匹配帖子并返回图片链接 |

评测版行为要点：

- **时间预算**：从进程启动计时，默认 210 秒（`HB_DEADLINE_SECONDS` 可调）。剩余不足 25 秒时停止调用工具、强制汇总；模型调用和每个工具调用都受截止时间约束。
- **工具并发与缓存**：一轮里的非浏览器工具并发执行，`browser-fetch` 串行；同参数调用只执行一次，跨轮复用缓存结果。
- **工具结果上限 12000 字**：`browser-fetch` 把图片/页面链接放在正文之前，避免长页面把链接截掉。
- **模型容错**：临时错误自动重试；仍失败时先不带工具再问一次，再退回到从工具结果提取答案。
- **答案后处理**：去掉“答案：”前缀、成对引号、来源尾巴；短答案在工具结果里找不到依据且时间充足时，让模型对照资料自查一次。
- **搜索后端**：`web-search` 并发调用所有已配置后端（单个后端 12 秒超时）；`backend` 枚举按实际可用后端裁剪，不暴露已禁用的 DuckDuckGo。
- **微博 cookie**：把浏览器插件导出的 cookie JSON 放到 `HB_WEIBO_COOKIES`（默认 `/root/.cache/weibo_cookies.json`）以读取第 2 页及之后的帖子。

常用环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HB_MODEL` | `default` | 评测模型名 |
| `HB_DEADLINE_SECONDS` | `210` | 单题总时间预算（秒） |
| `HB_WEIBO_SECONDS` | `75` | 微博时间线检索预算（秒） |
| `HB_WEIBO_COOKIES` | `/root/.cache/weibo_cookies.json` | 微博登录 cookie 文件 |
| `HB_BROWSER_DIR` | `/root/.cache/dsh-browser-profile` | 浏览器持久化 profile 目录 |
| `HB_ATTACH_DIR` | `/tmp/harness_attachments` | 附件与图片缓存目录 |
| `HB_WORKDIR` | 当前目录 | `harness_trace.jsonl` 输出目录 |
| `HB_LOG_PATH` | `/tmp/harness_answers.jsonl` | 题目与答案日志 |

## 项目结构

```text
dsh-core-demo/
├─ src/
│  ├─ tui.py            # 命令行聊天入口
│  ├─ agent.py          # Agent 主循环（重试、超时、并发、缓存）
│  ├─ agent_once.py     # 单轮非交互入口
│  ├─ harness_agent.py  # 评测适配器（搜索/浏览器/图片/微博工具与答案后处理）
│  ├─ llm.py            # DeepSeek 调用与错误处理
│  ├─ tools.py          # web-search / web-fetch / extract-tables
│  ├─ data_tools.py     # profile-data / clean-data
│  ├─ config.py         # 环境变量和目录配置
│  ├─ log.py            # 过程日志
│  └─ core/             # dsh 会话与事件基础模块
├─ data/
│  ├─ sample/           # 示例脏数据（会提交）
│  ├─ raw/              # 抓取结果（不上传）
│  └─ cleaned/          # 清洗结果（不上传）
├─ test_session.py      # 课程版回归测试
├─ test_harness.py      # 评测适配器回归测试
├─ requirements.txt
├─ .env.example
└─ .gitignore
```

## 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果 PowerShell 不允许激活虚拟环境，也可以直接使用虚拟环境里的 Python：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 配置密钥

复制示例配置：

```powershell
copy .env.example .env
```

然后编辑 `.env`，填入自己的密钥：

```dotenv
DEEPSEEK_API_KEY=sk-你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 可选：多一个搜索来源
TAVILY_API_KEY=tvly-你的密钥

# 可选：Serper 搜索后端
SERPER_API_KEY=你的密钥

# debug / info / off
DSH_LOG=info
```

DeepSeek 搜索后端会自动复用 `DEEPSEEK_API_KEY`，所以只填这一个密钥也能搜索；再加上 Tavily 或 Serper 就能演示多后端融合。

`.env` 已被 `.gitignore` 忽略，不要提交到 GitHub。

### 3. 启动命令行聊天

```powershell
python -m src.tui
```

或者直接使用虚拟环境：

```powershell
.venv\Scripts\python.exe -m src.tui
```

不打印过程日志：

```powershell
python -m src.tui --no-log
```

## 使用示例

```text
搜索 广州 天气 公开数据页面
分析 data/sample/dirty_movies.csv 的数据质量
清洗 data/sample/dirty_movies.csv
抓取 https://example.com 的表格并保存
清洗 data/raw/xxx.csv，前两行是表头残留，温度列带 °C，并把列名改成最低氣溫和最高氣溫
```

命令行内常用命令：

| 命令 | 作用 |
|---|---|
| `/help` | 查看帮助和示例 |
| `/files` | 查看 `data/` 下的文件 |
| `/log` | 开启或关闭过程日志 |
| `/clear` | 清空对话上下文 |
| `exit` / `quit` | 退出程序 |

## Agent 工作流程

```text
用户输入
  -> 发送给 DeepSeek
  -> 模型返回 tool_calls
  -> 程序执行工具，把结果写回上下文
  -> 模型继续判断，直到不再调用工具
  -> 输出中文答案
```

实现要点：

- 一轮可以执行多个工具调用
- 工具执行完自动再问一次模型，不会停在“只调用不总结”
- 最多 8 步，超过后强制模型停止调用工具，直接汇总
- 上下文最多保留 30 条消息，只从 user 消息处截断，避免拆散工具调用链
- 单条工具结果最多 4000 字，防止上下文膨胀
- 同时支持同步函数和 async 工具
- 工具参数错误、未知工具、网络异常都会转成中文提示交还给模型

## 数据目录与安全

- `data/sample/`：示例数据，会提交到仓库
- `data/raw/`：抓取结果，不会提交
- `data/cleaned/`：清洗结果，不会提交
- `sessions/`：运行时会话记录，不会提交
- `.env`：密钥配置，不会提交
- 文件工具只能访问项目 `data/` 目录，读取 `.env` 等文件会被拒绝
- 网页抓取只处理公开页面

## 测试

运行课程版回归测试（16 项）：

```powershell
.venv\Scripts\python.exe test_session.py
```

运行评测适配器测试（30 项，不联网、不启动浏览器）：

```powershell
.venv\Scripts\python.exe test_harness.py
```

`test_harness.py` 覆盖：工具结果长度与链接前置、图片 Referer/魔数校验/长图切片/视觉提示词、微博关键词匹配与帖子解析、并发翻页与登录墙、模型重试与兜底、工具并发/串行/缓存/超时、时间预算强制汇总、多后端搜索并发与超时、OCR 可信度过滤、答案后处理与依据自查、trace 记录。

`test_session.py` 覆盖：

- Session 事件与会话
- 上下文裁剪
- `profile-data` 数据质量分析
- `clean-data` 基础清洗
- 表头残留、单位转换、列重命名
- 文件路径限制
- 网页正文解析
- HTML 表格解析
- 多后端搜索结果合并去重
- 多后端失败时自动回退
- 中文占位符密钥自动忽略
- 工具调用后自动汇总
- 最大步数强制汇总
- 非法工具参数
- 同步工具调用
- 未知工具与多轮对话

## 示例数据清洗效果

`data/sample/dirty_movies.csv` 包含常见脏数据：空行、重复行、缺失值、带千分位逗号的数字。

执行：

```text
清洗 data/sample/dirty_movies.csv
```

结果：

- 11 行 -> 8 行
- 删除重复行 2 行
- 删除空行 1 行
- `"455,000"` 这类文本转成数值
- 缺失评分用中位数 7.4 填充
- 缺失电影名填为“未知”
- 输出到 `data/cleaned/dirty_movies_cleaned.csv`

## 当前限制

- 课程版 `web-fetch` 只能抓取静态 HTML；JavaScript 动态渲染的页面需要评测版的 `browser-fetch`
- `extract-tables` 只处理 HTML `<table>`；PDF 由 `web-fetch` 提取文本，图片表格需要评测版的 `analyze-image`
- 清洗是规则式基础清洗，没有异常值检测、日期标准化、按业务主键去重
- 对话上下文保存在内存中，`/clear` 或重启后清空
- 评测版 `browser-fetch` 受 Playwright 持久化 profile 限制必须串行，其余工具可并发
- 搜索后端依赖网络和密钥：DeepSeek 复用现有密钥最稳定；DuckDuckGo 在部分网络环境会超时，评测版已禁用它
- 微博时间线第 2 页起需要有效登录 cookie，没有 cookie 时只能拿到登录墙提示

## 中期检查对照

| 检查项 | 实现位置 |
|---|---|
| `web-search` 工具 | `src/tools.py` |
| `web-fetch` 工具 | `src/tools.py` |
| 多 search backend 融合 | `available_backends()` + `merge_results()`（`src/tools.py`） |
| dsh 最小形态 Agent | `src/agent.py` + `src/llm.py` |
| 命令行聊天 | `src/tui.py` |
| 回归测试 | `test_session.py` |
