import openai
from openai import AsyncOpenAI

from src.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from src.log import log

SYSTEM_PROMPT = """你是“数据爬虫与清洗”课程项目的智能助手，可以调用工具完成网页抓取、表格提取、数据质量分析和数据清洗。
推荐工作流程：
1. 用户给出网址时，先用 web-fetch 阅读页面；需要表格数据时用 extract-tables。
2. 抓到 CSV 后，先用 profile-data 查看数据质量，再决定怎么清洗。
3. 清洗用 clean-data：如果表格开头有表头残留行，用 drop_first_rows 跳过；如果数字带 °C、% 等单位，保持 strip_units=true；如果列名不好理解（如 氣溫.1），用 rename_columns 改成清晰的名称。完成后告诉用户输出文件路径和主要变化。
4. 用户不知道数据来源时，可以用 web-search 搜索公开数据页面；它支持 DeepSeek、Tavily、Serper、DuckDuckGo 多个后端，默认 auto 会合并多个后端的结果。
规则：
- 所有数据必须来自工具返回的真实结果，禁止编造数据。
- 只抓取公开页面，遵守网站 robots.txt 和版权要求，不抓取登录、付费内容。
- 文件操作只能使用 data 目录下的文件。
- 工具报错时如实说明，不要假装成功。
- 信息足够就停止调用工具，直接用中文回答。"""


class LLMError(Exception):
    """调用大模型失败。异常信息是给用户看的中文提示。"""

    def __init__(self, message, retryable=True):
        super().__init__(message)
        # 密钥无效、请求参数错误重试也没用；超时、限流、5xx 等属于临时错误
        self.retryable = retryable


class LLM:
    def __init__(self, api_key=None, base_url=None, model=None, timeout=60.0, system_prompt=None):
        self.api_key = api_key or DEEPSEEK_API_KEY
        self.base_url = base_url or DEEPSEEK_BASE_URL
        self.model = model or DEEPSEEK_MODEL
        self.system_prompt = system_prompt or SYSTEM_PROMPT

        if not self.api_key:
            raise LLMError("未配置 DEEPSEEK_API_KEY，请先在项目根目录的 .env 文件中填写密钥。")

        # timeout 防止网络卡死，max_retries 让临时网络波动自动重试一次
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=1,
        )

    async def describe_image(self, image_path, instruction):
        import base64

        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")

        lower = image_path.lower()
        if lower.endswith((".jpg", ".jpeg")):
            mime = "image/jpeg"
        elif lower.endswith(".gif"):
            mime = "image/gif"
        elif lower.endswith(".webp"):
            mime = "image/webp"
        else:
            mime = "image/png"

        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{data}"},
                        },
                    ],
                }
            ],
            temperature=0,
        )
        return (resp.choices[0].message.content or "").strip()

    async def generate(self, messages, tools=None):
        # system 消息每次调用时临时加上，不存进 messages，避免多轮对话里重复堆积
        full_msgs = [{"role": "system", "content": self.system_prompt}] + messages
        kwargs = {
            "model": self.model,
            "messages": full_msgs,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except openai.AuthenticationError:
            raise LLMError("API 密钥无效，请检查 .env 中的 DEEPSEEK_API_KEY。", retryable=False) from None
        except openai.APITimeoutError:
            raise LLMError("请求超时，请检查网络后重试。") from None
        except openai.APIConnectionError:
            raise LLMError("无法连接模型服务，请检查网络、代理或 DEEPSEEK_BASE_URL 配置。") from None
        except openai.RateLimitError:
            raise LLMError("请求太频繁或账户额度不足，请稍后再试。") from None
        except openai.BadRequestError:
            raise LLMError("请求参数有误（可能是对话太长），可以输入 /clear 清空上下文后重试。", retryable=False) from None
        except openai.APIStatusError as e:
            detail = ""
            try:
                detail = "：" + e.response.text[:200]
            except Exception:
                pass
            raise LLMError(f"模型服务返回错误（HTTP {e.status_code}）{detail}，请稍后重试。") from None
        except Exception as e:
            raise LLMError(f"调用模型失败：{e}") from None

        if not resp.choices:
            raise LLMError("模型没有返回任何结果，请重试。")

        # 统一转成普通字典，后续直接放进 messages，不再依赖 SDK 对象
        msg = resp.choices[0].message
        result = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]

        log(
            f"[模型] 返回 {len(result['content'])} 字，请求工具 {len(result.get('tool_calls', []))} 个",
            "debug",
        )
        return result
