"""多厂商 VLM 统一适配层：openai / gemini / claude 一键切换。

统一内部消息格式（provider 无关）：

  Message    = {"role": "system" | "user" | "assistant",
                "content": str | list[ContentPart]}
  ContentPart = {"type": "text", "text": str}
              | {"type": "image", "b64": str, "media_type": str}

统一返回值（provider 无关）：

  chat(messages) -> {"text": str, "reasoning": str}
    text      — 最终正文（结论解析用这个）
    reasoning — 推理模型的思考内容（OpenAI 兼容网关的 reasoning_content /
                reasoning 字段、Gemini 的 thought=True parts、Claude 的
                thinking blocks）；普通模型为空串

多轮对话由调用方维护：每轮把完整历史（含 assistant 回复）传入 chat()，
各适配器负责转成本 SDK 的请求格式。调用是幂等无状态的。
"""

import base64
import os

# ── 公共请求参数 ──────────────────────────────────────────────────────────────

TEMPERATURE = 0.1
# 注意：推理模型（kimi-k3 等）的思考 token 也计入 max_tokens，
# 上限过低时正文会被完全挤空（finish_reason=length 且 content=""）
MAX_TOKENS = 16384
TIMEOUT_SECONDS = 180.0
# Claude extended thinking 的思考预算（需 < MAX_TOKENS；开启思考时
# temperature 被强制为 1，故省略该参数）
CLAUDE_THINKING_BUDGET = 8192

_MEDIA_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"RIFF", "image/webp"),  # 需再校验第 8-12 字节为 WEBP
]


def detect_media_type(image_b64: str) -> str:
    """从 base64 头部魔数嗅探 MIME 类型（默认 png）。"""
    try:
        head = base64.b64decode(image_b64[:32])
    except Exception:
        return "image/png"
    for magic, mime in _MEDIA_MAGIC:
        if head.startswith(magic):
            if mime == "image/webp" and head[8:12] != b"WEBP":
                continue
            return mime
    return "image/png"


class VLMError(RuntimeError):
    """provider 调用失败（网络 / HTTP / 响应结构异常）。"""


def _result(text: str, reasoning: str = "") -> dict:
    """归一化 chat() 返回值（None/纯空白 归为空串）。"""
    if not text or not text.strip():
        text = ""
    if not reasoning or not reasoning.strip():
        reasoning = ""
    return {"text": text, "reasoning": reasoning}


# ── 各 SDK 的消息格式转换 ────────────────────────────────────────────────────


def _split_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """拆出 system 文本与剩余对话（多数 SDK 要求 system 单独传）。"""
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return "\n\n".join(system_parts), rest


def _iter_parts(content) -> list:
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


class OpenAIProvider:
    """OpenAI SDK（含任意 OpenAI 兼容网关，base_url 可覆盖）。"""

    def __init__(self, cfg: dict):
        from openai import OpenAI
        kwargs = {"api_key": cfg["api_key"], "timeout": TIMEOUT_SECONDS}
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        self.model = cfg["model"]
        self.client = OpenAI(**kwargs)

    def chat(self, messages: list[dict]) -> dict:
        converted = []
        for m in messages:
            if isinstance(m["content"], str):
                converted.append({"role": m["role"], "content": m["content"]})
                continue
            parts = []
            for p in _iter_parts(m["content"]):
                if p["type"] == "text":
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    mime = p.get("media_type") or detect_media_type(p["b64"])
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{p['b64']}",
                                      "detail": "high"},
                    })
            converted.append({"role": m["role"], "content": parts})
        resp = self.client.chat.completions.create(
            model=self.model, messages=converted,
            temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        msg = resp.choices[0].message
        # 兼容各 OpenAI 兼容网关的思考字段：DeepSeek/Kimi 系用
        # reasoning_content，部分网关用 reasoning
        reasoning = getattr(msg, "reasoning_content", None) \
            or getattr(msg, "reasoning", None) or ""
        return _result(msg.content or "", reasoning)


class GeminiProvider:
    """Google Gemini（google-genai SDK）。system prompt 走 system_instruction。"""

    def __init__(self, cfg: dict):
        from google import genai
        api_key = cfg["api_key"] or os.environ.get("GOOGLE_API_KEY", "")
        kwargs = {"api_key": api_key}
        if cfg.get("base_url"):
            kwargs["http_options"] = {"base_url": cfg["base_url"]}
        self.model = cfg["model"]
        self.client = genai.Client(**kwargs)

    def chat(self, messages: list[dict]) -> dict:
        from google.genai import types
        system_text, rest = _split_messages(messages)
        contents = []
        for m in rest:
            # Gemini 会话角色只有 user / model
            role = "model" if m["role"] == "assistant" else "user"
            parts = []
            for p in _iter_parts(m["content"]):
                if p["type"] == "text":
                    parts.append(types.Part.from_text(text=p["text"]))
                else:
                    mime = p.get("media_type") or detect_media_type(p["b64"])
                    parts.append(types.Part.from_bytes(
                        data=base64.b64decode(p["b64"]), mime_type=mime))
            contents.append(types.Content(role=role, parts=parts))
        # 思考内容默认不返回，需 thinking_config 显式开启；media_resolution
        # 提高单图 token 上限以读取细节（文档推荐图像分析用 high）。
        # 两者均为新模型参数：media_resolution 仅 Gemini 3 支持，按模型名
        # 条件启用避免老模型每次调用都多一轮报错重试；thinking_config 不
        # 支持时报错降级重试。
        cfg_kwargs = {
            "system_instruction": system_text or None,
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_TOKENS,
            "thinking_config": types.ThinkingConfig(include_thoughts=True),
        }
        if "gemini-3" in self.model:
            cfg_kwargs["media_resolution"] = \
                types.MediaResolution.MEDIA_RESOLUTION_HIGH
        config = types.GenerateContentConfig(**cfg_kwargs)
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=contents, config=config)
        except Exception as e:
            if "thinking" not in str(e).lower() and "thought" not in str(e).lower():
                raise
            del cfg_kwargs["thinking_config"]
            config = types.GenerateContentConfig(**cfg_kwargs)
            resp = self.client.models.generate_content(
                model=self.model, contents=contents, config=config)
        text, reasoning = [], []
        for part in (resp.candidates[0].content.parts or []):
            part_text = getattr(part, "text", None) or ""
            if getattr(part, "thought", False):
                reasoning.append(part_text)
            elif part_text:
                text.append(part_text)
        return _result("".join(text), "".join(reasoning))


class ClaudeProvider:
    """Anthropic Claude SDK。system prompt 走顶层 system 参数。"""

    def __init__(self, cfg: dict):
        from anthropic import Anthropic
        kwargs = {"api_key": cfg["api_key"], "timeout": TIMEOUT_SECONDS}
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        self.model = cfg["model"]
        self.client = Anthropic(**kwargs)

    def chat(self, messages: list[dict]) -> dict:
        system_text, rest = _split_messages(messages)
        converted = []
        for m in rest:
            parts = []
            for p in _iter_parts(m["content"]):
                if p["type"] == "text":
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    mime = p.get("media_type") or detect_media_type(p["b64"])
                    parts.append({"type": "image", "source": {
                        "type": "base64", "media_type": mime, "data": p["b64"]}})
            converted.append({"role": m["role"], "content": parts})
        # 默认开启 extended thinking 以保留思考内容；开启时 temperature
        # 被强制为 1，故不传。老模型不支持会报错，降级为普通调用重试。
        kwargs = {
            "model": self.model, "messages": converted,
            "max_tokens": MAX_TOKENS,
            "thinking": {"type": "enabled",
                         "budget_tokens": CLAUDE_THINKING_BUDGET},
        }
        if system_text:
            kwargs["system"] = system_text
        try:
            resp = self.client.messages.create(**kwargs)
        except Exception as e:
            if "thinking" not in str(e).lower():
                raise
            del kwargs["thinking"]
            kwargs["temperature"] = TEMPERATURE
            resp = self.client.messages.create(**kwargs)
        text, reasoning = [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "thinking":
                # thinking block 的正文在 thinking 或 text 字段（SDK 版本差异）
                reasoning.append(getattr(b, "thinking", None)
                                 or getattr(b, "text", None) or "")
        return _result("".join(text), "".join(reasoning))


PROVIDER_CLASSES = {
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "claude": ClaudeProvider,
}


def create_provider(cfg: dict):
    """按配置实例化对应 provider（SDK 导入错误也归一化为 VLMError）。"""
    cls = PROVIDER_CLASSES[cfg["provider"]]
    try:
        return cls(cfg)
    except ImportError as e:
        raise VLMError(f"provider {cfg['provider']!r} 缺少 SDK：{e}") from e
