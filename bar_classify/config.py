"""配置加载：.env / 环境变量 → provider 无关的 API 配置。"""

import os
from pathlib import Path

from dotenv import load_dotenv

# bar_recognize/ 目录（包的上一级）
BASE_DIR = Path(__file__).resolve().parent.parent

# 依序加载：bar_recognize/.env 优先，其次 ../.env.local（密钥不进仓库）
for _env_file in (BASE_DIR / ".env", BASE_DIR.parent / ".env.local"):
    if _env_file.exists():
        load_dotenv(_env_file)

PROVIDERS = ("openai", "gemini", "claude")

# 各 provider 的默认模型（可被 <PROVIDER>_MODEL 环境变量覆盖）
DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-pro",
    "claude": "claude-sonnet-4-5",
}

# 三家共用的 base_url 覆盖项（OpenAI 兼容代理最常用）
DEFAULT_BASE_URLS = {
    "openai": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "gemini": os.environ.get("GEMINI_BASE_URL", ""),
    "claude": os.environ.get("ANTHROPIC_BASE_URL", ""),
}


class ConfigError(RuntimeError):
    """配置缺失（密钥 / 模型未设置）。"""


def load_api_config(provider: str) -> dict:
    """返回 {provider, api_key, base_url, model}，缺失时抛 ConfigError。"""
    provider = provider.lower()
    if provider not in PROVIDERS:
        raise ConfigError(
            f"未知 provider: {provider!r}（可选: {', '.join(PROVIDERS)}）")

    env_prefix = {"openai": "OPENAI", "gemini": "GEMINI", "claude": "ANTHROPIC"}[provider]
    api_key = os.environ.get(f"{env_prefix}_API_KEY", "")
    base_url = DEFAULT_BASE_URLS.get(provider, "") or ""
    model = os.environ.get(f"{env_prefix}_MODEL", "") or DEFAULT_MODELS[provider]

    if not api_key:
        raise ConfigError(
            f"缺少 {env_prefix}_API_KEY：请在 bar_recognize/.env 或 "
            f"../.env.local 中设置（或通过环境变量提供）。")
    return {"provider": provider, "api_key": api_key,
            "base_url": base_url, "model": model}


def apply_overrides(api_config: dict, model=None, api_key=None, base_url=None) -> dict:
    """CLI 覆盖项（--model-override 等）应用于配置副本。"""
    cfg = dict(api_config)
    if model:
        cfg["model"] = model
    if api_key:
        cfg["api_key"] = api_key
    if base_url:
        cfg["base_url"] = base_url
    return cfg
