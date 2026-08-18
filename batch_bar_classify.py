#!/usr/bin/env python3
"""
batch_bar_classify.py — 批量 VLM bar 判定（薄壳入口，逻辑在 bar_classify/ 包）

对 images_data/ 下全部 <galaxy_id>_original_zoom.png 执行 VLM bar 判定：

  1. 读取 manifest.tsv（含 galaxy_id / has_bar 真值标签 / png 路径）；
  2. 逐张把 zoom 图发送给 VLM，多轮对话方式（非独立调用）：
     --mode two（默认）同一会话内两阶段：阶段一让模型客观描述轮廓/结构
        特征（特征识别），阶段二携带该轮次历史与图像再次问答，结合描述
        给出 bar 判定（特征判断）；
     --mode single 单轮直接判定；
  3. 解析 "Contains Bar" / "No Bar" 结论与置信度，连同推理过程 transcript
     （各阶段实际发送的消息、每次尝试的原始响应/错误）增量写入 JSON；
  4. 全部完成后输出与 has_bar 真值的混淆矩阵与 mismatch 清单。

Provider 一键切换（提示词与流程完全复用）：
  --provider openai   OpenAI SDK（含任意 OpenAI 兼容网关，base_url 可覆盖）
  --provider gemini   Google Gemini（google-genai SDK）
  --provider claude   Anthropic Claude SDK
配置来源：bar_recognize/.env 或 ../.env.local
  OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
  GEMINI_API_KEY / GEMINI_BASE_URL / GEMINI_MODEL
  ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL / ANTHROPIC_MODEL
提示词外置：prompts/{system,describe_user,judge_user,single_user}.md

用法：
  python batch_bar_classify.py [--provider openai|gemini|claude] [--mode two]
                               [--manifest ../images_data/manifest.tsv]
                               [--output vlm_bar_results.json]
                               [--limit N] [--force] [--delay 2]
"""

import argparse
import sys
from pathlib import Path

from bar_classify import config, prompts as prompt_files, runner
from bar_classify.providers import create_provider

DEFAULT_MANIFEST = config.BASE_DIR / "images_data" / "manifest.tsv"
DEFAULT_OUTPUT = "vlm_bar_results.json"
REQUEST_DELAY = 2


def main():
    ap = argparse.ArgumentParser(description="批量 VLM bar 判定（images_data 中心 zoom 图）")
    ap.add_argument("--provider", choices=config.PROVIDERS, default="openai",
                    help="VLM 服务商（默认 openai，一键切换）")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--mode", choices=["two", "single"], default="two",
                    help="two=两阶段多轮对话（先描述后判定，默认）；single=单轮直接判定")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 张（试跑用）")
    ap.add_argument("--workers", type=int, default=runner.DEFAULT_WORKERS,
                    help=f"并发线程数（默认 {runner.DEFAULT_WORKERS}）")
    ap.add_argument("--delay", type=float, default=REQUEST_DELAY)
    ap.add_argument("--force", action="store_true", help="重跑已成功的条目")
    ap.add_argument("--model-override", default=None)
    ap.add_argument("--api-key-override", default=None)
    ap.add_argument("--base-url-override", default=None)
    args = ap.parse_args()

    # 配置与提示词（缺失即 fail-fast）
    try:
        api_config = config.apply_overrides(
            config.load_api_config(args.provider),
            model=args.model_override,
            api_key=args.api_key_override,
            base_url=args.base_url_override)
        prompt_texts = prompt_files.load_all()
        provider = create_provider(api_config)
    except (config.ConfigError, FileNotFoundError) as e:
        sys.exit(f"配置错误：{e}")

    manifest_path = Path(args.manifest).resolve()
    rows = runner.load_manifest(manifest_path)
    if args.limit:
        rows = rows[:args.limit]

    print(f"manifest: {manifest_path} ({len(rows)} galaxies)")
    print(f"  provider: {api_config['provider']}  模型: {api_config['model']}"
          f"{' @ ' + api_config['base_url'] if api_config['base_url'] else ''}")
    print(f"  模式: {'两阶段多轮对话（先描述后判定）' if args.mode == 'two' else '单轮直接判定'}\n")

    results, done = runner.load_existing(args.output, args.force)
    if done:
        print(f"已有 {len(done)} 条成功记录，跳过已完成项。\n")

    results = runner.run_batch(
        provider, prompt_texts, rows, manifest_path, args.output,
        mode=args.mode, workers=args.workers, delay=args.delay,
        done=done, force=args.force)
    runner.summarize(results, args.output)


if __name__ == "__main__":
    main()
