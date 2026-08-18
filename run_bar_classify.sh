#!/usr/bin/env bash
# run_bar_classify.sh — 批量 VLM bar 判定一键执行脚本
# ------------------------------------------------------------------
# 包装 batch_bar_classify.py：校验 .env 配置、选择 provider、
# 自动带上时间戳输出文件，支持参数透传。
#
# 用法示例:
#   ./run_bar_classify.sh                          # 默认: openai provider, two 模式
#   ./run_bar_classify.sh -p gemini                # 切换 Gemini
#   ./run_bar_classify.sh -p claude                # 切换 Claude
#   ./run_bar_classify.sh -p openai -m single      # 单轮直接判定
#   ./run_bar_classify.sh -p gemini -n 5           # 试跑前 5 张
#   ./run_bar_classify.sh -p openai -o out.json -w 4 -- --delay 3
#
# 选项:
#   -p, --provider <name>   VLM 服务商: openai | gemini | claude (默认 openai)
#   -m, --mode <mode>       two=两阶段多轮对话(默认) | single=单轮
#   -n, --limit <N>         只处理前 N 张（试跑用）
#   -o, --output <file>     输出 JSON 路径（默认 vlm_bar_results_<provider>.json）
#   -w, --workers <N>       并发线程数（默认 10）
#   -f, --force             重跑已成功的条目
#   -- 调用说明结束, 其后参数原样透传给 python 脚本
# ------------------------------------------------------------------
# 本脚本依赖 bash 特性；若被 sh/dash 调用则重新用 bash 执行
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi
set -euo pipefail

cd "$(dirname "$0")"

PROVIDER="openai"
MODE="two"
LIMIT=""
OUTPUT=""
WORKERS=""
FORCE=0
EXTRA_ARGS=()

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--provider) PROVIDER="$2"; shift 2 ;;
        -m|--mode)     MODE="$2"; shift 2 ;;
        -n|--limit)    LIMIT="$2"; shift 2 ;;
        -o|--output)   OUTPUT="$2"; shift 2 ;;
        -w|--workers)  WORKERS="$2"; shift 2 ;;
        -f|--force)    FORCE=1; shift ;;
        -h|--help)     usage 0 ;;
        --)            shift; EXTRA_ARGS+=("$@"); break ;;
        *)             echo "未知参数: $1" >&2; usage 1 ;;
    esac
done

# ---- 配置校验 ------------------------------------------------------
if [[ ! -f .env && ! -f ../.env.local ]]; then
    echo "错误: 未找到 VLM 配置。" >&2
    echo "请执行: cp .env.example .env  然后填入对应 provider 的密钥。" >&2
    exit 1
fi

ENV_PREFIX="OPENAI"
case "$PROVIDER" in
    openai)  ENV_PREFIX="OPENAI" ;;
    gemini)  ENV_PREFIX="GEMINI" ;;
    claude)  ENV_PREFIX="ANTHROPIC" ;;
    *) echo "错误: 未知 provider '$PROVIDER'（可选 openai|gemini|claude）" >&2; exit 1 ;;
esac

# 从 .env / ../.env.local / 环境变量中查密钥是否已配置
get_env_value() {
    local key="$1" f
    if [[ -v "$key" ]]; then echo "${!key}"; return; fi
    for f in .env ../.env.local; do
        [[ -f "$f" ]] || continue
        local v
        v=$(grep -E "^${key}=" "$f" | tail -1 | cut -d= -f2-)
        if [[ -n "$v" ]]; then echo "$v"; return; fi
    done
}

if [[ -z "$(get_env_value "${ENV_PREFIX}_API_KEY")" ]]; then
    echo "错误: ${ENV_PREFIX}_API_KEY 未配置（.env / ../.env.local / 环境变量均未设置）。" >&2
    echo "编辑 bar_recognize/.env 填入对应 provider 的密钥后重试。" >&2
    exit 1
fi

# ---- 组装命令 ------------------------------------------------------
DEFAULT_OUTPUT="vlm_bar_results_${PROVIDER}.json"
[[ -n "$OUTPUT" ]] || OUTPUT="$DEFAULT_OUTPUT"

CMD=(python3 batch_bar_classify.py
     --provider "$PROVIDER"
     --mode "$MODE"
     --output "$OUTPUT")
[[ -n "$LIMIT"   ]] && CMD+=(--limit "$LIMIT")
[[ -n "$WORKERS" ]] && CMD+=(--workers "$WORKERS")
[[ "$FORCE" -eq 1 ]] && CMD+=(--force)
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && CMD+=("${EXTRA_ARGS[@]}")

echo "==> ${CMD[*]}"
exec "${CMD[@]}"
