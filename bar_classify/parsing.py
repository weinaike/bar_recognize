"""VLM 输出解析：JSON 提取（含截断修复）与 bar 结论的关键词兜底。"""

import json
import re


def try_fix_truncated_json(text: str) -> dict | None:
    start = text.rfind('{')
    if start == -1:
        return None
    fragment = text[start:]
    open_braces = fragment.count('{') - fragment.count('}')
    open_brackets = fragment.count('[') - fragment.count(']')
    fragment = fragment.rstrip().rstrip(',').rstrip(':')
    quote_count = fragment.count('"') - fragment.count('\\"')
    if quote_count % 2 == 1:
        fragment += '"'
    fragment += ']' * max(0, open_brackets)
    fragment += '}' * max(0, open_braces)
    try:
        return json.loads(fragment)
    except json.JSONDecodeError:
        return None


def extract_json_from_text(text: str) -> dict | None:
    # 1. ```json ... ``` 块
    md_matches = re.findall(r'```(?:json)?\s*([\s\S]+?)\s*```', text)
    for block in reversed(md_matches):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    # 2. 最后一个完整 { ... }
    brace_count = 0
    end_idx = -1
    for i in range(len(text) - 1, -1, -1):
        if text[i] == '}':
            if end_idx == -1:
                end_idx = i
            brace_count += 1
        elif text[i] == '{':
            brace_count -= 1
            if brace_count == 0 and end_idx != -1:
                candidate = text[i:end_idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    end_idx = -1
                    brace_count = 0
    # 3. 修复截断
    return try_fix_truncated_json(text)


def parse_bar_verdict(text: str) -> dict | None:
    """从 VLM 文本提取 {contains_bar, confidence, bar_pa_deg, reasoning}。

    优先解析结构化 JSON；失败时按关键词（Contains Bar / No Bar）兜底。
    """
    obj = extract_json_from_text(text)
    if obj is not None and isinstance(obj.get("contains_bar"), bool):
        return {
            "contains_bar": obj["contains_bar"],
            "confidence": obj.get("confidence", "medium"),
            "bar_pa_deg": obj.get("bar_pa_deg"),
            "reasoning": obj.get("reasoning", ""),
        }
    # 关键词兜底（prompt.md 原始输出格式："Contains Bar" / "No Bar"）
    low = text.lower()
    has_kw = "contains bar" in low
    no_kw = "no bar" in low or "not contain" in low
    if has_kw and not no_kw:
        verdict = True
    elif no_kw and not has_kw:
        verdict = False
    else:
        return None
    m = re.search(r'confidence["\s:]*["\']?(high|medium|low)', low)
    return {
        "contains_bar": verdict,
        "confidence": m.group(1) if m else "medium",
        "bar_pa_deg": None,
        "reasoning": text.strip()[:300],
    }
