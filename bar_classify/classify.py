"""单星系的两阶段多轮对话分类。

多轮对话实现：stage2 不再单独发起会话，而是把 stage1 的完整轮次
（system + user(图+指令) + assistant(描述)）原样保留在 messages 列表，
再追加 judge user 消息后整段发送。VLM 因此能在同一上下文里读到
自己第一轮的描述与图像。

推理过程留痕：每次 VLM 调用记入 transcript（实际发送的消息、各次尝试、
原始响应与思考内容），随结果一起持久化；消息中的图片只保留元信息
（b64 省略），避免 JSON 膨胀。调用整体失败时 transcript 挂在
ClassifyError 上抛出，已发生的过程同样不丢。

消息格式见 providers.py 模块注释。
"""

import base64
import time
from pathlib import Path

from .providers import VLMError, detect_media_type

MAX_ATTEMPTS = 3

# transcript 中的 stage 标识 → 日志显示名
STAGE_DISPLAY = {
    "describe": "描述",
    "judge": "判定",
    "judge_fallback": "判定(回退)",
    "single": "判定",
}


class ClassifyError(RuntimeError):
    """重试耗尽仍失败（网络错误 / 输出不可解析）。transcript 携带已发生的过程。"""

    def __init__(self, message: str, transcript: list | None = None):
        super().__init__(message)
        self.transcript = transcript or []


def _image_part(image_b64: str) -> dict:
    return {"type": "image", "b64": image_b64,
            "media_type": detect_media_type(image_b64)}


def _user_message(image_b64: str, text: str) -> dict:
    # 文本放在图片之前（Gemini 官方建议；图内含文字标题时尤重要）
    return {"role": "user",
            "content": [{"type": "text", "text": text}, _image_part(image_b64)]}


def _message_view(message: dict) -> dict:
    """transcript 用的消息快照：图片部分只保留元信息，不落 b64。"""
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    parts = []
    for p in content:
        if p["type"] == "image":
            parts.append({"type": "image", "media_type": p["media_type"]})
        else:
            parts.append(p)
    return {"role": message["role"], "content": parts}


def _transcribe_call(provider, messages: list[dict], stage: str,
                     delay: float, log=print) -> tuple[str, list]:
    """带重试的调用：网络/空响应最多 MAX_ATTEMPTS 次。

    返回 (响应文本, stage 级 transcript)；重试耗尽抛出携带 transcript 的
    ClassifyError。响应的思考内容（reasoning）随每次尝试记入 transcript。
    """
    attempts: list[dict] = []
    record = {"stage": stage, "model": getattr(provider, "model", None),
              "messages": [_message_view(m) for m in messages],
              "attempts": attempts}
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        tag = f"（第 {attempt} 次尝试）" if attempt > 1 else ""
        entry: dict = {"attempt": attempt}
        attempts.append(entry)
        try:
            log(f"  [{STAGE_DISPLAY.get(stage, stage)}] 调用 VLM{tag}...")
            result = provider.chat(messages)
            text = result["text"]
            if text and text.strip():
                entry["response"] = text.strip()
                if result["reasoning"]:
                    entry["reasoning"] = result["reasoning"].strip()
                return text.strip(), [record]
            last_error = "empty response"
            entry["error"] = last_error
            if result["reasoning"]:
                # 正文为空但有思考：留下思考内容供排查（如 max_tokens 被思考耗尽）
                entry["reasoning"] = result["reasoning"].strip()
            log(f"  [警告] 空响应，重试...")
        except (VLMError, Exception) as e:
            last_error = str(e)
            entry["error"] = last_error
            log(f"  [ERROR] {STAGE_DISPLAY.get(stage, stage)}: {last_error}")
        time.sleep(delay)
    raise ClassifyError(
        f"{STAGE_DISPLAY.get(stage, stage)} failed after {MAX_ATTEMPTS} attempts: {last_error}",
        transcript=[record])


def classify_galaxy(provider, image_path: Path, prompts: dict[str, str],
                    mode: str = "two", delay: float = 2.0, log=print) -> dict:
    """对单张 zoom 图执行 bar 判定，返回结果 dict（不含 galaxy_id 等元信息）。

    返回值含 transcript：推理全过程（各阶段实际发送的消息与原始响应）。

    mode="two"    两阶段多轮对话：描述 → 判定（默认）
    mode="single" 单轮直接判定
    """
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    system = prompts["system"]
    transcript: list = []

    if mode == "single":
        messages = [{"role": "system", "content": system},
                    _user_message(image_b64, prompts["single_user"])]
        verdict_text, stage_tr = _transcribe_call(provider, messages, "single",
                                                  delay, log)
        transcript += stage_tr
        return {"morphology_description": None, "vlm_raw": verdict_text,
                "stage_note": None, "transcript": transcript}

    # ── 阶段一：特征识别（仅描述）──
    messages = [{"role": "system", "content": system},
                _user_message(image_b64, prompts["describe_user"])]
    description, stage_tr = _transcribe_call(provider, messages, "describe",
                                             delay, log)
    transcript += stage_tr

    # ── 阶段二：特征判断（携带完整对话上下文 + 图像）──
    messages.append({"role": "assistant", "content": description})
    messages.append(_user_message(image_b64, prompts["judge_user"]))
    try:
        verdict_text, stage_tr = _transcribe_call(provider, messages, "judge",
                                                  delay, log)
        return {"morphology_description": description, "vlm_raw": verdict_text,
                "stage_note": None, "transcript": transcript + stage_tr}
    except ClassifyError as e:
        # 判定阶段失败：退回单轮直接判定，保证批跑不中断
        transcript += e.transcript
        single = [{"role": "system", "content": system},
                  _user_message(image_b64, prompts["single_user"])]
        try:
            verdict_text, stage_tr = _transcribe_call(
                provider, single, "judge_fallback", delay, log)
        except ClassifyError as e2:
            raise ClassifyError(str(e2), transcript=transcript + e2.transcript) from e
        return {"morphology_description": description, "vlm_raw": verdict_text,
                "stage_note": "judge stage failed, fallback to single-turn",
                "transcript": transcript + stage_tr}
