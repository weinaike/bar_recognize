"""提示词加载：prompts/ 目录下的 .md 文件即提示词。

文件清单：
  system.md         — 两阶段 system prompt（阶段一特征识别 + 阶段二 bar 判定）
  describe_user.md  — 阶段一 user 指令（仅描述）
  judge_user.md     — 阶段二 user 指令（结合多轮上下文判定）
  single_user.md    — 单轮模式的 user 指令
"""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

SYSTEM = "system.md"
DESCRIBE_USER = "describe_user.md"
JUDGE_USER = "judge_user.md"
SINGLE_USER = "single_user.md"


def load_prompt(name: str) -> str:
    """读取 prompts/<name>，返回去除首尾空白的文本。"""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"提示词文件不存在: {path}")
    return path.read_text(encoding="utf-8").strip()


def load_all() -> dict[str, str]:
    """一次性加载全部提示词（启动时调用，缺失即 fail-fast）。"""
    return {key: load_prompt(name)
            for key, name in [( "system", SYSTEM),
                              ("describe_user", DESCRIBE_USER),
                              ("judge_user", JUDGE_USER),
                              ("single_user", SINGLE_USER)]}
