"""bar_classify — 模块化的 VLM bar 判定批跑包。

模块划分：
  config    — 环境变量 / .env 加载与 provider 配置
  prompts   — prompts/ 目录下提示词文件的加载
  providers — 多厂商 VLM 统一适配层（openai / gemini / claude）
  parsing   — VLM 输出的 JSON / 关键词解析
  classify  — 单星系的两阶段多轮对话分类逻辑
  runner    — manifest 读取、并发调度、增量保存与汇总统计
"""
