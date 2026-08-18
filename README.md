# bar_recognize — 提示词练手项目

用视觉大模型（VLM）识别星系图像中是否存在 **棒（bar）**，并不断提升识别准确率。

这是一个以提示词工程为核心的练手项目：数据、评测流程全部现成，你可以把精力完全放在「怎么让模型看得更准」上。**两条改进路线**，一切以 bar 识别准确率为最终评判：

1. **提示词优化**（主路线）：提示词可自由修改，问答形态可选单轮或多轮；
2. **数据呈现优化**：模型看到的图由 `render/` 从 FITS 生成——怎么渲染（拉伸、视野、配色、掩蔽……），甚至喂什么数据（原图、多视图、模型残差……），同样是可调的改进变量。

## 任务与流水线

```
fits_data/          天文 FITS 原始数据（星系图像 + galfit.feedme 等）
   │  render/batch_render.py
   ▼
images_data/        每个星系一张中心放大 PNG + manifest.tsv（含真值标签）
   │  batch_bar_classify.py
   ▼
vlm_bar_results_*.json   每星系判定结果 + 推理过程 transcript
   │  runner.summarize()
   ▼
混淆矩阵 / accuracy / precision / recall / mismatch 清单
```

- **真值标签（GT）**：`fits_data/bar_labels.tsv`（142 个星系，`galaxy_dir` + `has_bar: yes/no`）。
- **图像可自行生成**：从 `fits_data` 出发用渲染脚本重新生成 `images_data`，无需任何外部下载。

## 数据说明

| 目录 | 内容 | 数量 |
|---|---|---|
| `fits_data/gadotti-org/` | Gadotti 样本（SDSS r 波段） | 20 |
| `fits_data/gadotti-80-org/` | Gadotti 样本扩充 | 80 |
| `fits_data/kilogas_42samples/` | KiLOGAS 样本 | 42 |

每个星系目录含 `image.fit / mask.fit / psf.fit / sigma.fit / galfit.feedme`，渲染脚本从 `galfit.feedme` 解析定心与拟合信息。

## 快速开始

### 0. 安装依赖

```bash
pip install numpy scipy matplotlib astropy python-dotenv openai google-genai anthropic
```

（渲染用前 5 个，分类按所用 provider 安装对应 SDK。）

### 1. 生成图像数据（fits → images）

```bash
cd render
python3 batch_render.py            # 默认读 ../fits_data/bar_labels.tsv，输出到 ../images_data
```

对每个星系：按 `galfit.feedme` 定心取实测半光半径 R_e → 掩蔽伴星系/前景星 → 渲染 asinh 缩放的中心放大图（全宽 5×R_e），产出 `images_data/<galaxy_id>_original_zoom.png` 与 `manifest.tsv`。已存在的 PNG 默认跳过，`--force` 强制重渲。

### 2. 配置 API 密钥

```bash
cp .env.example .env    # 填入所用 provider 的一组配置即可
```

支持三家 provider 一键切换（提示词与流程完全复用）：

```bash
OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL      # 含任意 OpenAI 兼容网关
GEMINI_API_KEY / GEMINI_BASE_URL / GEMINI_MODEL
ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL / ANTHROPIC_MODEL
```

### 3. 批量识别 + 统计

```bash
./run_bar_classify.sh                    # 默认 openai + 两阶段多轮模式
./run_bar_classify.sh -p gemini          # 切换 Gemini
./run_bar_classify.sh -p claude -m single  # 单轮直接判定
./run_bar_classify.sh -p gemini -n 5     # 试跑前 5 张
```

或直接调 Python 入口：

```bash
python3 batch_bar_classify.py --provider gemini --mode two \
    --output vlm_bar_results_gemini.json
```

跑完自动输出与 `has_bar` 真值的混淆矩阵、accuracy / precision / recall 与 mismatch 星系清单。支持断点续跑（中断后重跑自动跳过已成功条目，`--force` 全量重跑）。

## 提示词在哪里改

提示词全部外置在 `prompts/` 目录，改完即生效，无需动代码：

| 文件 | 作用 |
|---|---|
| `prompts/system.md` | system prompt：星系形态学专家设定、bar 判定准则（特征签名 A/B、无 bar 判据）、易混淆陷阱、输出 JSON 格式 |
| `prompts/describe_user.md` | 阶段一 user 指令（仅描述形态，不判定） |
| `prompts/judge_user.md` | 阶段二 user 指令（结合多轮上下文 + 图像给出判定） |
| `prompts/single_user.md` | 单轮模式的 user 指令 |

**两种问答形态**（`--mode` 切换）：

- `two`（默认）：**两阶段多轮对话**——同一会话内先让模型客观描述轮廓/结构特征（特征识别），再携带该轮历史与图像二次问答，结合自己的描述给出 bar 判定（特征判断）。判定阶段失败自动回退单轮。
- `single`：**单轮直接判定**——描述与判定在同一次回答中完成。

模型输出固定为 JSON（`contains_bar` / `confidence` / `bar_pa_deg` / `reasoning`），由 `bar_classify/parsing.py` 解析；每条结果的 `transcript` 字段保留完整推理过程（实际发送的消息、每次尝试的原始响应与思考内容），便于复盘模型到底「看错了什么」。

## 数据呈现也是改进变量（渲染 / 输入内容）

模型「看到什么」完全由 `render/render_lib.py` 决定——当前默认渲染（asinh 拉伸、vmax=99.99th 百分位、中心放大全宽 5×R_e、伴源掩蔽）只是众多可行方案之一。改进空间分两层：

**一、怎么渲染**（每个环节都有现成参数可调）：

- **拉伸与配色**：asinh 参数（如 `simple_norm` 的 stretch/`a` 参数）、vmax 取的百分位、线性/对数/平方根拉伸、灰度 vs 彩色 colormap——bar 是中等亮度拉长结构，对比度呈现方式直接影响其可见性；
- **视野（FOV）**：放大框倍数（`ZOOM_RE_FACTOR`，默认 2.5×R_e 半宽）与下限（`ZOOM_HALF_MIN_PX`）——视野太小 bar 端点被裁掉，太大 bar 淹没在盘中；
- **伴源掩蔽**：检测阈值（`COMPANION_THRESH_SIGMA`）、掩蔽亮度下限（`COMPANION_MIN_SNR`）、外扩像素（`COMPANION_DILATE_PX`）——残留伴源会拉高 vmax 压暗目标星系；
- **定心**：峰吸附搜索窗（`SNAP_RADIUS_PX`）——偏心的 bar 图像会让 bar 结构不对称呈现。

**二、喂什么数据**（改输入内容，需动渲染代码）：

- **多视图**：同一星系渲染多张不同拉伸/视野的图，多轮对话中分阶段提供给模型；
- **模型残差图**：先对星系跑 GALFIT 拟合对称成分（盘 + 核球，不含 bar），再渲染 **残差**（原图 − 模型）——对称成分被减掉后，bar 作为拉长的剩余结构会显著突出，这比任何拉伸技巧都更直接地暴露 bar 信号。每个星系目录已有 `galfit.feedme`（拟合配置）与 `psf.fit / sigma.fit`，具备跑拟合与生成残差的全部输入；
- **其他数据派生图**：如平滑/锐化图、等照度线叠加图、不同波段组合等。

改进后重新生成图像（`render/batch_render.py --force`）再跑评测，与改提示词的评测方式完全一致。

## 练手工作流（推荐迭代方式）

1. **基线**：不改任何东西跑一遍，记录 accuracy（如 `./run_bar_classify.sh -p gemini`）。
2. **改提示词 或 改数据呈现**：
   - 提示词：编辑 `prompts/*.md`——例如细化 bar 的视觉签名描述、增加易混淆案例判据、调整阶段一/阶段二分工、切换单轮 vs 多轮；
   - 数据呈现：调整 `render/render_lib.py` 的拉伸/视野/掩蔽参数，或新增残差图/多视图等输入形式，`batch_render.py --force` 重新生成图像。
3. **重跑评测**：`--force` 或换 `--output` 文件名，得到新 accuracy。
4. **错误分析**：看终端 mismatch 清单，打开对应 `images_data/*.png` 与结果 JSON 里的 `transcript` / `reasoning`，定位是模型看错（把旋臂当棒？把椭圆核球当无棒？）还是图像本身呈现不佳（bar 太暗/被裁/被伴源干扰？）——前者改提示词，后者改数据呈现（拉伸/视野/残差图等）。
5. 回到第 2 步，直到准确率满意为止。

> 参考：当前各 provider / 模式的准确率大致在 0.58–0.68（`vlm_bar_results_*.json`），提升空间充足——这正是这个练手项目的目标。

## 项目结构

```
bar_recognize/
├── fits_data/                # FITS 原始数据（三个子集）+ bar_labels.tsv（真值）
├── images_data/              # 渲染产物：*_original_zoom.png + manifest.tsv
├── render/                   # FITS → PNG 渲染
│   ├── batch_render.py       #   批量渲染入口
│   ├── render_lib.py         #   渲染核心（定心 / 掩蔽伴源 / asinh 缩放；拉伸、视野等参数在此调）
│   └── make_overview.py      #   全样本总览图
├── prompts/                  # 全部提示词（system / describe_user / judge_user / single_user）
├── bar_classify/             # 分类包
│   ├── providers.py          #   openai / gemini / claude 统一适配层
│   ├── classify.py           #   单星系单轮 / 两阶段多轮对话流程
│   ├── parsing.py            #   模型输出 JSON 解析
│   ├── runner.py             #   并发批跑、增量保存、混淆矩阵统计
│   ├── prompts.py            #   提示词加载
│   └── config.py             #   .env / 环境变量配置
├── batch_bar_classify.py     # 批量识别 CLI 入口
├── run_bar_classify.sh       # 一键执行脚本（配置校验 + 参数透传）
├── .env.example              # API 配置模板
└── vlm_bar_results_*.json    # 历史评测结果（gitignore）
```
