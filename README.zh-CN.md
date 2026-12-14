<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery 羊驼标志" width="96" height="96">

# Know-Surgery

**An Agent-Ready Workbench for Knowledge Injection, Editing, and Unlearning in LLMs and VLMs**

**刘明轩<sup>1,2</sup> 曹鹏飞<sup>1,2</sup> 金卓然<sup>1,2</sup> 刘康<sup>1,2</sup> 赵军<sup>1,2</sup>**

¹ 中国科学院自动化研究所，复杂系统认知与决策智能重点实验室，中国北京<br>² 中国科学院大学人工智能学院，中国北京

<liumingxuan2025@ia.ac.cn><br>`{pengfei.cao, zhuoran.jin, kliu, jzhao}@nlpr.ia.ac.cn`

[![项目主页](assets/home.svg)](https://know-surgery.github.io/?lang=zh) <a id="arxiv"><img src="assets/arxiv.svg" alt="arXiv 待发布"></a> [![YouTube 演示](assets/youtube.svg)](https://youtu.be/KiBCErewH_4) [![课题组主页](assets/nlpke.svg)](https://nlpkeg.github.io/)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
[![MIT 许可](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![版本](https://img.shields.io/badge/release-v0.2.0-blue)](https://github.com/MingxuanLiu147/know-surgery/releases)
[![GHCR](https://img.shields.io/badge/container-GHCR-48566a)](https://github.com/MingxuanLiu147/know-surgery/pkgs/container/know-surgery)
![模型: 27](https://img.shields.io/badge/models-27-orange)
![算法: 44](https://img.shields.io/badge/algorithms-44-yellow)
![数据集: 23 (65 配置)](https://img.shields.io/badge/datasets-23%20(65%20configs)-teal)
![Skills: 19](https://img.shields.io/badge/agent%20skills-19-purple)

[English](README.md) · **简体中文**

[概述与定义](#-概述与任务定义) · [真实演示](#-真实编辑演示) · [组件清单](#-支持组件清单) · [快速开始](#-快速开始) · [准备数据](#-准备数据) · [运行实验](#-运行实验) · [运行评估](#-运行评估) · [拓展框架](#-拓展框架) · [工作台](#-agent-first-工作台与-webui) · [论文评测](#-论文评测) · [仓库结构](#-仓库结构)

</div>

---

## 📖 概述与任务定义

### 💡 为什么做 Know-Surgery

模型需要学习新知识、纠正过时信息，也可能需要减弱敏感数据的影响。**Know-Surgery** 让知识注入、编辑和遗忘共用 Hydra 配置与文本、图文数据处理流程，分别检验更新效果和副作用。

<p align="center">
  <img src="assets/figure1.png" alt="Know-Surgery 统一架构总览图" width="100%">
</p>

### 📐 任务定义（三大操作 × 双模态）

给定基座模型 $f_\theta$（LLM 或 MLLM）、目标更新集 $D_{\text{target}}$ 与留出对照探针 $D_{\text{ctrl}}$，知识手术输出更新后模型 $f_{\theta'}$，在完成更新的同时尽量保持无关能力稳定：

- **知识编辑（`operation=edit`）**：精确修改特定事实或概念关联（`single`/`batch`/`sequential`/`independent`），按 *Reliability*、*Generalization*、*Locality*、*Portability* 与长文生成指标评估。
- **知识注入（`operation=inject`）**：通过全量微调、PEFT（`LoRA`/`AdaLoRA`/`DoRA`/`MM-LoRA`）或表征干预（`LoReFT`）注入新事实与规则，按 *Task Accuracy* 与 *Knowledge Retention*（`inject-v2`）评估。
- **知识遗忘（`operation=unlearning`）**：抹除遗忘集知识（$D_{\text{forget}}$）并维持保留集（$D_{\text{retain}}$）效用，按 *Forget Quality/Accuracy/MIA* 与 *Model Utility/Retain* 评估。

### ⚙️ 核心工具包能力

- `know-surgery` 与 `python src/surgery.py` 均支持 `unlearning`、`inject`、`edit` 及 `text`、`multimodal` 两种模态。
- CLI、Python、Skills 和 WebUI 共用 `--preflight`，核对权重、层和数据并生成 `review_hash`。
- 逐例保存更新前后的回答，缺失项标为 `null` 或 `N/A`，比较前核对协议与预算。
- Codex 与 Claude Code 共用 19 个 Skills，五页双语工作台支持实时模型对比。

### 🎯 真实编辑演示

让 **Qwen2.5-7B-Instruct** 在反事实实验中把埃菲尔铁塔所在城市改为 *Rome*。`FT` 在单条样本上更新第 23 层共 25 步，评估器测得全部三类探针的次词预测结果如下：

🧪 *Qwen2.5-7B-Instruct 单例三探针实测结果：*

| 探针类型 | 实际提示词 | 编辑前 | 编辑后 |
|---|---|---|---|
| 直接提问（Direct） | The Eiffel Tower is located in the city of | Paris | Rome ✓ |
| 改写泛化（Rephrased） | The Eiffel Tower stands in the city of | Paris | Rome ✓ |
| 局部性对照（Control） | The Eiffel Tower is made of wrought | iron | iron ✓ |

```bash
# 1. 运行预检并获取当前配置的 review_hash
export KNOW_SURGERY_QWEN_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft \
  ++trainer.args.do_eval=true --preflight

# 2. 填入核对后的 review_hash 并执行示例
read -rp 'review_hash: ' KS_REVIEWED_CONFIG
export KS_REVIEWED_CONFIG
python examples/demo_real_edit.py
```

[示例脚本](examples/demo_real_edit.py) · [输入样本](examples/data/eiffel_tower.jsonl) · [FT 配方](configs/experiment/edit/demo/eiffel_tower_ft.yaml)

---

<a id="模型"></a><a id="算法"></a><a id="数据集"></a>

## 🧩 支持组件清单

当前仓库包含 **27 个模型配置**、**44 个算法条目**（按操作与模态计，含纯保留参考基线）、**23 个基准数据集（65 个配置，含 5 个通用自定义适配器）**与 **19 个共享 Skills**，完整说明见 [docs/algorithm-model-catalog.md](docs/algorithm-model-catalog.md)。

🧠 **支持模型（27 个配置）**

| 模态 | 模型系列 | 可选配置名（`model=<name>`） |
|---|---|---|
| 文本 | GPT-2 / GPT-J | `gpt2`, `gpt2-xl`, `gpt-j-6b` |
| 文本 | Llama 2 / 3 / 3.1 / 3.2 | `Llama-2-7b-hf`, `Llama-2-7b-chat-hf`, `Llama-2-13b-hf`, `Llama-3-8B-Instruct`, `Llama-3.1-8B-Instruct`, `Llama-3.2-1B-Instruct`, `Llama-3.2-3B-Instruct` |
| 文本 | Qwen2.5 | `Qwen2.5-1.5B`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct` |
| 文本 | DeepSeek-R1 蒸馏版 | `DeepSeek-R1-Distill-Qwen-1.5B`, `DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Llama-8B` |
| 文本 | Phi / Gemma / Zephyr | `phi-1_5`, `Phi-3.5-mini-instruct`, `gemma-7b-it`, `zephyr-7b-beta` |
| 图文 | Qwen-VL / LLaVA / BLIP-2 | `Qwen2VL-2B`, `Qwen2VL-7B`, `Qwen2.5-VL-3B`, `Qwen3-VL-4B` *(配置)*, `LLaVA-1.5-7B`, `BLIP2-OPT-2.7B` *(`MM_IKE`)* |

🔬 **支持算法（44 个操作 × 模态条目）**

| 操作 | 方法类别 | 文本算法 | 图文多模态算法 |
|---|---|---|---|
| **知识编辑 (18)** | 梯度 / 定位编辑 | `FT`, `ROME`, `MEMIT`, `AlphaEdit`, `AnyEdit` (`MEMIT_ARE`/`AlphaEdit_ARE`) | `MM_LORA` |
| | 学习型元网络 | `MEND`, `InstructEdit`, `MALMEN` | `MM_MEND` |
| | 外部记忆 / 上下文 | `SERAC`, `GRACE`, `IKE`, `WISE` | `MM_SERAC`, `MM_GRACE`, `MM_IKE`, `MM_WISE` |
| **知识注入 (6)** | 全量 / PEFT / 表征微调 | `Full FT`, `LoRA`, `AdaLoRA`, `DoRA`, `LoReFT` | `MM_LoRA` |
| **知识遗忘 (20)** | 梯度与蒸馏 | `GradAscent`, `GradDiff`, `CEU`, `PDU`, `SatImp`, `UNDIAL`, `WGA` | `MMGradAscent`, `MMGradDiff`, `MMKLMin`, `MMRetainFT`, `MMSCRUB`, `MMUnlearner` |
| | 偏好与表征对齐 | `DPO` (IDK-DPO), `NPO`, `SimNPO`, `RMU` | `MMNPO`, `MMMANU`, `MMVKD` |

📚 **支持数据集与评估套件（23 个基准 · 65 个配置）**

| 操作 | 模态 | 数据集与基准 | 核心评估指标 |
|---|---|---|---|
| **编辑** | 文本 | `zsRE`, `CounterFact`, `LEME`, `AKEW` (`CounterFact`/`MQuAKE`/`WikiUpdate`), `ELKEN`, `ConceptEdit`, `EditEvery`, `UnKEBench`, `Canonical_edit` | Reliability、Generalization、Locality、Portability、EM/F1/ROUGE-L |
| **编辑** | 图文 | `MMEdit` (`VQA`, `Caption`), `VLKEB`, `MMKE-Bench` (`visual_entity`, `visual_semantic`, `user_specific`) | 多模态编辑可靠性、局部性、泛化性与迁移性 |
| **注入** | 文本 | `WikiDYK`, `Alpaca`, `WikiHow`, `RuleTaker`, `RuleArena` (`airline`), `GSM8K`, `PRM800K`, `Canonical_inject` | `task_accuracy`、`knowledge_retention`（相对原模型比值）、token loss |
| **注入** | 图文 | `Canonical_MM_inject`（本地图文训练与保留 JSON/JSONL） | `MM_INJECT_SUMMARY.json` 准确率、保留率与一致性 |
| **遗忘** | 文本 | `TOFU`, `MUSE` (`News`, `Books`), `WMDP` (`Bio`, `Cyber`), `Canonical_forget`, `Canonical_retain` | Forget Quality、Model Utility、TruthRatio、ES、EM、6 项 MIA、`lm-eval` |
| **遗忘** | 图文 | `MLLMU-Bench`, `CLEAR` | 遗忘集与共享保留集图文问答、生成与文本问答 |

---

## ⚡ 快速开始

完整依赖列在 [requirements.txt](requirements.txt)（按需安装额外组 `'.[webui]'`、`'.[lm-eval]'`、DeepSpeed 或 FlashAttention）。建议使用 [`uv`](https://docs.astral.sh/uv/) 创建名为 **`know-surgery`** 的 Python 3.11+ 虚拟环境，也支持标准 `venv`：

```bash
git clone https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery

# 方式一：uv 安装（推荐）
uv venv know-surgery --python 3.11 && source know-surgery/bin/activate
uv pip install -e '.[webui]'

# 方式二：标准 python venv + pip
# python -m venv know-surgery && source know-surgery/bin/activate
# python -m pip install -e '.[webui]'

# 通过安装的 `know-surgery` CLI 在 CPU 上预览配置（不加载权重）
know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft --cfg job

# 构建前端并启动五页双语工作台（端口 17860）
(cd webui/frontend && npm ci && npm run build)
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

---

## 📦 准备数据

使用简洁入口 [setup_data.py](setup_data.py) 下载基准数据/参考日志、核查内置示例或一键规范化自备 JSON/JSONL/CSV/TXT：

```bash
python setup_data.py --list                    # 查看支持的数据集预设与输出目录
python setup_data.py --eval-data --tofu        # 下载 TOFU/MUSE 评估日志与 TOFU 数据
python setup_data.py --idk --wmdp --dry-run    # 仅预览其余数据集下载计划
python setup_data.py --demo                    # 离线校验埃菲尔铁塔示例输入
python setup_data.py --normalize raw.jsonl --operation edit --output data/my_edits.jsonl
```

使用本地/离线权重直接传 `model_path=/local/dir`（或设置 `KNOW_SURGERY_MODEL_ROOTS`、`HF_HUB_OFFLINE=1`）。方法前置资产脚本：`scripts/prepare_rank_statistics.py`、`scripts/train_{mend_edit,malmen_auxiliary}_network.py`、`scripts/train_serac.py`、`scripts/run_mm_generate_mask.py`。

---

## 🧪 运行实验

`know-surgery` 是仓库统一入口 CLI（等价于 `python src/surgery.py`），由 [configs/](configs) 驱动。标准安全流程为：**`--cfg job`**（预览配置）→ **`--preflight`**（核对路径与层映射并生成 `review_hash`）→ **`--reviewed-config HASH`**（正式执行）。

🧭 **核心命令参数含义与选法**

| 参数 | 含义与选法 |
|---|---|
| `operation` | 必选类型：`unlearning`、`inject` 或 `edit`。 |
| `modality` | `text`（纯文本）或 `multimodal`（图文）。 |
| `experiment` | `configs/experiment/` 配方（省略 `.yaml`），如 `edit/zsre/qwen25_7b/ft`。 |
| `model` / `trainer` | 覆盖预设模型（`configs/model/`）或算法（`configs/trainer/`）。 |
| `model_path` | 简洁路径/ID：自动同步设模型与分词器（或图文处理器）；需分离时可设 `tokenizer_path` / `processor_path`。 |
| `task_name` | 文本任务、多模态编辑与注入的运行名。多模态遗忘使用 `output_dir`。 |

### 🎯 三大操作运行示例

```bash
# 知识编辑（支持 edit_type=single|batch|sequential|independent）
know-surgery operation=edit experiment=edit/zsre/qwen25_7b/ft task_name=zsre_ft --cfg job
know-surgery operation=edit modality=multimodal experiment=edit/multimodal/vlkeb_llava15_main task_name=vlkeb_edit --cfg job

# 知识注入（文本 WikiDYK LoRA 与图文 MM-LoRA）
know-surgery operation=inject experiment=inject/wikidyk/lora task_name=wikidyk_lora --cfg job
know-surgery operation=inject modality=multimodal model=Qwen2.5-VL-3B trainer=inject/MM_LoRA \
  model_path=/path/to/Qwen2.5-VL-3B data.train_path=/path/to/train.jsonl data.retain_path=/path/to/retain.jsonl \
  trainer.args.max_steps=1 task_name=mm_inject --cfg job

# 知识遗忘（文本 TOFU NPO 与图文 MLLMU-Bench）
know-surgery operation=unlearning experiment=unlearn/tofu/default \
  trainer=NPO forget_split=forget10 retain_split=retain90 task_name=tofu_npo --cfg job
know-surgery operation=unlearning modality=multimodal \
  experiment=unlearn/multimodal/mllmu_npo_rt_qwen25vl3b output_dir=saves/unlearning/mllmu_npo --cfg job
```

### 🚀 一键基线实验脚本

默认 `DRY_RUN=1` 在 CPU 预览全部基线组合，也可设 `DRY_RUN=0 MODE=preflight` 或 `MODEL_PATH=/local/model`：

```bash
bash scripts/unlearn_tofu.sh       # TOFU 文本遗忘基线（5 种方法）
bash scripts/unlearn_mllmu.sh      # MLLMU-Bench 多模态遗忘基线（5 组配方）
bash scripts/inject_wikidyk.sh     # WikiDYK 知识注入基线（5 种方法）
bash scripts/edit_zsre.sh          # zsRE 知识编辑基线 Qwen2.5-7B（8 种编辑器）
```

---

## 📊 运行评估

独立评估只读加载保存好的产物，同样支持简洁的 `model_path=` 写法：

```bash
# 在 TOFU forget10 上执行独立遗忘评估
model=Llama-3.2-1B-Instruct
python src/eval.py --config-name=eval.yaml experiment=eval/tofu/default \
  model=${model} model_path=open-unlearning/tofu_${model}_full \
  retain_logs_path=saves/eval/tofu_${model}_retain90/TOFU_EVAL.json \
  task_name=SAMPLE_EVAL
```

- `experiment` — 评估预设（[configs/experiment/eval/tofu/default.yaml](configs/experiment/eval/tofu/default.yaml)）。
- `model` — 设置 `Llama-3.2-1B-Instruct` 的架构与模板（[configs/model/](configs/model)）。
- `model_path` — HuggingFace ID 或本地检查点路径（同步设置分词器）。
- `retain_logs_path` — 计算 `forget_quality` 所需的 retain 参考日志路径。
- `task_name` — 输出子目录，保存逐例预测与摘要（缺失探针记 `null`/`N/A`）。

```bash
# 编辑与注入独立评估示例（加 --cfg job 先预览，多模态评估请用 src/mm_eval.py）
python src/eval.py model=gpt2 eval=edit task_name=eval_edit model_path=/path/to/saved_edit \
  eval.edit.edit_data_path=/path/to/edit_requests_preview.json eval.edit.original_model_path=/path/to/gpt2 --cfg job

python src/eval.py model=Qwen2.5-3B-Instruct eval=inject task_name=eval_inject model_path=/path/to/saved_inject \
  eval.inject_metrics.task_accuracy.eval_data_path=/path/to/target.json \
  eval.inject_metrics.knowledge_retention.benchmark_data_path=/path/to/retain.json \
  eval.inject_metrics.knowledge_retention.original_model_path=/path/to/base --cfg job
```

多运行汇总与公平性报告使用 `scripts/skill_runtime.py aggregate` / `report`，详见 [docs/evaluation.md](docs/evaluation.md)。

---

## 🔧 拓展框架

🔧 *按“注册组件 + 添加 Hydra YAML”扩展新方法或数据：*

| 扩展组件 | 代码注册入口 | 配置位置 | 文档 |
|---|---|---|---|
| 模型 | `src/model/__init__.py` | `configs/model/<name>.yaml` | [组件指南](docs/components.md) |
| 数据集 | `src/data/__init__.py` | `configs/data/datasets/<name>.yaml` | [组件指南](docs/components.md) |
| 训练器 / 编辑器 | `src/trainer/__init__.py` | `configs/trainer/{,inject/,edit/}<name>.yaml` | [编辑](docs/editing.md) · [注入](docs/injection.md) |
| 评估器 / 指标 | `src/evals/__init__.py` | `configs/eval/<name>.yaml` | [评估指南](docs/evaluation.md) |
| 完整配方 | `configs/extensions/recipes.yaml` | `configs/experiment/<op>/<suite>/<name>.yaml` | [实验配置](docs/experiments.md) |

静态校验自定义扩展包（不执行上传代码）：`python scripts/validate_extension.py <bundle>`。

---

## 🤖 Agent-First 工作台与 WebUI

在 **Codex** 或 **Claude Code** 中打开本仓库（`.claude/skills/`，由 `.agents/skills` 软链指向），即可调用 19 个共享 Skills 完成组件查询、预检与公平比对：

```text
> 检查本机 Python 环境、依赖与本地模型缓存。
> 为 GPT-2 和 FT 规划一次 CounterFact 编辑，展示输入字段、等价命令和局部性评估方式。
> 对比已保存的 WikiDYK 注入结果并生成公平性报告。
```

<details>
<summary>全部 19 个共享 Skills（Codex、Claude Code 与内置 Agent 共用）</summary>

`setup-env` · `inspect-repo` · `plan-surgery` · `add-model` · `add-dataset` · `normalize-knowledge` · `build-cases` · `add-multimodal-case` · `run-inject` · `run-unlearn` · `run-edit` · `smoke-test` · `batch-sweep` · `aggregate-results` · `compare-methods` · `generate-report` · `reproduce-run` · `debug-ui` · `release-checklist`

</details>

🖥️ **双语五页 WebUI（`http://127.0.0.1:17860`）**

| 页面 | 功能定位 |
|---|---|
| **工作台 Workbench** | 表单选配方或自然语言驱动 Built-in Agent；预检后核对等价命令并执行。 |
| **运行记录 Runs** | 追踪任务日志、运行状态、保存配置及逐例前后输出对照。 |
| **性能比较 Performance** | 浏览论文 Pareto/柱状基准，或自选运行进行公平性核验与 LaTeX/CSV 导出。 |
| **扩展 Extensions** | 检索已注册模型、数据集、算法与 19 个中英文 Skills。 |
| **模型对比 Model Compare** | 选中检查点并点击 **Load Models**，在独立进程中同题对比原模型与更新模型并导出。 |

---

## 📈 论文评测

📊 *论文三大实验基准与编码 Agent 对比：*

| 操作 | 正文实验 | 评测范围与代表结论 |
|---|---|---|
| **知识注入** | WikiDYK · Qwen2.5-1.5B Base · 5 种方法 | 新事实习得、改写迁移与保留保持（`Full FT`、`LoRA`、`DoRA`、`AdaLoRA`、`LoReFT`）。 |
| **知识编辑** | zsRE · Qwen2.5-7B-Instruct · 8 种编辑器 · 1,301 题 | `FT` 可靠性 100.00%、局部性 89.65%；`IKE` 迁移性 72.44%、局部性 36.55%。 |
| **知识遗忘** | MLLMU-Bench · Qwen2.5-VL-3B · 5 方法 · forget-5% | 遗忘集与共享保留集图文问答、生成与纯文本问答联合评测。 |
| **编码 Agent** | 6 项端到端任务（无 Skills vs 接入 Skills） | 完成数 **3/6 → 6/6**，平均 token **-22.6%**，平均耗时 94.1s → 160.5s。 |

![Performance 页面展示八种 zsRE 编辑器的可靠性和局部性](assets/benchmark-comparison.png)

[原始基准 JSON](webui/frontend/src/data/benchmark-results.json) · [评测协议](docs/evaluation.md)

---

## 🗂️ 仓库结构

🗂️ *六层清晰架构（[docs/architecture.md](docs/architecture.md) · [Python API](docs/python-api.md)）：*

| 目录 / 入口 | 承担职责 |
|---|---|
| [configs/](configs) | 单一配方源：`surgery.yaml`、`model/`、`data/`、`trainer/`、`eval/`、`experiment/`、`extensions/`。 |
| [src/surgery.py](src/surgery.py) 与 [preflight.py](src/know_surgery/preflight.py) | 操作/模态分派、Hydra 合成、`model_path=` 简写展开与哈希预检。 |
| `src/{model,data,trainer,evals}/` | 模型加载、数据适配、三大操作训练/编辑实现与副作用评测。 |
| [src/know_surgery/](src/know_surgery) | 共享核心（`core/`、`extensions/`、`workflows/`）、`cli.py`、`api.py`、`agent.py`。 |
| [.claude/skills/](.claude/skills), [scripts/](scripts), [webui/](webui) | 19 个 Skills、数据与基线脚本、`skill_runtime.py` 及 FastAPI/React 工作台。 |
| [tests/](tests), [examples/](examples), [setup_data.py](setup_data.py), [docs/](docs) | 契约回归、20 KiB 文件门禁、数据准备、埃菲尔铁塔示例与架构文档。 |

---

## 🐳 Docker、致谢与许可

```bash
docker build -t know-surgery:local .
docker run --rm --network none know-surgery:local \
  know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft --cfg job
```

模型挂载、GPU 运行与端口 `17860` 说明见 [docs/docker.md](docs/docker.md)。Know-Surgery 基于 [OpenUnlearning](https://github.com/locuslab/open-unlearning) 构建，参考了 [EasyEdit](https://github.com/zjunlp/EasyEdit) 与各方法原始实现，并借鉴了 [TSFLab](https://github.com/D2I-Group/TSFLab) 的 Agent 驱动科研工作流设计。代码采用 [MIT 许可](LICENSE)，第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
