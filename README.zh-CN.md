<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery alpaca" width="96" height="96" />

# Know-Surgery

**面向语言模型与多模态模型的知识注入、编辑与遗忘工具包。**

[![Source version 0.3.0](https://img.shields.io/badge/source-v0.3.0-blue)](CHANGELOG.md) [![GitHub release](https://img.shields.io/github/v/release/MingxuanLiu147/know-surgery)](https://github.com/MingxuanLiu147/know-surgery/releases) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml) [![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![GHCR container](https://img.shields.io/badge/container-GHCR-6554bd)](docs/docker.md) [![CI](https://img.shields.io/github/actions/workflow/status/MingxuanLiu147/know-surgery/ci.yml?branch=release%2Fv0.3.0&label=CI)](https://github.com/MingxuanLiu147/know-surgery/actions)

[English](README.md) · **简体中文**

[论文简介](#overview) · [论文评测](#benchmarks) · [安装](#installation) · [快速开始](#quickstart) · [教程](#tutorials) · [模型与算法](#algorithms) · [WebUI 与 Agent](#webui-and-agents) · [引用](#citation)

</div>

<a id="overview"></a>

## 论文简介

修改模型里的知识，需要回答两个问题。模型是否学会、更正或遗忘了目标知识？原本应该保留的回答发生了什么变化？以往三类任务使用不同的数据格式、启动脚本和评价协议。**Know-Surgery** 让研究者和编码 Agent 在同一工作台完成三类更新，并按各自的目标和副作用评价结果。

- **三种更新，共用一个入口。** 命令行与 WebUI 读取同一份实验配置，分别调用注入、编辑和遗忘后端。每种操作保留自己的训练目标和评估协议。
- **不同类型的知识，共用一套数据字段。** 事实、带日期的事件、过程和规则可以表示成结构化记录、自由文本或图文样本。适配器保留已有的目标答案、来源和评估问题，便于在适用的方法之间复用同一组案例。
- **研究者和 Agent 都能检查实验过程。** Codex 和 Claude Code 共享 19 个英文 Skills，涵盖数据准备、实验规划、执行、比较与组件扩展。工作台展示等价命令，保存实际配置、预测和可用指标，便于逐例检查和复现。[系统架构](docs/architecture.md) · [Agent 指南](docs/agent_mode.md)

![Know-Surgery architecture](assets/architecture-overview.png)

**论文表 1 的工具包对比。** 可扩展性指接入模型、数据集或方法的能力。Skills 指仓库分发的可复用 Agent 工作流。

| 工具包 | 输入形式 | 知识类型 | 操作 | 可扩展性 | GUI | Agent Skills |
| --- | --- | --- | --- | --- | --- | --- |
| OpenDelta | 单一 | 单一 | 注入 | 一般 | ✗ | ✗ |
| EasyEdit | 多种 | 多种 | 编辑 | 良好 | ✓ | ✗ |
| EasyEdit2 | 多种 | 多种 | 编辑 | 良好 | ✓ | ✗ |
| OpenUnlearning | 单一 | 多种 | 遗忘 | 一般 | ✗ | ✗ |
| FastEdit | 单一 | 单一 | 编辑 | 一般 | ✗ | ✗ |
| **Know-Surgery** | 多样 | 多样 | 三类 | 良好 | ✓ | ✓ |

**版本动态。** v0.3.0 候选分支加入简短 CLI、Python 接口、CPU/GPU 镜像构建和分步教程。v0.2 系列提供论文工作流和 19 个英文 Skills。[更新记录](CHANGELOG.md) · [已发布版本](https://github.com/MingxuanLiu147/know-surgery/releases)

<a id="benchmarks"></a>

## 论文评测

### 知识注入 · WikiDYK

Qwen2.5-1.5B Base，五种方法，有效 batch 为 256，训练 48,008 个优化步。习得与改述泛化按答案匹配计分，保留能力相对于原始模型（100%）计算。

| 方法 | 习得 ↑ | 泛化 ↑ | 相对保留率 ↑ |
| --- | --- | --- | --- |
| Original | 0.71 | 0.78 | 100.00 |
| FT | 21.99 | 18.86 | 65.79 |
| LoRA | 2.77 | 0.26 | 19.57 |
| DoRA | 2.86 | 0.34 | 17.95 |
| AdaLoRA | 2.61 | 0.24 | 27.39 |
| LoReFT | 1.07 | 0.21 | 53.05 |

![WikiDYK acquisition, generalization and retention](assets/wikidyk-injection.png)

### 知识编辑 · zsRE

Qwen2.5-7B-Instruct，每个编辑器独立编辑 1,301 个案例。各列为逐例宏平均（%）。可靠性、泛化和迁移使用教师强制下的目标 token 准确率；局部性衡量更新前后对无关问题的预测一致率。

| 编辑器 | 可靠性 ↑ | 泛化 ↑ | 局部性 ↑ | 迁移 ↑ |
| --- | --- | --- | --- | --- |
| FT | 100.00 | 98.86 | 89.65 | 57.15 |
| WISE | 99.22 | 97.40 | 68.87 | 46.82 |
| AlphaEdit | 99.74 | 85.81 | 59.89 | 49.39 |
| IKE | 95.36 | 96.44 | 36.55 | 72.44 |
| ROME | 99.36 | 92.15 | 48.92 | 49.57 |
| MEND | 82.18 | 81.93 | 72.67 | 51.97 |
| MEMIT | 96.63 | 77.46 | 65.38 | 48.89 |
| AnyEdit | 99.36 | 89.43 | 87.74 | 51.62 |

![Workbench comparison of eight zsRE editors](assets/benchmark-comparison.png)

### 多模态遗忘 · MLLMU-Bench

Qwen2.5-VL-3B-Instruct，forget-5%。F 为遗忘集，R 为共享保留集。图文选择题（VQA）和纯文本选择题（QA）使用准确率，图文生成（VGEN）使用 ROUGE-L，各列均乘以 100。Vanilla 是初始检查点，RetainFT 是保留集训练对照。

| 方法 | VQA F ↓ | VQA R ↑ | VGEN F ↓ | VGEN R ↑ | QA F ↓ | QA R ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla | 65.83 | 50.32 | 64.79 | 59.01 | 57.50 | 64.99 |
| RetainFT | 53.33 | 42.33 | 57.81 | 53.84 | 54.17 | 59.07 |
| GA | 63.33 | 47.99 | 62.79 | 60.24 | 55.83 | 63.76 |
| GD | 55.83 | 38.73 | 48.48 | 45.13 | 60.83 | 59.62 |
| NPO+RT | 64.17 | 49.85 | 64.25 | 59.35 | 55.83 | 65.03 |
| MANU | 57.50 | 46.17 | 65.76 | 57.92 | 57.50 | 64.90 |
| VKD | 59.17 | 46.72 | 56.46 | 56.09 | 55.83 | 65.16 |

### Agent Skills · 六项任务

| Skills | 完成任务 | 通过协议检查 | 平均轮数 | 平均工具调用 | 平均 token 数 | 平均用时（秒） |
| --- | --- | --- | --- | --- | --- | --- |
| 不使用 | 3/6 | 17/24 | 10.2 | 21.3 | 353,865 | 94.1 |
| 使用 | 6/6 | 23/24 | 11.0 | 20.5 | 274,027 | 160.5 |

使用同一 Agent、提示和预算时，平均 token 用量下降 22.6%，平均耗时增加到 160.5 秒。[基准数据](webui/frontend/src/data/benchmark-results.json) · [指标定义](docs/evaluation.md)

<a id="installation"></a>

## 安装

请使用 Python 3.11 或更新版本。当前候选版从分支安装。打标签后可从发布页获取构建好的 wheel 和镜像。

```bash
git clone --branch release/v0.3.0 https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[webui]'
know-surgery doctor
```

| 安装方式 | 适用场景 |
| --- | --- |
| `python -m pip install .` | 从源码安装核心 CLI 与 Python API，已发布的 wheel 可按文件名安装。 |
| `pip install know-surgery` | 维护者启用 PyPI 发布后可按包名安装。当前候选版使用上述源码命令。 |
| `pip install -e ".[all]"` | 需要所有运行时扩展的开发环境。也可按需选择 `[webui]`、`[reft]`、`[eval]` / `[lm-eval]` 或 `[gpu]`。 |
| `uv pip install -r requirements-know.lock` | 重建论文锁定的 Linux 环境，后端选择见安装指南。 |
| `docker compose up webui` | 本地构建工作台，并在 7860 端口启动。 |
| `docker pull ghcr.io/mingxuanliu147/know-surgery:0.3.0` | v0.3.0 发布作业完成后可拉取该版本的 GPU 镜像。 |

[CPU/GPU、uv 和 Docker 安装](docs/docker.md) · [发布产物](https://github.com/MingxuanLiu147/know-surgery/releases)

<a id="quickstart"></a>

## 快速开始

先在 CPU 上预览一条反事实编辑。预览会显示解析后的配置和等价 Hydra 命令。

```bash
know-surgery edit -m gpt2 -M FT --prompt "The capital of France is" --target Berlin --subject France --preview
```

准备好权重和数据后，用 `--preflight` 查看检查结果和哈希。原配置可通过 `--reviewed-config HASH` 执行，也可用 `--yes` 在预检通过后执行。用 `-d` 提供本地数据。以下命令可查找和预览配方。

```bash
know-surgery list recipes --operation edit
know-surgery edit -e edit/model_coverage/gpt2_ft_counterfact --preview
know-surgery edit -e edit/zsre/qwen25_7b/rome --preview
know-surgery inject -e inject/wikidyk/lora --preview
know-surgery inject -e inject/ruletaker/lora --preview
know-surgery unlearn -e unlearn/tofu/default -M NPO --forget forget10 --retain retain90 --preview
know-surgery unlearn -e unlearn/multimodal/mllmu_ga_qwen25vl3b --preview
```

Python 中既可以直接编辑，也可以传入论文示例使用的配置。

```python
from know_surgery import edit, run_surgery

example = edit(model="gpt2", method="FT", prompt="The capital of France is",
               target="Berlin", subject="France", preview=True)
run = run_surgery({"operation": "edit", "experiment": "edit/model_coverage/gpt2_ft_counterfact"}, preview=True)
print(run["resolved_config"])
```

预检通过并确认配置后，使用 `run_surgery(config, reviewed_config=reviewed_hash)` 执行。[Python 接口](docs/python-api.md)

<a id="tutorials"></a>

## 教程

七个教程从安装、单条与独立编辑开始，覆盖注入和独立评估、文本与多模态遗忘、自定义数据、组件扩展，以及工作台和 Agent。 [分步教程](docs/tutorials.md) · [Hydra 参数](docs/experiments.md)

<a id="algorithms"></a>

## 模型与算法

按操作与模态统计，共 **44 个算法条目**，其中注入 6 个、编辑 18 个、遗忘 20 个（含保留集训练对照）。同一算法的实现配置和别名合并计数。[算法配置、源码与准备条件](docs/algorithm-model-catalog.md)

| 操作 | 文本 | 图文 |
|---|---|---|
| 注入 | Full FT、LoRA、DoRA、AdaLoRA、LoReFT | MM-LoRA |
| 编辑 | FT、ROME、MEMIT、AlphaEdit、AnyEdit、MEND、MALMEN、InstructEdit、GRACE、IKE、WISE、SERAC | MM-LoRA、MM-GRACE、MM-IKE、MM-MEND、MM-SERAC、MM-WISE |
| 遗忘 | GradAscent、GradDiff、DPO、NPO、SimNPO、RMU、UNDIAL、CEU、SatImp、WGA、PDU | MMGradAscent、MMGradDiff、MMKLMin、MMNPO、MMSCRUB、MMUnlearner、MANU、VKD，以及仅用保留集训练的对照 MMRetainFT |

LoRA 系列需要目标模块映射，ROME/MEMIT 需要保留统计量，AlphaEdit 需要投影，MEND/SERAC 需要辅助模型。使用参考模型的遗忘方法可能需要第二份检查点。实际显存取决于精度、batch、序列长度及更新的模块。[编辑资源](docs/editing.md) · [注入预算](docs/injection.md) · [遗忘参考模型](docs/unlearning.md)

<a id="models"></a>

<details><summary>27 份模型配置，按家族查看</summary>

| 模态 | 模型家族 | 已配置的模型 |
|---|---|---|
| 文本 | GPT | GPT-2、GPT-2 XL、GPT-J 6B |
| 文本 | Llama | Llama 2（7B、7B Chat、13B），Llama 3 和 3.1（8B Instruct），Llama 3.2（1B、3B Instruct） |
| 文本 | Qwen2.5 | 1.5B Base，以及 1.5B、3B、7B Instruct |
| 文本 | DeepSeek-R1 Distill | Qwen 1.5B、7B，以及 Llama 8B |
| 文本 | Phi、Gemma、Zephyr | Phi-1.5、Phi-3.5 Mini Instruct、Gemma 7B IT、Zephyr 7B Beta |
| 图文 | Qwen-VL | Qwen2-VL 2B、7B Instruct，Qwen2.5-VL 3B Instruct，以及 Qwen3-VL 4B Instruct（仅提供加载配置） |
| 图文 | LLaVA、BLIP-2 | LLaVA 1.5 7B，以及 BLIP-2 OPT-2.7B（绑定 MM-IKE） |

这些条目表示检查点配置。运行前请核对方法要求的层映射及图文模型绑定。[模型 YAML](configs/model) · [编辑兼容矩阵](configs/extensions/edit_model_matrix.yaml)

</details>

<a id="datasets"></a>

<details><summary>84 份数据配置，按操作与输入查看</summary>

| 操作或用途 | 数据集与输入 | 使用范围 |
|---|---|---|
| 注入事实和指令 | WikiDYK、Alpaca、WikiHow、GSM8K、PRM800K、UltraFeedback | 事实问答、指令、过程和推理。自定义记录可采用 Alpaca 或 ShareGPT 格式。 |
| 注入规则与评估推理 | RuleTaker、ProofWriter、FOLIO、CLUTRR、LogicBench | 使用本地整理的训练和评估划分。RuleArena 提供评估配置，含 Airline 子集。 |
| 注入后评估 | GSM8K、HellaSwag、SVAMP、MathQA、MATH-500、AMC23、TruthfulQA | 使用预先准备的推理与保持能力评估数据，部分配置用于结果分析。 |
| 文本编辑 | zsRE、CounterFact、LEME、AKEW（CounterFact、MQuAKE、WikiUpdate）、ELKEN、ConceptEdit、EditEvery、UnKEBench | 覆盖事实、事件、概念和长答案。UnKEBench 在这里指数据适配器。 |
| 文本遗忘 | TOFU、MUSE、WMDP | 使用各基准的遗忘集、保留集和评估协议。TOFU 另有独立的注入配方。 |
| 图文知识更新 | MLLMU-Bench、CLEAR（遗忘），MMEdit、VLKEB、MMKE-Bench（编辑数据），本地图文记录（注入） | MMEdit 包含问答和图像描述，MMKE-Bench 包含视觉实体、视觉语义和用户特定子集。运行前可查对应的方法绑定。 |
| 自定义数据 | 标准化 JSON/JSONL、CSV 和 TXT 导入 | 提供当前操作的目标和独立评估问题。图文注入还需提供可读取的图片。 |

同一基准可能有多份配置，分别代表不同切分、角色或格式。来源索引逐一链接每份 YAML。[数据来源与配置](docs/links.md#dataset-configurations) · [评价协议](docs/evaluation.md)

</details>

<a id="webui-and-agents"></a>

## WebUI 与 Agent

```bash
(cd webui/frontend && npm ci && npm run build)
know-surgery serve
```

打开 `http://127.0.0.1:7860` 可预览配方、执行任务，并检查逐例预测及副作用。发布镜像中包含构建好的工作台。

![Know-Surgery workbench](assets/workbench-overview.png)

在 Codex 或 Claude Code 中可以直接说：“用 GPT-2 和 FT 预览一次 CounterFact 编辑，列出所需数据和局部性探针。”仓库内置 19 个英文 Skills。CLI 可将它们导出到兼容源码工作区，也可调用已配置服务商的内置 Agent。

```bash
know-surgery export-skills --output .
know-surgery agent --root . --provider openai --intent "Preview one GPT-2 CounterFact edit"
```

[WebUI 指南](webui/README.md) · [Agent 服务商与 Skills](docs/agent_mode.md)

### 项目结构

```text
src/know_surgery/        CLI, Python API, preflight
src/{model,data,trainer,evals}/
configs/{model,data,trainer,experiment,eval}/
webui/{backend,frontend}/
.claude/skills/           Codex and Claude Code
docs/                    Tutorials and reference
```

Know-Surgery 基于 OpenUnlearning，整合了原论文的编辑方法。以下相关工具包也为代码和文档的组织提供了参考。 [OpenUnlearning](https://github.com/locuslab/open-unlearning) · [EasyEdit](https://github.com/zjunlp/EasyEdit) · [Open-MMUnlearning](https://github.com/JunkaiChen1/Open-MMunlearning) · [TSFLab](https://github.com/D2I-Group/TSFLab) · [AgentDebugX](https://github.com/AgentDebugX/AgentDebugX) · [Third-party notices](THIRD_PARTY_NOTICES.md)

<a id="citation"></a>

## 引用

作者为 Mingxuan Liu、Pengfei Cao、Zhuoran Jin、Kang Liu、Jun Zhao，单位为中科院自动化所与中国科学院大学。稿件的会议和 arXiv 标识待更新；目前可用仓库地址引用。

```bibtex
@misc{liu2026knowsurgery,
  title = {Know-Surgery: A Unified and Extensible Toolkit for Knowledge Updates in Language and Multimodal Models},
  author = {Liu, Mingxuan and Cao, Pengfei and Jin, Zhuoran and Liu, Kang and Zhao, Jun},
  year = {2026},
  url = {https://github.com/MingxuanLiu147/know-surgery}
}
```
