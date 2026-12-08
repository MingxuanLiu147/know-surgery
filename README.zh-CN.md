<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery 羊驼标志" width="100" height="100" />

# Know-Surgery

**面向语言模型和多模态模型的统一、可扩展知识更新工具包**

[English](README.md) · **简体中文**

[快速开始](#快速开始) · [模型](#模型) · [算法](#算法) · [数据集](#数据集) · [WebUI 与 Agent](#webui-与-agent) · [使用文档](docs/README.md)

</div>

模型可能需要学会一条新事实、纠正一个过时答案，或遗忘一组指定信息。除了目标答案，还需要检查模型原本应该保留的知识发生了什么变化。**Know-Surgery** 为研究者和编码 Agent 提供同一个工作台，分别执行知识注入、编辑和遗忘，同时观察目标知识的变化和对其他能力的影响。

## 论文贡献

- **三种更新，共用一个入口。** 命令行与 WebUI 读取同一份实验配置，分别调用注入、编辑和遗忘后端。每种操作保留自己的训练目标和评估协议。
- **不同类型的知识，共用一套数据字段。** 事实、带日期的事件、过程和规则可以表示成结构化记录、自由文本或图文样本。适配器保留已有的目标答案、来源和评估问题，便于在适用的方法之间复用同一组案例。
- **研究者和 Agent 都能检查实验过程。** Codex 和 Claude Code 共享 19 个英文 Skills，涵盖数据准备、实验规划、执行、比较与组件扩展。工作台展示等价命令，保存实际配置、预测和可用指标，便于逐例检查和复现。[系统架构](docs/architecture.md) · [Agent 指南](docs/agent_mode.md)

## 论文评测

| 操作 | 基准和模型 | 评测内容 |
|---|---|---|
| [知识注入](docs/injection.md) | WikiDYK · Qwen2.5-1.5B Base · 5 种方法 | 新事实习得、改写问题上的泛化、相对基础模型的能力保持 |
| [知识编辑](docs/editing.md) | zsRE · Qwen2.5-7B-Instruct · 8 种编辑器，1,301 个独立编辑案例 | 可靠性、改写泛化、局部性、迁移性 |
| [知识遗忘](docs/unlearning.md) | MLLMU-Bench · Qwen2.5-VL-3B-Instruct · 5 种方法，forget-5% | 分别在遗忘集和共享保留集上评估图文问答、图文生成和纯文本问答 |

例如，在 zsRE 上，FT 的可靠性为 100.00%，局部性为 89.65%。IKE 的迁移性最高（72.44%），局部性为 36.55%。在 WebUI 中可以浏览论文的基准结果，也可以切换到自己的运行记录。[基准数据](webui/frontend/src/data/benchmark-results.json) · [指标定义](docs/evaluation.md)

论文还比较了同一编码 Agent 完成六项工作流任务的表现。未使用 Skills 时完整完成 3 项，使用 Skills 时完整完成 6 项。平均 token 用量下降 22.6%，平均用时从 94.1 秒增加到 160.5 秒。

![工作台中的 zsRE 基准结果，对照八种编辑器的可靠性与局部性](assets/benchmark-comparison.png)

## 快速开始

使用 Python 3.11 或更高版本，从 `main` 安装。下面的命令会预览一次单案例编辑配置，无需准备模型权重或 GPU。

```bash
git clone https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[webui]"
know-surgery operation=edit experiment=edit/model_coverage/gpt2_ft_counterfact \
  task_name=first_edit max_edits=1 --cfg job
```

运行模型时，准备权重、数据和相应算法需要的资源。先用 `--preflight` 获取校验码，再用同一份配置加 `--reviewed-config HASH` 执行。可选依赖、锁定版本的 uv 环境和容器见安装文档。[实验配置](docs/experiments.md) · [uv 与 Docker](docs/docker.md)

## 模型

公开仓库提供 **27 个模型配置**。选定权重后，可按算法核对目标层，或查阅视觉语言模型已绑定的方法。[模型配置](configs/model) · [模型与方法适配说明](docs/algorithm-model-catalog.md#models)

| 模态 | 模型家族 | 已配置的模型 |
|---|---|---|
| 文本 | GPT | GPT-2、GPT-2 XL、GPT-J 6B |
| 文本 | Llama | Llama 2（7B、7B Chat、13B），Llama 3 和 3.1（8B Instruct），Llama 3.2（1B、3B Instruct） |
| 文本 | Qwen2.5 | 1.5B Base，以及 1.5B、3B、7B Instruct |
| 文本 | DeepSeek-R1 Distill | Qwen 1.5B、7B，以及 Llama 8B |
| 文本 | Phi、Gemma、Zephyr | Phi-1.5、Phi-3.5 Mini Instruct、Gemma 7B IT、Zephyr 7B Beta |
| 图文 | Qwen-VL | Qwen2-VL 2B、7B Instruct，Qwen2.5-VL 3B Instruct，以及 Qwen3-VL 4B Instruct（仅提供加载配置） |
| 图文 | LLaVA、BLIP-2 | LLaVA 1.5 7B，以及 BLIP-2 OPT-2.7B（绑定 MM-IKE） |

## 算法

按操作和模态统计，共 **44 项**，其中注入 6 项、编辑 18 项、遗忘 20 项（含保留集对照）。同一方法的别名和不同实现配置合并为一项。详细目录可直接打开每种方法的配置、源码和所需资源。[算法目录](docs/algorithm-model-catalog.md) · [图文方法适配表](src/mm_registry.py)

| 操作 | 文本 | 图文 |
|---|---|---|
| 注入 | Full FT、LoRA、DoRA、AdaLoRA、LoReFT | MM-LoRA |
| 编辑 | FT、ROME、MEMIT、AlphaEdit、AnyEdit、MEND、MALMEN、InstructEdit、GRACE、IKE、WISE、SERAC | MM-LoRA、MM-GRACE、MM-IKE、MM-MEND、MM-SERAC、MM-WISE |
| 遗忘 | GradAscent、GradDiff、DPO、NPO、SimNPO、RMU、UNDIAL、CEU、SatImp、WGA、PDU | MMGradAscent、MMGradDiff、MMKLMin、MMNPO（MLLMU 的 Qwen2.5-VL-3B 默认使用 NPO+RT）、MMSCRUB、MMUnlearner、MANU、VKD，以及仅用保留集训练的对照 MMRetainFT |

ROME、MEMIT 和 AlphaEdit 提供参考实现配置。AnyEdit 提供 MEMIT 和 AlphaEdit 两种后端。运行 MEND 或 SERAC 等编辑器，需要先准备与模型匹配的辅助网络权重。[编辑方法使用说明](docs/editing.md)

## 数据集

公开仓库提供 **84 份数据配置**，其中包括同一基准的不同划分、用途和输入格式。模型权重、基准原始数据和辅助网络权重需单独准备。[数据配置](configs/data/datasets) · [自定义数据与字段映射](docs/components.md)

| 操作或用途 | 数据集与输入 | 使用范围 |
|---|---|---|
| 注入事实和指令 | WikiDYK、Alpaca、WikiHow、GSM8K、PRM800K、UltraFeedback | 事实问答、指令、过程和推理。自定义记录可采用 Alpaca 或 ShareGPT 格式。 |
| 注入规则与评估推理 | RuleTaker、ProofWriter、FOLIO、CLUTRR、LogicBench | 使用本地整理的训练和评估划分。RuleArena 提供评估配置，含 Airline 子集。 |
| 注入后评估 | GSM8K、HellaSwag、SVAMP、MathQA、MATH-500、AMC23、TruthfulQA | 使用预先准备的推理与保持能力评估数据，部分配置用于结果分析。 |
| 文本编辑 | zsRE、CounterFact、LEME、AKEW（CounterFact、MQuAKE、WikiUpdate）、ELKEN、ConceptEdit、EditEvery、UnKEBench | 覆盖事实、事件、概念和长答案。UnKEBench 在这里指数据适配器。 |
| 文本遗忘 | TOFU、MUSE、WMDP | 使用各基准的遗忘集、保留集和评估协议。TOFU 另有独立的注入配方。 |
| 图文知识更新 | MLLMU-Bench、CLEAR（遗忘），MMEdit、VLKEB、MMKE-Bench（编辑数据），本地图文记录（注入） | MMEdit 包含问答和图像描述，MMKE-Bench 包含视觉实体、视觉语义和用户特定子集。运行前可查对应的方法绑定。 |
| 自定义数据 | 标准化 JSON/JSONL、CSV 和 TXT 导入 | 提供当前操作的目标和独立评估问题。图文注入还需提供可读取的图片。 |

## WebUI 与 Agent

在仓库根目录构建前端并启动服务。

```bash
(cd webui/frontend && npm ci && npm run build)
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

打开[本地工作台](http://127.0.0.1:17860)，选择实验配方，核对输入与等价命令，然后查看逐例回答及汇总指标。[WebUI 使用说明](webui/README.md)

在仓库目录中打开 Codex 或 Claude Code，可以直接使用下面的请求。

> 用 GPT-2 和 FT 预览一次 CounterFact 编辑。展示需要哪些输入、最终执行命令，以及怎样评估局部性。

内置 Agent 也支持通过命令行接收自然语言请求。服务商的 API 密钥在服务端设置。[19 个共享 Skills](.claude/skills) · [Agent 命令行与服务商设置](docs/agent_mode.md)

## 项目目录与来源

| 要找的内容 | 入口 |
|---|---|
| CLI、数据适配器、训练器、评估器 | [源码](src) |
| 模型、数据、方法和实验配方 | [配置](configs) |
| 示例数据和操作指南 | [示例](demos) · [使用文档](docs/README.md) |

Know-Surgery 基于 OpenUnlearning 扩展，编辑方法参考 EasyEdit 及各算法的原始实现。相关工作台还包括面向多模态遗忘的 Open-MMUnlearning，以及面向 Agent 时间序列研究的 TSFLab（原 ModernTSF）。[OpenUnlearning](https://github.com/locuslab/open-unlearning) · [EasyEdit](https://github.com/zjunlp/EasyEdit) · [Open-MMUnlearning](https://github.com/JunkaiChen1/Open-MMunlearning) · [TSFLab](https://github.com/D2I-Group/TSFLab)

项目代码采用 MIT 许可。使用时请引用实际采用的方法和数据集，并查阅各自的条款。[项目许可](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
