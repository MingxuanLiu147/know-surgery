<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery alpaca" width="100" height="100" />

# Know-Surgery

**A Unified and Extensible Toolkit for Knowledge Updates in Language and Multimodal Models**

**English** · [简体中文](README.zh-CN.md)

[Quickstart](#quickstart) · [Models](#models) · [Algorithms](#algorithms) · [Datasets](#datasets) · [WebUI and agents](#webui-and-agents) · [Documentation](docs/README.md)

</div>

A model may need to learn a new fact, correct an outdated answer, or forget selected information. Each update raises a second question. What happens to the knowledge the model should keep? **Know-Surgery** lets researchers and coding agents run all three operations through the same workbench and measure the intended change alongside its side effects.

## Research contributions

- **One interface for three different updates.** The CLI and WebUI resolve the same configuration and dispatch it to an injection, editing, or unlearning backend. Each backend keeps its own objective and evaluation protocol.
- **One data contract for different kinds of knowledge.** Represent facts, dated events, procedures, and rules as structured records, free text, or image–text pairs. Adapters preserve supplied targets, sources, and probes so the same cases can be reused across compatible methods.
- **An inspectable workflow for researchers and agents.** Codex and Claude Code share 19 repository skills for preparing data, planning, running, comparing, and extending experiments. The workbench exposes the equivalent command and saves the resolved configuration, predictions, and available metrics. [Architecture](docs/architecture.md) · [Agent guide](docs/agent_mode.md)

## Evaluated in the paper

| Operation | Benchmark and model | What the experiment measures |
|---|---|---|
| [Inject](docs/injection.md) | WikiDYK · Qwen2.5-1.5B Base · 5 methods | Acquisition of new facts, transfer to paraphrases, and retention relative to the base model |
| [Edit](docs/editing.md) | zsRE · Qwen2.5-7B-Instruct · 8 editors, 1,301 independent edits | Reliability, paraphrase generalization, locality, and portability |
| [Unlearn](docs/unlearning.md) | MLLMU-Bench · Qwen2.5-VL-3B-Instruct · 5 methods, forget-5% | Forget and shared-retain performance on visual QA, visual generation, and text-only QA |

For example, on zsRE, FT reached 100.00% reliability and 89.65% locality. IKE had the highest portability (72.44%) and 36.55% locality. The WebUI includes the paper's benchmark summaries alongside a separate view for your own runs. [Benchmark data](webui/frontend/src/data/benchmark-results.json) · [Metric definitions](docs/evaluation.md)

In the paper's six-task coding-agent case study, the same agent completed 3 of 6 tasks without the skills and 6 of 6 with them. Mean token usage fell by 22.6% and mean elapsed time rose from 94.1 to 160.5 seconds.

![The zsRE results view compares reliability and locality for eight editors](assets/benchmark-comparison.png)

## Quickstart

From a checkout of `main`, use Python 3.11 or later. The following commands install the toolkit and preview a one-case editing configuration. The preview runs without model weights or a GPU.

```bash
git clone https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[webui]"
know-surgery operation=edit experiment=edit/model_coverage/gpt2_ft_counterfact \
  task_name=first_edit max_edits=1 --cfg job
```

For a model run, supply the checkpoint, dataset and any method-specific assets. Use `--preflight` to get the review hash, then run the same configuration with `--reviewed-config HASH`. Optional dependencies, the pinned uv environment, and the container are documented in the installation guide. [Run configuration](docs/experiments.md) · [uv and Docker](docs/docker.md)

## Models

The release ships **27 model configurations**. Choose a checkpoint first, then check the editor's layer mapping or the vision–language binding for the intended method. [Model YAML files](configs/model) · [Model–method details](docs/algorithm-model-catalog.md#models)

| Modality | Family | Configured checkpoints |
|---|---|---|
| Text | GPT | GPT-2, GPT-2 XL, GPT-J 6B |
| Text | Llama | Llama 2 7B, 7B Chat, 13B · Llama 3 8B Instruct · Llama 3.1 8B Instruct · Llama 3.2 1B and 3B Instruct |
| Text | Qwen2.5 | 1.5B Base · 1.5B, 3B, 7B Instruct |
| Text | DeepSeek-R1 Distill | Qwen 1.5B and 7B · Llama 8B |
| Text | Phi, Gemma, Zephyr | Phi-1.5, Phi-3.5 Mini Instruct · Gemma 7B IT · Zephyr 7B Beta |
| Image–text | Qwen-VL | Qwen2-VL 2B and 7B Instruct · Qwen2.5-VL 3B Instruct · Qwen3-VL 4B Instruct (loader configuration only) |
| Image–text | LLaVA, BLIP-2 | LLaVA 1.5 7B · BLIP-2 OPT-2.7B (MM-IKE binding) |

## Algorithms

The catalog contains **44 entries** when counted by operation and modality, covering 6 injection, 18 editing, and 20 unlearning entries (including the retain-only reference). Aliases and implementation profiles share one entry. The detailed catalog links each method to its configuration, implementation, and prerequisites. [Algorithm catalog](docs/algorithm-model-catalog.md) · [Multimodal method bindings](src/mm_registry.py)

| Operation | Text | Image–text |
|---|---|---|
| Injection | Full FT, LoRA, DoRA, AdaLoRA, LoReFT | MM-LoRA |
| Editing | FT, ROME, MEMIT, AlphaEdit, AnyEdit, MEND, MALMEN, InstructEdit, GRACE, IKE, WISE, SERAC | MM-LoRA, MM-GRACE, MM-IKE, MM-MEND, MM-SERAC, MM-WISE |
| Unlearning | GradAscent, GradDiff, DPO, NPO, SimNPO, RMU, UNDIAL, CEU, SatImp, WGA, PDU | MMGradAscent, MMGradDiff, MMKLMin, MMNPO (NPO+RT on MLLMU/Qwen2.5-VL-3B), MMSCRUB, MMUnlearner, MANU, VKD · MMRetainFT (retain-only reference) |

ROME, MEMIT, and AlphaEdit include explicit reference profiles. AnyEdit provides MEMIT and AlphaEdit backends. Editors such as MEND and SERAC require compatible trained auxiliary networks. [Editing prerequisites](docs/editing.md)

## Datasets

The **84 dataset configurations** include separate splits, roles, and input formats for the same benchmark. Model weights, benchmark files, and auxiliary checkpoints are obtained separately. [Dataset YAML files](configs/data/datasets) · [Custom data and field mappings](docs/components.md)

| Operation or role | Datasets and inputs | Coverage |
|---|---|---|
| Inject facts and instructions | WikiDYK, Alpaca, WikiHow, GSM8K, PRM800K, UltraFeedback | Factual QA, instruction following, procedures, and reasoning. Custom records can use Alpaca or ShareGPT format. |
| Inject rules and evaluate reasoning | RuleTaker, ProofWriter, FOLIO, CLUTRR, LogicBench | Locally prepared training and evaluation splits. RuleArena has evaluation presets, including Airline. |
| Evaluate injection | GSM8K, HellaSwag, SVAMP, MathQA, MATH-500, AMC23, TruthfulQA | Prepared reasoning and retention inputs, including analysis-only sets. |
| Edit text | zsRE, CounterFact, LEME, AKEW (CounterFact, MQuAKE, WikiUpdate), ELKEN, ConceptEdit, EditEvery, UnKEBench | Facts, events, concepts, and long-form answers. UnKEBench is a dataset adapter. |
| Unlearn text | TOFU, MUSE, WMDP | Forget and retain sets with benchmark-specific evaluation. TOFU also has a separate injection recipe. |
| Update image–text knowledge | MLLMU-Bench, CLEAR (unlearning) · MMEdit, VLKEB, MMKE-Bench (editing data) · local image–text records (injection) | MMEdit has VQA and caption inputs. MMKE-Bench has visual-entity, visual-semantic, and user-specific subsets. Check the method binding before running. |
| Use your own data | Canonical JSON/JSONL, CSV, and TXT imports | Supply the operation-specific target and held-out probes. Local image–text injection also requires readable images. |

## WebUI and agents

Build the frontend and start the API from the repository root.

```bash
(cd webui/frontend && npm ci && npm run build)
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

Open [the local workbench](http://127.0.0.1:17860). Select a recipe, inspect its command and inputs, then view individual answers and aggregate metrics. [WebUI guide](webui/README.md)

Try this request from a checkout opened in Codex or Claude Code.

> Preview one CounterFact edit with GPT-2 and FT. Show me the input fields, the resolved command, and how locality would be scored.

The built-in agent also accepts natural-language requests via the CLI. Set the provider's API key on the server. [19 shared skills](.claude/skills) · [Agent CLI and providers](docs/agent_mode.md)

## Project and attribution

| To find | Go to |
|---|---|
| CLI, data adapters, trainers, evaluators | [Source](src) |
| Model, dataset, method and experiment presets | [Configurations](configs) |
| Example records and operation guides | [Examples](demos) · [Documentation](docs/README.md) |

Know-Surgery builds on OpenUnlearning and draws on EasyEdit and the original editing methods. Related workbenches include Open-MMUnlearning for multimodal unlearning and TSFLab (formerly ModernTSF) for agent-driven forecasting research. [OpenUnlearning](https://github.com/locuslab/open-unlearning) · [EasyEdit](https://github.com/zjunlp/EasyEdit) · [Open-MMUnlearning](https://github.com/JunkaiChen1/Open-MMunlearning) · [TSFLab](https://github.com/D2I-Group/TSFLab)

Project code is distributed under the MIT license. Cite the original methods and datasets you use and check their individual terms. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
