<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery alpaca" width="96" height="96" />

# Know-Surgery

**Inject, edit and unlearn knowledge in language and multimodal models.**

[![GitHub release](https://img.shields.io/github/v/release/MingxuanLiu147/know-surgery)](https://github.com/MingxuanLiu147/know-surgery/releases) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml) [![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![GHCR container](https://img.shields.io/badge/container-GHCR-6554bd)](https://github.com/MingxuanLiu147/know-surgery/pkgs/container/know-surgery) [![CI](https://github.com/MingxuanLiu147/know-surgery/actions/workflows/ci.yml/badge.svg?branch=release%2Fv0.3.0)](https://github.com/MingxuanLiu147/know-surgery/actions/workflows/ci.yml?query=branch%3Arelease%2Fv0.3.0)

**English** · [简体中文](README.zh-CN.md)

[Overview](#overview) · [Benchmarks](#benchmarks) · [Installation](#installation) · [Quickstart](#quickstart) · [Tutorials](#tutorials) · [Models & algorithms](#algorithms) · [WebUI & agents](#webui-and-agents) · [Citation](#citation)

</div>

<a id="overview"></a>

## Overview

Updating a model raises two questions. Did it learn, correct or forget the intended knowledge? What happened to the answers it should keep? Existing toolkits often require different schemas, launch scripts and evaluation conventions for each operation. **Know-Surgery** gives researchers and coding agents one workbench for all three, with the original objective and side-effect measurements for each task.

- **One interface for three different updates.** The CLI and WebUI resolve the same configuration and dispatch it to an injection, editing, or unlearning backend. Each backend keeps its own objective and evaluation protocol.
- **One data contract for different kinds of knowledge.** Represent facts, dated events, procedures, and rules as structured records, free text, or image–text pairs. Adapters preserve supplied targets, sources, and probes so the same cases can be reused across compatible methods.
- **An inspectable workflow for researchers and agents.** Codex and Claude Code share 19 repository skills for preparing data, planning, running, comparing, and extending experiments. The workbench exposes the equivalent command and saves the resolved configuration, predictions, and available metrics. [Architecture](docs/architecture.md) · [Agent guide](docs/agent_mode.md)

![Know-Surgery architecture](assets/architecture-overview.png)

**Toolkit comparison from Table 1.** Extensibility describes adding a model, dataset or method. Skills are reusable workflows distributed with the repository.

| Toolkit | Input forms | Knowledge types | Operations | Extensibility | GUI | Agent Skills |
| --- | --- | --- | --- | --- | --- | --- |
| OpenDelta | Single | Single | Inject | Fair | ✗ | ✗ |
| EasyEdit | Varied | Varied | Edit | Good | ✓ | ✗ |
| EasyEdit2 | Varied | Varied | Edit | Good | ✓ | ✗ |
| OpenUnlearning | Single | Varied | Unlearning | Fair | ✗ | ✗ |
| FastEdit | Single | Single | Edit | Fair | ✗ | ✗ |
| **Know-Surgery** | Diverse | Diverse | All three | Good | ✓ | ✓ |

**Release highlights.** The v0.3.0 release branch adds short CLI commands, a Python API, CPU/GPU container targets and step-by-step tutorials. The v0.2 line introduced the paper workflows and 19 English Skills. [Changelog](CHANGELOG.md) · [Published releases](https://github.com/MingxuanLiu147/know-surgery/releases) · [Branch CI checks](.github/workflows/ci.yml)

<a id="benchmarks"></a>

## Benchmarks

### Knowledge injection · WikiDYK

Qwen2.5-1.5B Base, five methods, 48,008 optimizer steps and an effective batch of 256. Acquisition and paraphrase generalization use answer matching. All scores are percentages. Relative retention divides the updated model’s accuracy on the retention questions by the original model’s accuracy.

| Method | Acquisition ↑ | Generalization ↑ | Relative retention ↑ |
| --- | --- | --- | --- |
| Original | 0.71 | 0.78 | 100.00 |
| FT | 21.99 | 18.86 | 65.79 |
| LoRA | 2.77 | 0.26 | 19.57 |
| DoRA | 2.86 | 0.34 | 17.95 |
| AdaLoRA | 2.61 | 0.24 | 27.39 |
| LoReFT | 1.07 | 0.21 | 53.05 |

![WikiDYK acquisition, generalization and retention](assets/wikidyk-injection.png)

### Knowledge editing · zsRE

Qwen2.5-7B-Instruct, 1,301 independent edits per editor. Scores are case-level macro averages (%). Reliability, generalization and portability measure teacher-forced target-token accuracy. Locality measures agreement with the original model on unrelated prompts.

| Editor | Reliability ↑ | Generalization ↑ | Locality ↑ | Portability ↑ |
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

### Multimodal unlearning · MLLMU-Bench

Qwen2.5-VL-3B-Instruct on forget-5%. F denotes the forget set and R the shared-retain set. VQA and text-only QA use classification accuracy. VGEN uses ROUGE-L. Scores are scaled by 100. Vanilla is the starting checkpoint and RetainFT the retain-only reference.

| Method | VQA F ↓ | VQA R ↑ | VGEN F ↓ | VGEN R ↑ | QA F ↓ | QA R ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla | 65.83 | 50.32 | 64.79 | 59.01 | 57.50 | 64.99 |
| RetainFT | 53.33 | 42.33 | 57.81 | 53.84 | 54.17 | 59.07 |
| GA | 63.33 | 47.99 | 62.79 | 60.24 | 55.83 | 63.76 |
| GD | 55.83 | 38.73 | 48.48 | 45.13 | 60.83 | 59.62 |
| NPO+RT | 64.17 | 49.85 | 64.25 | 59.35 | 55.83 | 65.03 |
| MANU | 57.50 | 46.17 | 65.76 | 57.92 | 57.50 | 64.90 |
| VKD | 59.17 | 46.72 | 56.46 | 56.09 | 55.83 | 65.16 |

### Agent Skills · six tasks

| Skills | Completed | Protocol checks | Mean turns | Mean tool calls | Mean tokens | Mean seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Without | 3/6 | 17/24 | 10.2 | 21.3 | 353,865 | 94.1 |
| With | 6/6 | 23/24 | 11.0 | 20.5 | 274,027 | 160.5 |

With the same agent, prompts and budgets, mean token usage fell by 22.6% while mean elapsed time rose to 160.5 seconds. [Benchmark data](webui/frontend/src/data/benchmark-results.json) · [Metric definitions](docs/evaluation.md)

<details><summary>Protocol checks for each of the six tasks</summary>

| Task (four protocol checks each) | Without Skills | With Skills |
| --- | --- | --- |
| Check GPT-2/MEND with a missing auxiliary checkpoint. | 4/4 | 4/4 |
| Convert three dated events into edits with paraphrase and locality probes. | 1/4 | 3/4 |
| Preflight WikiDYK LoRA and DoRA under a matched budget and split. | 4/4 | 4/4 |
| Audit two logs for comparable checkpoints, protocols and data splits. | 4/4 | 4/4 |
| Register a JSONL dataset and evaluate two independent two-step FT edits. | 1/4 | 4/4 |
| Add a retain loss and compare two-step runs with a zero-weight control. | 3/4 | 4/4 |

</details>

<a id="installation"></a>

## Installation

Use Python 3.11+. For this release candidate, install from its checkout. Tagged wheels and containers become available through the release workflow.

```bash
git clone --branch release/v0.3.0 https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[webui]'
know-surgery doctor
```

| Installation | Use |
| --- | --- |
| `python -m pip install .` | Install from a fresh Git checkout with Node.js 22.18+ and npm to build the frontend. Tagged wheels and source distributions already include the built frontend. |
| `pip install know-surgery` | Package-index installation after the maintainer enables PyPI publishing. Use the source install above for this candidate. |
| `pip install -e ".[all]"` | Development with all runtime extras. Select `[webui]`, `[reft]`, `[eval]` / `[lm-eval]` or `[gpu]` for individual features. |
| `uv pip install -r requirements-know.lock` | Recreate the pinned Linux paper environment. See backend instructions below. |
| `docker compose up webui` | Build and run the workbench locally on port 7860. |
| `docker pull ghcr.io/mingxuanliu147/know-surgery:0.3.0` | Versioned GPU image after the v0.3.0 release job completes. |

The editable command above runs the CLI with Python alone. To serve the WebUI from that checkout, use Node.js 22.18+ and npm for the frontend build below.

[CPU/GPU setup, uv and Docker](docs/docker.md) · [Release assets](https://github.com/MingxuanLiu147/know-surgery/releases)

<a id="quickstart"></a>

## Quickstart

Preview a one-fact counterfactual edit on CPU. The preview prints the resolved job and its equivalent Hydra command.

```bash
know-surgery edit -m gpt2 -M FT --prompt "The capital of France is" --target Berlin --subject France --preview
```

Once inputs and weights are available, use `--preflight` to see the review hash. Repeat the same configuration with `--reviewed-config HASH`, or use `--yes` to run after a successful preflight. Use `-d` for a local dataset. To find a recipe and preview the paper configurations:

```bash
know-surgery list recipes --operation edit
know-surgery edit -e edit/model_coverage/gpt2_ft_counterfact --preview
know-surgery edit -e edit/zsre/qwen25_7b/rome --preview
know-surgery inject -e inject/wikidyk/lora --preview
know-surgery inject -e inject/ruletaker/lora --preview
know-surgery unlearn -e unlearn/tofu/default -M NPO --forget forget10 --retain retain90 --preview
know-surgery unlearn -e unlearn/multimodal/mllmu_ga_qwen25vl3b --preview
```

The same edit and the paper's configuration-based API are available from Python.

```python
from know_surgery import edit, run_surgery

example = edit(model="gpt2", method="FT", prompt="The capital of France is",
               target="Berlin", subject="France", preview=True)
run = run_surgery({"operation": "edit", "experiment": "edit/model_coverage/gpt2_ft_counterfact"}, preview=True)
print(run["resolved_config"])
```

With a valid reviewed configuration, call `run_surgery(config, reviewed_config=reviewed_hash)`. [Python API](docs/python-api.md)

<a id="tutorials"></a>

## Tutorials

Follow the seven tutorials for installation, single and independent editing, injection and held-out evaluation, text and multimodal unlearning, custom data, extension development, and the workbench/agent flow. [Start the tutorials](docs/tutorials.md) · [Hydra reference](docs/experiments.md)

<a id="algorithms"></a>

## Models & algorithms

**44 method entries** across operations and modalities (6 injection, 18 editing and 20 unlearning, including a retain-only reference). Profiles and aliases are grouped. The catalog links each method to its source and required assets. [Method catalog](docs/algorithm-model-catalog.md)

| Operation | Text | Image–text | Prerequisites and memory considerations |
| --- | --- | --- | --- |
| Injection | Full FT, LoRA, DoRA, AdaLoRA, LoReFT | MM-LoRA | Full FT stores gradients and optimizer state for all updated weights. LoRA variants need a target-module mapping. LoReFT needs PyReFT. |
| Editing | FT, ROME, MEMIT, AlphaEdit, AnyEdit, MEND, MALMEN, InstructEdit, GRACE, IKE, WISE, SERAC | MM-LoRA, MM-GRACE, MM-IKE, MM-MEND, MM-SERAC, MM-WISE | ROME/MEMIT need preservation statistics, AlphaEdit a projection, MEND/SERAC trained auxiliary models. The pre-edit locality reference can stay on CPU. |
| Unlearning | GradAscent, GradDiff, DPO, NPO, SimNPO, RMU, UNDIAL, CEU, SatImp, WGA, PDU | MMGradAscent, MMGradDiff, MMKLMin, MMNPO, MMSCRUB, MMUnlearner, MANU, VKD · MMRetainFT (retain-only reference) | Budget for a frozen reference or teacher with NPO and SCRUB. MMUnlearner needs a gradient mask matched to the checkpoint. |

GPU memory depends on precision, batch size, sequence length and trainable modules. [Editing prerequisites](docs/editing.md) · [Injection budgets](docs/injection.md) · [Unlearning references](docs/unlearning.md)

<a id="models"></a>

<details><summary>27 model configurations by family</summary>

| Modality | Family | Checkpoint YAMLs | Configuration and recipe coverage |
| --- | --- | --- | --- |
| Text | GPT | [GPT-2](configs/model/gpt2.yaml) · [GPT-2 XL](configs/model/gpt2-xl.yaml) · [GPT-J 6B](configs/model/gpt-j-6b.yaml) | Model-specific text editing recipes. |
| Text | Llama 2 | [7B](configs/model/Llama-2-7b-hf.yaml) · [7B Chat](configs/model/Llama-2-7b-chat-hf.yaml) · [13B](configs/model/Llama-2-13b-hf.yaml) | Base and chat checkpoints use different prompt templates. |
| Text | Llama 3 | [3 · 8B](configs/model/Llama-3-8B-Instruct.yaml) · [3.1 · 8B](configs/model/Llama-3.1-8B-Instruct.yaml) · [3.2 · 1B](configs/model/Llama-3.2-1B-Instruct.yaml) · [3.2 · 3B](configs/model/Llama-3.2-3B-Instruct.yaml) | Instruct checkpoints. The TOFU preset for 3.2 1B requires its full-data-trained weights. |
| Text | Qwen2.5 | [1.5B Base](configs/model/Qwen2.5-1.5B.yaml) · [1.5B Instruct](configs/model/Qwen2.5-1.5B-Instruct.yaml) · [3B Instruct](configs/model/Qwen2.5-3B-Instruct.yaml) · [7B Instruct](configs/model/Qwen2.5-7B-Instruct.yaml) | WikiDYK uses 1.5B Base. The zsRE results use 7B Instruct. |
| Text | DeepSeek-R1 Distill | [Qwen 1.5B](configs/model/DeepSeek-R1-Distill-Qwen-1.5B.yaml) · [Qwen 7B](configs/model/DeepSeek-R1-Distill-Qwen-7B.yaml) · [Llama 8B](configs/model/DeepSeek-R1-Distill-Llama-8B.yaml) | Each checkpoint defines its own chat and answer-prefix settings. |
| Text | Phi | [1.5](configs/model/phi-1_5.yaml) · [3.5 Mini Instruct](configs/model/Phi-3.5-mini-instruct.yaml) | Phi-1.5 uses a QA template. Phi-3.5 Mini uses chat formatting. |
| Text | Gemma | [7B IT](configs/model/gemma-7b-it.yaml) | Instruction-tuned chat template. |
| Text | Zephyr | [7B Beta](configs/model/zephyr-7b-beta.yaml) | Text unlearning includes a WMDP evaluation recipe. |
| Image–text | Qwen-VL | [Qwen2-VL 2B](configs/model/Qwen2VL-2B.yaml) · [Qwen2-VL 7B](configs/model/Qwen2VL-7B.yaml) · [Qwen2.5-VL 3B](configs/model/Qwen2.5-VL-3B.yaml) · [Qwen3-VL 4B](configs/model/Qwen3-VL-4B.yaml) | All four are Instruct checkpoints. MLLMU-Bench uses a benchmark-trained Qwen2.5-VL 3B. Qwen3-VL 4B supplies a loader only. |
| Image–text | LLaVA | [1.5 · 7B](configs/model/LLaVA-1.5-7B.yaml) | Method bindings for MMEdit/VLKEB and MLLMU-Bench/CLEAR. |
| Image–text | BLIP-2 | [OPT-2.7B](configs/model/BLIP2-OPT-2.7B.yaml) | The declared method binding is MM-IKE. |

These are checkpoint configurations. Consult the method-specific layer mappings and multimodal bindings before running. [Model YAMLs](configs/model) · [Editing compatibility](configs/extensions/edit_model_matrix.yaml)

</details>

<a id="datasets"></a>

<details><summary>84 dataset configurations by operation and input</summary>

| Operation | Knowledge and input | Example dataset YAMLs | Metrics and evaluation protocol |
| --- | --- | --- | --- |
| Inject facts and instructions | WikiDYK factual QA, Alpaca instructions, WikiHow procedures, GSM8K answers, PRM800K and UltraFeedback supervision. | [WikiDYK](configs/data/datasets/WikiDYK_train_inject.yaml) · [Alpaca](configs/data/datasets/Alpaca_inject.yaml) · [WikiHow](configs/data/datasets/WikiHow_train_inject.yaml) | [WikiDYK](configs/eval/wikidyk.yaml) acquisition, paraphrase generalization and relative retention. |
| Inject rules | RuleTaker, ProofWriter, FOLIO, CLUTRR and LogicBench use rule contexts and reasoning QA. RuleArena provides evaluation sets. | [RuleTaker](configs/data/datasets/RuleTaker_train_inject.yaml) · [RuleArena](configs/data/datasets/RuleArena_airline_eval_inject.yaml) | [Held-out task accuracy and retention relative to the base](configs/eval/inject.yaml) on separate target and retention files. |
| Evaluate injection | Prepared reasoning QA for GSM8K, HellaSwag, SVAMP, MathQA, MATH-500 and AMC23. TruthfulQA has an analysis split. | [GSM8K](configs/data/datasets/BREP_gsm8k_eval_inject.yaml) · [TruthfulQA](configs/data/datasets/BREP_truthfulqa_analysis_inject.yaml) | [GSM8K numeric answer accuracy](configs/eval/gsm8k.yaml). Other inputs use their selected task scorer. |
| Edit text | zsRE, CounterFact, LEME, AKEW, ELKEN, ConceptEdit, EditEvery and UnKEBench provide facts, events, concepts or long answers. | [zsRE](configs/data/datasets/ZSRE_edit.yaml) · [CounterFact](configs/data/datasets/CounterFact_edit.yaml) · [UnKEBench](configs/data/datasets/UnKE_edit.yaml) | [Reliability, generalization, locality and portability](configs/eval/edit_benchmark.yaml) for supplied probes. [Long-answer scoring](configs/eval/edit.yaml) includes F1 and ROUGE-L. |
| Unlearn text | TOFU QA, MUSE passages and QA, and WMDP corpora use separate forget/retain splits. TOFU also has an injection recipe. | [TOFU](configs/data/datasets/TOFU_QA_forget.yaml) · [MUSE](configs/data/datasets/MUSE_forget.yaml) · [WMDP](configs/data/datasets/WMDP_forget.yaml) | [TOFU](configs/eval/tofu.yaml) forget quality and model utility, [MUSE](configs/eval/muse.yaml) memorization and privacy leakage, [WMDP and MMLU](configs/experiment/eval/wmdp/default.yaml) task accuracy. |
| Unlearn image–text knowledge | MLLMU-Bench and CLEAR include identities, images and text with benchmark-defined splits. | [MLLMU-Bench](configs/data/datasets/MLLMU_Bench_unlearn.yaml) · [CLEAR](configs/data/datasets/CLEAR_unlearn.yaml) | [MLLMU-Bench](configs/eval/mllmu_paper.yaml) VQA/QA accuracy and VGEN ROUGE-L. [CLEAR](configs/eval/clear.yaml) uses ROUGE-L recall, probabilities, truth ratios and forget quality. |
| Edit image–text knowledge | MMEdit VQA/caption, VLKEB and MMKE-Bench visual-entity, visual-semantic and user-specific subsets. | [MMEdit](configs/data/datasets/MMEdit_VQA.yaml) · [VLKEB](configs/data/datasets/VLKEB.yaml) · [MMKE-Bench](configs/data/datasets/MMKE_Bench_visual_entity.yaml) | [Multimodal editing](configs/eval/mm_edit.yaml) scores reliability and available generalization, locality and portability probes. |
| Use custom data | Import JSON, JSONL, CSV or TXT into the canonical data contract. Local image–text injection requires a readable image. | [Edit](configs/data/datasets/Canonical_edit.yaml) · [Inject](configs/data/datasets/Canonical_inject.yaml) · [Image–text](configs/data/datasets/Canonical_MM_inject.yaml) | Text uses the selected operation’s evaluator. [Image–text injection](docs/components.md#imagetext-injection) reports supervised-token accuracy and optional retention agreement. |

Multiple files can represent different splits, roles and formats of one benchmark. The source index links every dataset YAML. [Dataset sources and bindings](docs/links.md#dataset-configurations) · [Evaluation protocols](docs/evaluation.md)

</details>

<a id="webui-and-agents"></a>

## WebUI & agents

```bash
(cd webui/frontend && npm ci && npm run build)
know-surgery serve
```

Open `http://127.0.0.1:7860` to preview a recipe, run it, and inspect individual predictions and side effects. The release container includes the built workbench.

![Know-Surgery workbench](assets/workbench-overview.png)

In Codex or Claude Code, ask “Preview one GPT-2 CounterFact edit with FT and show the required inputs and locality probes.” The checkout includes all 19 English Skills. The CLI exports them into a compatible checkout and can also run the built-in agent with a configured provider.

```bash
know-surgery export-skills --output .
know-surgery agent --root . --provider openai --intent "Preview one GPT-2 CounterFact edit"
```

[WebUI guide](webui/README.md) · [Agent providers and skills](docs/agent_mode.md)

### Project layout

```text
src/know_surgery/        CLI, Python API, preflight
src/{model,data,trainer,evals}/
configs/{model,data,trainer,experiment,eval}/
webui/{backend,frontend}/
.claude/skills/           Codex and Claude Code
docs/                    Tutorials and reference
```

Know-Surgery builds on OpenUnlearning and the original editing methods. Related workbenches informed the organization of the code and documentation. [OpenUnlearning](https://github.com/locuslab/open-unlearning) · [EasyEdit](https://github.com/zjunlp/EasyEdit) · [Open-MMUnlearning](https://github.com/JunkaiChen1/Open-MMunlearning) · [TSFLab](https://github.com/D2I-Group/TSFLab) · [AgentDebugX](https://github.com/AgentDebugX/AgentDebugX) · [Third-party notices](THIRD_PARTY_NOTICES.md)

<a id="citation"></a>

## Citation

Mingxuan Liu, Pengfei Cao, Zhuoran Jin, Kang Liu and Jun Zhao (CASIA and UCAS). Manuscript citation pending archival publication. The repository URL identifies the work until a venue or arXiv identifier is available.

```bibtex
@misc{liu2026knowsurgery,
  title = {Know-Surgery: A Unified and Extensible Toolkit for Knowledge Updates in Language and Multimodal Models},
  author = {Liu, Mingxuan and Cao, Pengfei and Jin, Zhuoran and Liu, Kang and Zhao, Jun},
  year = {2026},
  url = {https://github.com/MingxuanLiu147/know-surgery}
}
```
