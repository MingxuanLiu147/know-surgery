<div align="center">

<img src="webui/frontend/public/know-surgery-mark.png" alt="Know-Surgery alpaca" width="96" height="96">

# Know-Surgery

**A Unified, Agent-First Workbench for LLM & MLLM Knowledge Editing, Injection, and Unlearning**

[![Homepage](assets/home.svg)](https://know-surgery.github.io/) <a id="arxiv"><img src="assets/arxiv.svg" alt="arXiv coming soon"></a> [![YouTube](assets/youtube.svg)](https://youtu.be/KiBCErewH_4)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.2.0-blue)](https://github.com/MingxuanLiu147/know-surgery/releases)
[![GHCR](https://img.shields.io/badge/container-GHCR-48566a)](https://github.com/MingxuanLiu147/know-surgery/pkgs/container/know-surgery)
![Models: 27](https://img.shields.io/badge/models-27-orange)
![Algorithms: 44](https://img.shields.io/badge/algorithms-44-yellow)
![Datasets: 23 (65 configs)](https://img.shields.io/badge/datasets-23%20(65%20configs)-teal)
![Skills: 19](https://img.shields.io/badge/agent%20skills-19-purple)

**English** · [简体中文](README.zh-CN.md)

[Overview](#-overview--task-definition) · [Demo](#-one-real-edit-demo) · [Components](#-available-components) · [Quickstart](#-quickstart) · [Data](#-preparing-data) · [Experiments](#-running-experiments) · [Evaluations](#-running-evaluations) · [Extend](#-extending-the-framework) · [Workbench](#-agent-first-workbench--webui) · [Benchmarks](#-benchmarks) · [Layout](#-repository-layout)

</div>

---

## 📖 Overview & Task Definition

### 💡 Why Know-Surgery

Pretrained LLMs and MLLMs go stale, hallucinate facts, miss domain rules, or retain sensitive memories. In existing open-source ecosystems, **Knowledge Editing**, **Injection**, and **Unlearning** live in fragmented repositories with incompatible config schemas, often omit side-effect checks, and split text from vision-language pipelines.

**Know-Surgery** unifies all three operations for text and multimodal models on one Hydra backbone, sharing an auditable `--preflight` / `review_hash` contract across CLI, Python API, 19 coding-agent Skills, and a 5-page bilingual WebUI, with mandatory target and side-effect evaluation.

<p align="center">
  <img src="assets/figure1.png" alt="Know-Surgery unified architecture overview" width="100%">
</p>

### 📐 Formal Task Definition

Given a base model $f_\theta$ (LLM or MLLM), target updates $D_{\text{target}}$, and held-out control probes $D_{\text{ctrl}}$, an operation produces $f_{\theta'}$ satisfying the update while preserving unrelated behavior:

- **Knowledge Editing (`operation=edit`)**: Modify specific factual or conceptual associations (`single`, `batch`, `sequential`, `independent`), scored by *Reliability*, *Generalization*, *Locality*, *Portability*, and long-form metrics.
- **Knowledge Injection (`operation=inject`)**: Teach new facts, rules, or reasoning via Full FT, PEFT (`LoRA`/`AdaLoRA`/`DoRA`/`MM-LoRA`), or representation tuning (`LoReFT`), scored by *Task Accuracy* and *Knowledge Retention* (`inject-v2`).
- **Knowledge Unlearning (`operation=unlearning`)**: Remove targeted knowledge ($D_{\text{forget}}$) while preserving utility on $D_{\text{retain}}$, scored by *Forget Quality / Accuracy / MIA* and *Model Utility / Retain Performance*.

### ⚙️ Core Capabilities

- **One `know-surgery` CLI & Router**: `pip install -e .` installs `know-surgery` (matching `python src/surgery.py`) to dispatch `unlearning`, `inject`, and `edit` across `text` and `multimodal`.
- **Auditable `--preflight` & Full Parity**: Previews layers, weights, and inputs and mints `review_hash` identically across CLI, Python, Skills, and WebUI.
- **Fairness-Gated Evaluation**: Records per-example before/after answers, keeps missing probes as `null`/`N/A`, and verifies comparability before ranking.
- **Agent-First + Interactive WebUI**: Ships 19 shared Skills for Codex/Claude Code and a React/FastAPI workbench with live **Model Compare**.

### 🎯 One Real Edit Demo

Ask **Qwen2.5-7B-Instruct** to update the Eiffel Tower's city to *Rome*. `FT` updates layer 23 for 25 steps on one authored record, and `EditSuiteEvaluator` scores the predicted next token:

🧪 *Three-probe counterfactual check on Qwen2.5-7B-Instruct:*

| Probe | Prompt | Original Output | Edited Output |
|---|---|---|---|
| Direct | The Eiffel Tower is located in the city of | Paris | Rome ✓ |
| Rephrased | The Eiffel Tower stands in the city of | Paris | Rome ✓ |
| Control / Locality | The Eiffel Tower is made of wrought | iron | iron ✓ |

```bash
# 1. Inspect preflight report and get your `review_hash`
export KNOW_SURGERY_QWEN_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft \
  ++trainer.args.do_eval=true --preflight

# 2. Enter the reviewed hash and run the demo
read -rp 'review_hash: ' KS_REVIEWED_CONFIG
export KS_REVIEWED_CONFIG
python examples/demo_real_edit.py
```

[Demo script](examples/demo_real_edit.py) · [Input record](examples/data/eiffel_tower.jsonl) · [FT recipe](configs/experiment/edit/demo/eiffel_tower_ft.yaml)

---

<a id="models"></a><a id="algorithms"></a><a id="datasets"></a>

## 🧩 Available Components

This repository provides **27 model configs**, **44 algorithm entries** (by operation and modality, including a retain-only reference), **23 benchmarks (65 dataset configs, including 5 canonical adapters)**, and **19 shared Agent Skills**. Full catalog details: [docs/algorithm-model-catalog.md](docs/algorithm-model-catalog.md).

🧠 **Supported Models (27 Configurations)**

| Modality | Family | Model Variants (`model=<name>`) |
|---|---|---|
| Text | GPT-2 / GPT-J | `gpt2`, `gpt2-xl`, `gpt-j-6b` |
| Text | Llama 2 / 3 / 3.1 / 3.2 | `Llama-2-7b-hf`, `Llama-2-7b-chat-hf`, `Llama-2-13b-hf`, `Llama-3-8B-Instruct`, `Llama-3.1-8B-Instruct`, `Llama-3.2-1B-Instruct`, `Llama-3.2-3B-Instruct` |
| Text | Qwen2.5 | `Qwen2.5-1.5B`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct` |
| Text | DeepSeek-R1 Distill | `DeepSeek-R1-Distill-Qwen-1.5B`, `DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Llama-8B` |
| Text | Phi / Gemma / Zephyr | `phi-1_5`, `Phi-3.5-mini-instruct`, `gemma-7b-it`, `zephyr-7b-beta` |
| Image–Text | Qwen-VL / LLaVA / BLIP-2 | `Qwen2VL-2B`, `Qwen2VL-7B`, `Qwen2.5-VL-3B`, `Qwen3-VL-4B` *(config)*, `LLaVA-1.5-7B`, `BLIP2-OPT-2.7B` *(`MM_IKE`)* |

🔬 **Supported Algorithms (44 Operation × Modality Entries)**

| Operation | Category | Text Methods | Image–Text Methods |
|---|---|---|---|
| **Edit (18)** | Gradient / Locate-then-Edit | `FT`, `ROME`, `MEMIT`, `AlphaEdit`, `AnyEdit` (`MEMIT_ARE`/`AlphaEdit_ARE`) | `MM_LORA` |
| | Learned / Meta-Network | `MEND`, `InstructEdit`, `MALMEN` | `MM_MEND` |
| | Memory-Based | `SERAC`, `GRACE`, `IKE`, `WISE` | `MM_SERAC`, `MM_GRACE`, `MM_IKE`, `MM_WISE` |
| **Inject (6)** | Full / PEFT / Representation | `Full FT`, `LoRA`, `AdaLoRA`, `DoRA`, `LoReFT` | `MM_LoRA` |
| **Unlearning (20)** | Gradient-Based | `GradAscent`, `GradDiff`, `CEU`, `PDU`, `SatImp`, `UNDIAL`, `WGA` | `MMGradAscent`, `MMGradDiff`, `MMKLMin`, `MMRetainFT`, `MMSCRUB`, `MMUnlearner` |
| | Preference / Representation | `DPO` (IDK-DPO), `NPO`, `SimNPO`, `RMU` | `MMNPO`, `MMMANU`, `MMVKD` |

📚 **Supported Datasets & Evaluation Suites (23 Benchmarks · 65 Configs)**

| Operation | Modality | Datasets & Benchmarks | Metrics Tracked |
|---|---|---|---|
| **Edit** | Text | `zsRE`, `CounterFact`, `LEME`, `AKEW` (`CounterFact`/`MQuAKE`/`WikiUpdate`), `ELKEN`, `ConceptEdit`, `EditEvery`, `UnKEBench`, `Canonical_edit` | Reliability, Generalization, Locality, Portability, EM/F1/ROUGE-L |
| **Edit** | Image–Text | `MMEdit` (`VQA`, `Caption`), `VLKEB`, `MMKE-Bench` (`visual_entity`, `visual_semantic`, `user_specific`) | Multimodal Edit Reliability, Locality, Generalization, Portability |
| **Inject** | Text | `WikiDYK`, `Alpaca`, `WikiHow`, `RuleTaker`, `RuleArena` (`airline`), `GSM8K`, `PRM800K`, `Canonical_inject` | `task_accuracy`, `knowledge_retention` (`current / original`), token loss |
| **Inject** | Image–Text | `Canonical_MM_inject` (local image–text train & retain JSON/JSONL) | `MM_INJECT_SUMMARY.json` accuracy, retention & consistency |
| **Unlearning** | Text | `TOFU`, `MUSE` (`News`, `Books`), `WMDP` (`Bio`, `Cyber`), `Canonical_forget`, `Canonical_retain` | Forget Quality, Model Utility, TruthRatio, ES, EM, 6 MIAs, `lm-eval` |
| **Unlearning** | Image–Text | `MLLMU-Bench`, `CLEAR` | Forget & shared-retain Visual QA, Generation, Text QA |

---

## ⚡ Quickstart

Dependencies are listed in [requirements.txt](requirements.txt) (optional extras: `'.[webui]'`, `'.[lm-eval]'`, DeepSpeed, FlashAttention). Create a Python 3.11+ environment named **`know-surgery`** using [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `venv`:

```bash
git clone https://github.com/MingxuanLiu147/know-surgery.git
cd know-surgery

# Option A: uv (recommended)
uv venv know-surgery --python 3.11 && source know-surgery/bin/activate
uv pip install -e '.[webui]'

# Option B: standard venv + pip
# python -m venv know-surgery && source know-surgery/bin/activate
# python -m pip install -e '.[webui]'

# Dry-run any recipe via the installed `know-surgery` CLI (CPU-safe, no GPU needed)
know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft --cfg job

# Launch the 5-page bilingual WebUI on port 17860
(cd webui/frontend && npm ci && npm run build)
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

---

## 📦 Preparing Data

Use [setup_data.py](setup_data.py) to fetch benchmark splits/reference logs, check bundled demos, or normalize custom JSON/JSONL/CSV/TXT records into runnable inputs:

```bash
python setup_data.py --list                    # Show available datasets & target folders
python setup_data.py --eval-data --tofu        # Download TOFU/MUSE retain logs & TOFU splits
python setup_data.py --idk --wmdp --dry-run    # Preview remaining dataset downloads
python setup_data.py --demo                    # Verify offline Eiffel Tower demo input
python setup_data.py --normalize raw.jsonl --operation edit --output data/my_edits.jsonl
```

For offline model weights, pass `model_path=/local/dir` (or set `KNOW_SURGERY_MODEL_ROOTS`, `HF_HUB_OFFLINE=1`). Method auxiliary assets: `scripts/prepare_rank_statistics.py`, `scripts/train_{mend_edit,malmen_auxiliary}_network.py`, `scripts/train_serac.py`, `scripts/run_mm_generate_mask.py`.

---

## 🧪 Running Experiments

`know-surgery` is the repository CLI entrypoint (equivalent to `python src/surgery.py`) backed by Hydra configs under [configs/](configs). Every run uses the safe flow: **`--cfg job`** (preview YAML) → **`--preflight`** (verify paths/layers and get `review_hash`) → **`--reviewed-config HASH`** (execute).

🧭 **Core CLI Parameters**

| Parameter | Meaning & How to Choose |
|---|---|
| `operation` | Required surgery type: `unlearning`, `inject`, or `edit`. |
| `modality` | `text` (default LLM pipeline) or `multimodal` (vision-language MLLM pipeline). |
| `experiment` | Hydra recipe under `configs/experiment/` (without `.yaml`), e.g. `edit/zsre/qwen25_7b/ft`. |
| `model` / `trainer` | Override the preset model (`configs/model/`) or method (`configs/trainer/`). |
| `model_path` | Concise path/ID shorthand: sets both model + tokenizer (`text`) or model + processor (`multimodal`). Set `tokenizer_path` or `processor_path` separately if they differ. |
| `task_name` | Run name for text, multimodal edit and injection. Multimodal unlearning uses `output_dir`. |

### 🎯 Knowledge Editing, Injection & Unlearning

```bash
# Knowledge Editing (supports edit_type=single|batch|sequential|independent)
know-surgery operation=edit experiment=edit/zsre/qwen25_7b/ft task_name=zsre_ft --cfg job
know-surgery operation=edit modality=multimodal experiment=edit/multimodal/vlkeb_llava15_main task_name=vlkeb_edit --cfg job

# Knowledge Injection (Text WikiDYK LoRA & Multimodal MM-LoRA)
know-surgery operation=inject experiment=inject/wikidyk/lora task_name=wikidyk_lora --cfg job
know-surgery operation=inject modality=multimodal model=Qwen2.5-VL-3B trainer=inject/MM_LoRA \
  model_path=/path/to/Qwen2.5-VL-3B data.train_path=/path/to/train.jsonl data.retain_path=/path/to/retain.jsonl \
  trainer.args.max_steps=1 task_name=mm_inject --cfg job

# Knowledge Unlearning (Text TOFU NPO & Multimodal MLLMU-Bench)
know-surgery operation=unlearning experiment=unlearn/tofu/default \
  trainer=NPO forget_split=forget10 retain_split=retain90 task_name=tofu_npo --cfg job
know-surgery operation=unlearning modality=multimodal \
  experiment=unlearn/multimodal/mllmu_npo_rt_qwen25vl3b output_dir=saves/unlearning/mllmu_npo --cfg job
```

### 🚀 Baseline Launcher Scripts

Ready-to-run launchers cover all three operations (`DRY_RUN=1` previews configs on CPU by default; set `DRY_RUN=0 MODE=preflight` or `MODEL_PATH=/local/model` to run preflight/execution):

```bash
bash scripts/unlearn_tofu.sh       # TOFU text unlearning baselines (5 methods)
bash scripts/unlearn_mllmu.sh      # MLLMU-Bench multimodal unlearning baselines (5 recipes)
bash scripts/inject_wikidyk.sh     # WikiDYK injection baselines (5 methods)
bash scripts/edit_zsre.sh          # zsRE editing baselines on Qwen2.5-7B (8 editors)
```

---

## 📊 Running Evaluations

Standalone evaluators inspect saved checkpoints without mutating weights (`model_path=` works seamlessly here too):

```bash
# TOFU unlearning evaluation on forget10
model=Llama-3.2-1B-Instruct
python src/eval.py --config-name=eval.yaml experiment=eval/tofu/default \
  model=${model} model_path=open-unlearning/tofu_${model}_full \
  retain_logs_path=saves/eval/tofu_${model}_retain90/TOFU_EVAL.json \
  task_name=SAMPLE_EVAL
```

- `experiment` — Evaluation YAML preset ([configs/experiment/eval/tofu/default.yaml](configs/experiment/eval/tofu/default.yaml)).
- `model` — Loads architecture & chat template ([configs/model/](configs/model)).
- `model_path` — Evaluates your HF ID or local checkpoint directory (automatically sets tokenizer too).
- `retain_logs_path` — Reference retain-model logs (`saves/eval/...`) needed for metrics like TOFU `forget_quality`.
- `task_name` — Output subfolder for `*_EVAL.json` and summaries (missing probes stay `null`/`N/A`).

```bash
# Text Edit & Inject standalone evaluation (`--cfg job` to preview first; use mm_eval.py for VLMs)
python src/eval.py model=gpt2 eval=edit task_name=eval_edit model_path=/path/to/saved_edit \
  eval.edit.edit_data_path=/path/to/edit_requests_preview.json eval.edit.original_model_path=/path/to/gpt2 --cfg job

python src/eval.py model=Qwen2.5-3B-Instruct eval=inject task_name=eval_inject model_path=/path/to/saved_inject \
  eval.inject_metrics.task_accuracy.eval_data_path=/path/to/target.json \
  eval.inject_metrics.knowledge_retention.benchmark_data_path=/path/to/retain.json \
  eval.inject_metrics.knowledge_retention.original_model_path=/path/to/base --cfg job
```

Compare runs fairly with `scripts/skill_runtime.py aggregate` / `report`. Guide: [docs/evaluation.md](docs/evaluation.md).

---

## 🔧 Extending the Framework

🔧 *Add components by registering a handler and its Hydra YAML:*

| Component | Code Registration | YAML Location | Guide |
|---|---|---|---|
| Model | `src/model/__init__.py` | `configs/model/<name>.yaml` | [Components](docs/components.md) |
| Dataset | `src/data/__init__.py` | `configs/data/datasets/<name>.yaml` | [Components](docs/components.md) |
| Trainer / Editor | `src/trainer/__init__.py` | `configs/trainer/{,inject/,edit/}<name>.yaml` | [Editing](docs/editing.md) · [Injection](docs/injection.md) |
| Evaluator | `src/evals/__init__.py` | `configs/eval/<name>.yaml` | [Evaluation](docs/evaluation.md) |
| Curated Recipe | `configs/extensions/recipes.yaml` | `configs/experiment/<op>/<suite>/<name>.yaml` | [Experiments](docs/experiments.md) |

Validate bundles statically without executing uploaded code: `python scripts/validate_extension.py <bundle>`.

---

## 🤖 Agent-First Workbench & WebUI

Open this checkout in **Codex** or **Claude Code** (`.claude/skills/`, or run `know-surgery export-skills` to link `.agents/skills`) to use 19 shared Skills with structured component discovery and fairness checks:

```text
> Check the local Python environment and model cache.
> Plan one CounterFact edit with GPT-2 and FT, showing inputs, command, and locality probes.
> Compare saved WikiDYK checkpoints and export a fairness-checked summary.
```

<details>
<summary>All 19 shared Skills (Codex, Claude Code & Built-in Agent)</summary>

`setup-env` · `inspect-repo` · `plan-surgery` · `add-model` · `add-dataset` · `normalize-knowledge` · `build-cases` · `add-multimodal-case` · `run-inject` · `run-unlearn` · `run-edit` · `smoke-test` · `batch-sweep` · `aggregate-results` · `compare-methods` · `generate-report` · `reproduce-run` · `debug-ui` · `release-checklist`

</details>

🖥️ **Bilingual 5-Page WebUI (`http://127.0.0.1:17860`)**

| Page | Capability |
|---|---|
| **Workbench** | Configure recipes visually or via built-in Agent; preflight and preview CLI before running. |
| **Runs** | Monitor live logs, run status, resolved configs, and per-example diffs. |
| **Performance** | Explore paper Pareto/bar benchmarks or compare your runs with fairness gating & LaTeX/CSV export. |
| **Extensions** | Search registered models, datasets, methods, and all 19 Skills in EN/ZH. |
| **Model Compare** | Load paired original/updated checkpoints (`Load Models`) in isolated workers for side-by-side prompting. |

---

## 📈 Benchmarks

📊 *Headline benchmark suites & coding-agent evaluation:*

| Suite | Setting | Scope & Key Results |
|---|---|---|
| **Injection** | WikiDYK · Qwen2.5-1.5B Base · 5 methods | Acquisition, paraphrase transfer & retention (`Full FT`, `LoRA`, `DoRA`, `AdaLoRA`, `LoReFT`). |
| **Editing** | zsRE · Qwen2.5-7B-Instruct · 8 editors · 1,301 edits | `FT`: 100.00% Rel / 89.65% Loc; `IKE`: 72.44% Port / 36.55% Loc. |
| **Unlearning** | MLLMU-Bench · Qwen2.5-VL-3B · 5 methods · forget-5% | Joint forget & shared-retain across VQA, generation, and text QA. |
| **Coding Agent** | 6 end-to-end tasks (w/o vs w/ Skills) | Completion **3/6 → 6/6**, mean tokens **-22.6%**, wall time 94.1s → 160.5s. |

![Reliability and locality for eight zsRE editors in the Performance view](assets/benchmark-comparison.png)

[Raw benchmark JSON](webui/frontend/src/data/benchmark-results.json) · [Evaluation protocols](docs/evaluation.md)

---

## 🗂️ Repository Layout

🗂️ *Six-layer architecture ([docs/architecture.md](docs/architecture.md) · [Python API](docs/python-api.md)):*

| Path | Responsibility |
|---|---|
| [configs/](configs) | Single source of truth: `surgery.yaml`, `model/`, `data/`, `trainer/`, `eval/`, `experiment/`, `extensions/`. |
| [src/surgery.py](src/surgery.py) & [preflight.py](src/know_surgery/preflight.py) | Operation/modality routing, Hydra composition, `model_path=` shorthand, and hash preflight. |
| `src/{model,data,trainer,evals}/` | Loaders, adapters, inject/edit/unlearn trainers, and evaluators. |
| [src/know_surgery/](src/know_surgery) | Shared core (`core/`, `extensions/`, `workflows/`), `cli.py`, `api.py`, `agent.py`. |
| [.claude/skills/](.claude/skills), [scripts/](scripts), [webui/](webui) | 19 Skills, data/baseline launchers, `skill_runtime.py`, and FastAPI/React workbench. |
| [tests/](tests), [examples/](examples), [setup_data.py](setup_data.py), [docs/](docs) | Contract tests, 20 KiB size gate, data setup, Eiffel Tower demo, and guides. |

---

## 🐳 Docker, Acknowledgements & License

```bash
docker build -t know-surgery:local .
docker run --rm --network none know-surgery:local \
  know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft --cfg job
```

See [docs/docker.md](docs/docker.md) for GPU mounts and running WebUI on port `17860`. Know-Surgery builds on [OpenUnlearning](https://github.com/locuslab/open-unlearning), draws on [EasyEdit](https://github.com/zjunlp/EasyEdit) and the original methods, and takes inspiration from [TSFLab](https://github.com/D2I-Group/TSFLab) for agent-driven workflows. Released under [MIT License](LICENSE); see [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md).
