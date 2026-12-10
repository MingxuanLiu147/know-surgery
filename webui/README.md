# WebUI

The workbench uses FastAPI and React, with the same surgery commands and
configurations as the CLI and Agent.

## Start the workbench

From the repository root, install the Python dependencies and build the frontend:

```bash
pip install -e '.[webui]'
cd webui/frontend
npm ci
npm run build
cd ../..
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

Open http://127.0.0.1:17860. Use the language button to switch English/Chinese.

To run the frontend development server against this backend, use a second terminal:

```bash
cd webui/frontend
export KNOW_SURGERY_API_URL=http://127.0.0.1:17860
npm run dev
```

Vite proxies `/api` to that URL. Pass `npm run dev -- --host ADDRESS` to choose
its bind address. The Python backend accepts `--host ADDRESS` or `UVICORN_HOST`
and otherwise uses Uvicorn's default. The debug-ui Skill uses the same
`KNOW_SURGERY_API_URL` variable or an explicit `--url URL`.


1. **Workbench**: describe the desired knowledge change, generate a plan or
   select a recipe, then review the configuration and equivalent command.
2. **Runs**: follow the process log, stop an active task and open its linked result.
3. Open **Performance** to compare the paper benchmarks. Choose a dataset, switch
   between chart, trade-off and sortable table views, or export selected methods
   to CSV or a booktabs LaTeX table. The trade-off view marks the non-dominated
   updated methods using each metric's direction. **My runs**
   shows locally completed runs, their settings, inputs, reference answers and predictions.
4. **Extensions**: browse registered models, datasets, methods and Skills.
5. **Model Compare**: explicitly load a saved checkpoint and its original model,
   then compare live answers to the same prompt. See the workflow below.

The current task stays in memory when you move between these pages. Reloading the
browser starts a new draft. Changing the configuration invalidates its previous
preview; preview again before running. Repeated submission of the same request
returns the existing run. To repeat a completed configuration, choose a new task
name and preview it again.

The workbench uses the server's device environment. To select devices, set
`CUDA_VISIBLE_DEVICES` when starting the backend; there is no GPU management panel.
Preview composes the configuration without loading model weights. Execution needs
the configured inputs, dependencies and compute. The one-edit/one-step switch
sets exactly that limit; turn it off to use the configuration's full budget.

**Recipe & Config** and **Agent Planner** share the current task draft. Switching
tabs retains the request and parameters. After preview, the layer map and numeric
fields edit the same configuration; applying a change requires a new preview and
confirmation. The execution bar shows the current readiness state.

## Live model comparison

Open **Model Compare**, choose a saved run, and click **Load Models**. Opening the
page only lists files; it does not load weights. A matching saved result in
**Runs** also provides a **Live Before vs. After** link.

- **Checkpoints**: full text models, PEFT adapters (including DoRA and AdaLoRA),
  LoReFT interventions and saved editing runtime state use the repository's
  checkpoint restoration contracts. Editing state must match its saved model
  and tokenizer identity. Image/video input is not handled by this page.
- **Base model**: the workbench resolves the recorded original model against
  local caches. If unavailable, select its registered local configuration.
  The page never downloads model weights.
- **Generation**: choose raw completion for factual prompt continuations, or
  chat for conversations. Both sides receive the same seed, decoding parameters
  and shared conversation history (the original model's previous replies).
  Saved probe buttons come from that run's input and evaluation files.
- **Results**: inspect differences, copy a turn, regenerate it or export the
  conversation and decoding settings to Markdown. Regenerating an earlier turn
  replaces that turn and removes its subsequent conversation.
- **Unload**: closes the dedicated inference process and releases its model
  memory. **Stop** interrupts generation while retaining loaded models. Models
  remain loaded when navigating to another page; return here to unload them.

PEFT and LoReFT use a shared base. Full models and editing artifacts support
dual residency or sequential GPU/CPU swapping. Auto selects a mode using model
size and available memory; usable context length and model size still depend on
the device. Preserve saved precision for editing runtime artifacts.

The backend scans at most three directory levels under `saves/unlearn`,
`saves/inject`, `saves/edit` and `saves/mm_unlearn`. Additional artifact directories
can be explicitly allowlisted with `KNOW_SURGERY_PLAYGROUND_ROOTS` (path separator
delimited). Base models use `HF_HOME`, `HF_HUB_CACHE` and
`KNOW_SURGERY_MODEL_CACHE_ROOTS`. `KNOW_SURGERY_PLAYGROUND_DEVICE` optionally selects
`cpu` or `cuda:N` within the server's `CUDA_VISIBLE_DEVICES`; otherwise loading
selects an idle GPU, or CPU on hosts without an NVIDIA device. No hardware panel
is added to the interface.

中文流程：进入 **模型对比**，选择保存的产物并点击 **加载模型**；从真实探针中选题或
输入自己的问题，使用相同参数生成两侧回答。可切换原始续写与对话、查看差异、复制结果，
并导出包含生成设置的 Markdown。完成后点击 **卸载模型**。页面切换保留已加载的模型，
手动卸载会结束独立推理进程。选择产物不会自动加载或下载模型。

Text tasks open with a complete example request and the matching recipe. The
one-edit/one-step limit starts off, so preview uses the recipe's stated budget.
The examples describe the input data, update method, evaluation and saved outputs;
changing the operation loads its corresponding defaults.

- **Unlearning** — `unlearn/tofu/llama32_1b_workbench`: GradDiff starts from
  `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`, a TOFU-trained checkpoint.
  It uses 50 forget and 50 retain questions for 50 training steps, and evaluates
  target-answer probability on both sets before and after training.
- **Injection** — `inject/ruletaker/llama32_1b_workbench`: Llama-3.2-1B-Instruct
  with LoRA for 50 training steps on 50 RuleTaker records. Target accuracy uses
  50 separate test questions; knowledge retention compares five unrelated factual
  probes against the original model. The adapter, configuration and evaluation
  outputs are saved.
- **Editing** — `edit/counterfact/workbench`: AnyEdit performs four independent
  CounterFact replacements on Qwen2.5-7B-Instruct, each starting from the same
  checkpoint. The native MEMIT strategy uses layers 4–8 and up to 25 target-vector
  optimization steps. Evaluation reads the original four facts and their
  paraphrase and locality probes; portability remains unavailable when no probes
  are supplied. Predictions, configuration and metrics are saved.

The initial editing screen uses this Qwen/AnyEdit/CounterFact recipe in both
languages. Explicitly selected legacy GPT-2/FT configurations remain available
under `edit/counterfact/gpt2_ft_workbench`.

Prepare the local inputs and model weights using the instructions below.
Long-text preset buttons also apply their registered recipe and parameters.

## Prepare the default examples

Run the following command from the repository root with existing local source
files. The preparation script does not download datasets.

```bash
python scripts/prepare_workbench_data.py \
  --counterfact-test /path/to/KnowEdit/counterfact_test.json \
  --ruletaker-train /path/to/ruletaker/train.parquet \
  --ruletaker-test /path/to/ruletaker/test.parquet \
  --tofu-forget /path/to/TOFU/forget10.json \
  --tofu-retain /path/to/TOFU/retain90.json \
  --count 50 \
  --output-root data/workbench
```

Use the CounterFact test split in KnowEdit format, with `subject`, `prompt`,
`target_new`, `ground_truth`, `rephrase` and labeled `locality` probes. RuleTaker
inputs use the original `context`, `question`, `label` and `config` fields from
its separate train and test splits; Parquet and JSON are accepted. TOFU inputs
come from the official `forget10` and `retain90` scopes and contain `question`
and `answer`; JSON arrays and JSONL are accepted, including JSONL files named
with a `.json` extension.

The script selects 50 distinct valid records per file in source order. It excludes
training contexts from RuleTaker evaluation and overlapping questions from the
TOFU retain selection. An insufficient source stops preparation. Repeating the
same command preserves identical outputs; different existing outputs require a
new output directory.

| Generated file under `data/workbench/` | Configuration or use |
| --- | --- |
| `edit/counterfact.json` | `CounterFact_workbench_edit` |
| `inject/ruletaker_train.json` | `RuleTaker_workbench_inject` |
| `inject/ruletaker_eval.json` | Injection target evaluation |
| `unlearning/tofu_forget.json` | `TOFU_workbench_forget` |
| `unlearning/tofu_retain.json` | `TOFU_workbench_retain` |

The local `manifest.json` records source hashes, splits, selected row indices and
output hashes. Injection retention uses the bundled
`demos/inject/basic/data/retention_benchmark.json` with five factual questions.

For existing local checkpoints, set these optional variables **before starting
the backend**:

```bash
export KNOW_SURGERY_LLAMA_MODEL_PATH=/path/to/Llama-3.2-1B-Instruct
export KNOW_SURGERY_TOFU_MODEL_PATH=/path/to/tofu_Llama-3.2-1B-Instruct_full
export KNOW_SURGERY_QWEN_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
```

The first variable supplies weights and tokenizer for injection and the explicitly
selected Llama editing recipe. The Qwen variable supplies weights and tokenizer
for `edit/counterfact/workbench`; when unset it uses the registered Hugging Face
model ID and the server's local cache.
The second selects the TOFU-trained checkpoint for unlearning. When unset, the
recipes use `meta-llama/Llama-3.2-1B-Instruct` and
`open-unlearning/tofu_Llama-3.2-1B-Instruct_full`, respectively, resolved from the
server's Hugging Face cache. All three default recipes use PyTorch SDPA attention.

To reproduce the saved CounterFact example, use a checkpoint matching
`demos/editing/counterfact_anyedit/results/model_configuration.json`. The measured
checkpoint's configuration uses YaRN with factor 4 and original context length
32,768; its configuration hash is recorded with the results. A generic same-name
model ID may resolve a different configuration.

The AnyEdit default also uses the locally prepared Wikipedia `20200501.en` train corpus for
covariance statistics: 200 rows, up to 512 tokens per row and 512 padded tokens
per batch. Put this corpus in the server's datasets cache before execution.
This statistics budget is separate from the four CounterFact editing requests.

## Configure a task

The dataset and evaluation choices follow the selected operation. Unlearning uses
separate forget and retain scopes. Preview also checks known model-specific module
mappings, required editor checkpoints, and explicitly configured local inputs.
A valid preview checks these prerequisites; model loading and execution still
appear as separate run states.

For standard Transformers models, preview resolves a Hugging Face model ID and
revision to a complete local cache snapshot. The displayed command and execution
both use that directory with local loading enabled, avoiding online metadata
requests. Missing or incomplete local weights stop the task before execution;
download the checkpoint separately or provide its local path. The model registry
lists configurations, not downloaded weights.

Set `HF_HOME` or `HF_HUB_CACHE` in the backend's environment to use an existing
Hugging Face cache. A background service needs these settings in its own service
configuration; it does not inherit variables from a later terminal session.
`KNOW_SURGERY_MODEL_CACHE_ROOTS` optionally adds cache roots separated by the
platform path separator. Each cache must retain its repository and revision layout.

AnyEdit's MEMIT strategy also needs the configured statistics corpus when
`mom2_adjustment=true`. Preview checks the exact Wikipedia or WikiText variant
in the server's datasets cache (`HF_DATASETS_CACHE`, or `HF_HOME/datasets`).
Prepare that corpus before starting the task. Precomputed covariance files are
optional: the method can calculate them from the corpus using its configured
budget. `max_edits` limits knowledge-edit requests, not the number of corpus rows
used to estimate covariance; `mom2_n_samples` controls that separate budget.

The `edit/unke/anyedit` recipe uses Wikipedia `20200501.en` for covariance
statistics: 200 rows, at most 512 tokens per row and 512 padded tokens per batch.
Its editing inputs remain UnKEBench; the model remains Qwen2.5-7B-Instruct, with
covariance adjustment enabled on all five configured layers. These settings are
visible in the resolved configuration. Official-reference recipes retain their
own corpora and sampling budgets. Prepared statistics corpora are read directly
from the local datasets cache, without an online metadata check. This recipe uses
PyTorch SDPA attention and does not require FlashAttention.

Open **Parameters and local paths** to edit individual Hydra overrides as a JSON
object, for example:

```json
{
  "trainer.args.learning_rate": 0.0001,
  "model.model_args.pretrained_model_name_or_path": "/path/to/model",
  "model.tokenizer_args.pretrained_model_name_or_path": "/path/to/model"
}
```

Apply the parameters and preview again before execution. Unapplied edits disable
preview and execution; **Restore applied parameters** returns to the previous
configuration. Operation, model/trainer selection, task name, seed and output
location remain managed by the task fields. Parameters use the same keys in both
languages and appear in the equivalent command.

The TOFU default evaluates answer probability on its forget and retain inputs
before and after training. Uploaded injection data needs separate evaluation inputs
for target accuracy and retention; configure these paths and enable
`trainer.args.do_eval` when those probes are available.

## Agent execution

The local planner works without an API key. For model-selected Skills, configure
OpenAI, DeepSeek or a custom OpenAI-compatible model on the server. Open **Agent Planner → Model connections** to inspect the model, test connectivity and see configuration examples. [Agent usage](../docs/agent_mode.md)
Generate or edit the task configuration, preview it, then open **Use Agent for
this task**. The Agent uses that configuration, including its model, input data,
seed and limits. It cannot replace these through a tool argument. Preview is the
default; enable **Execute the previewed configuration** to start a model run.

The execution trace shows the chosen Skills and their observations. A created run
links directly to **Runs**, where its command, logs and results are available.
Stopping the session also stops its active run. Provider credentials remain on
the server and are not exported with plans.

## Read a result

**Runs → Saved results** opens existing CLI and bundled demonstration
artifacts as read-only results, separately from workbench job history. A matching
saved example in Workbench links to the same result. Its metrics belong to that
saved experiment; previewing or running the current configuration is a separate
action.

A running task can have a pending result. A finished task without saved metrics
shows that state separately from an unknown result ID or a connection failure.
The result identifier comes from the task's reserved output directory.

Sample inspection reads saved per-example files. Reference answers and actual
model outputs are separate; absent before/after answers stay absent. Token-level
predictions are labelled separately from generated answers. Metric details carry
the evaluator, phase, protocol and scoring information when recorded. Comparison
checks these settings in addition to the model, dataset and seed; results with
missing settings are not automatically treated as equivalent.

Sequential-edit history entries identify their method and edit step. When a saved
history index links a checkpoint to its parent run, shared model, data and seed
information comes from that run; the sample scope remains the checkpoint's scope.
Missing checkpoint metadata stays unknown.

Locality can measure whether predictions stay unchanged after editing. In that
case, a score of 1 means the predictions agree, even if both differ from the
reference answer. Use reliability or answer accuracy to assess correctness.

## Custom inputs

Upload UTF-8 JSON, JSONL or CSV, review the normalized rows and register the
configuration. Editing requires a subject and new answer; injection requires a
prompt and new answer. Unlearning requires separate forget and retain inputs.
Review the generated command and resolved paths before execution.

Registry IDs stay the same across languages. Copied commands can be run from the
repository root. The command and resolved configuration are available after
preview; result reports can be downloaded from the Runs page.

To validate a separately prepared extension bundle before manual installation:

```bash
python scripts/validate_extension.py path/to/extension.zip
python scripts/validate_extension.py --installed my-extension
```

An optional `--smoke` checks a configured model workflow and may load weights.
See [components](../docs/components.md) for installation and interfaces.

## Interface appearance

The workbench uses a violet palette with light and dark themes. English text uses
IBM Plex Sans, Chinese text uses a Noto Sans SC subset, and commands use IBM Plex
Mono. Fonts are bundled locally; no external font service is required. The
operating-table alpaca appears in the sidebar, with a compact mark for the browser
tab and mobile header.

## Source layout

- `backend/`: API, task persistence, uploads and result access.
- `frontend/`: React interface.
- `backend/data_import.py`: bounded upload parsing and operation-aware normalization.
