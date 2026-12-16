# Know-Surgery architecture / 系统架构

Start with a Hydra recipe to see which model, data adapter, update method and evaluator will run. Follow the router into the ML layer to change numerical behavior. For UI configuration, component discovery or automation, start in the shared application layer.

从 Hydra 配方可以查到一次实验使用的模型、数据适配器、更新方法和评估器。修改训练或评估算法时，从路由进入模型执行层。调整参数展示、组件发现或 Agent 流程时，从共享应用层入手。

## Directory map / 目录

```text
configs/
  surgery.yaml                 operation and modality routing
  experiment/                  runnable combinations and overrides
  model/  data/  trainer/      component configurations
  eval/  collator/  paths/     evaluation, batching and output settings
  extensions/                  registered recipes and capabilities
src/
  surgery.py                   compose and dispatch
  train.py  eval.py            text execution and standalone evaluation
  mm_train.py  mm_edit.py      image–text execution
  mm_eval.py                   image–text evaluation
  data/  model/                dataset/collator and model/processor loading
  trainer/                     inject, edit and unlearn implementations
  evals/                       task evaluators and per-example measurements
  extension_registry.py        public extension imports
  know_surgery/
    cli.py  api.py             installed CLI and synchronous Python API
    preflight.py               parameter review, layer checks and confirmation
    core/review.py             model paths, file identities and review hash
    core/review_data.py        data files, probes and role overlap
    core/review_methods.py     editor checkpoints, resume and statistics policies
    extensions/                manifest schema, discovery, validation, evidence
    workflows/                 intent, plan, command, smoke, sweep, analysis, release and CLI
scripts/skill_runtime.py       checkout CLI for repository Skills
.claude/skills/                shared definitions and wrappers for 19 Skills
webui/
  backend/                     FastAPI adapters, job execution and results
    catalog/                   inventory, input validation and CLI arguments
    playground/                checkpoint discovery, curation and inference API
    playground_worker.py       isolated model-pair inference process
    results/                   saved runs, evidence, metrics and fairness
    tests/                     API and backend contract tests
  frontend/src/
    pages/                     Workbench, Runs, Performance, Extensions, Model Compare
    components/  state/        shared controls, layout and task draft
    styles/                    theme tokens and domain-specific styles
examples/                      Eiffel Tower demo, sample data, and CounterFact snapshot
tests/                         contract, packaging, API, and UI verification tests
setup.py  MANIFEST.in          Python package and source distribution
Dockerfile  .dockerignore      runtime image and its build-context boundary
```

## Responsibilities / 分层职责

| Layer / 层 | What it owns / 职责 |
|---|---|
| Configuration / 配置 | Hydra composes a selected recipe with model, data, trainer, evaluator and path groups. 模型和方法通过已有注册表绑定，实验差异集中在配方及其覆盖项。 |
| Routing / 路由 | `src/surgery.py` selects the operation and modality, composes the resolved config and checks review before execution. 文本与图文任务各自使用对应的训练、编辑与评估入口。 |
| ML execution / 模型执行 | `model/` and `data/` load weights, processors and records. Trainers update parameters or method-specific memory. Evaluators record target and side-effect probes. 本层负责数值计算和逐样本预测。 |
| Shared application / 共享应用 | `core/` serializes Hydra values and provides low-level path checks. `extensions/` validates manifest references, recipes and evidence. `workflows/` plans tasks, checks smoke evidence, expands sweeps and aggregates or compares saved results. CLI、Skills 和工作台共用这些逻辑。 |
| Adapters / 交互入口 | The CLI, Python API, 19 Skills and FastAPI/React workbench expose the same configurations. WebUI jobs retain their IDs, commands and artifacts. 用户可核对实际参数、运行记录和复现命令。 |
| Tests and packaging / 测试与打包 | Tests cover CLI/API contracts, snapshots, scientific metrics, API responses, UI behavior and package boundaries. Wheels expose the installed CLI, configs and exportable Skills. Source archives and images also include the worked example. 开发测试保留在仓库，公开构建排除本地研究材料。 |

## From a request to a result / 一次请求如何产生结果

1. **Select inputs / 选择输入**. Choose `unlearning`, `inject` or `edit`, a modality and an experiment. The config selects its model, data, trainer and evaluator. Examples include text injection through `inject.yaml` and image–text editing through `mm_edit.yaml`.
2. **Inspect the plan / 检查计划**. `--cfg job` prints the composed job. `--preflight` checks the selected inputs and settings and supplies the current `review_hash`. The HTTP adapter also validates allowed overrides and tracks the preview. 配置或输入变更后重新预检。过期的 WebUI 执行请求会返回 HTTP 409。
3. **Run / 执行**. The approved command dispatches to the selected ML implementation. Editing can apply one request, process a batch, apply requests sequentially, or restore the original model between independent edits. 支持的模式由具体算法决定。权重编辑与运行时记忆编辑分别保存所需状态。
4. **Measure / 评估**. Evaluators save per-example predictions and summaries for available probes. The Eiffel Tower example reads the pre/post token predictions from `edit_EVAL.json`. 目标答案、改写问题与无关对照分别计分，缺少的测量保留为空。
5. **Inspect and reproduce / 检视与复现**. Runs links the command, logs and results. Performance checks protocol compatibility before ranking runs. Model Compare uses a separate worker process to load a saved model pair on request. 研究者可按记录的输入、配置和命令复现实验。

## Core interfaces / 核心接口

| Interface | Behavior / 行为 |
|---|---|
| `know_surgery.core.operations`, `hydra_args`, `fs_safety` | Operation metadata, mapping/list argument encoding, containment and weight-file checks. Each model resolver applies its own path policy. 目录原语共享，预检、配方与在线推理分别约束可信输入。 |
| `extension_registry` / `src.extension_registry` | Compatibility imports for registry discovery and validation. Internals distinguish manifest records, bundle discovery, reference checks and observed evidence. 注册条目与运行证据各自保留。 |
| `scripts/skill_runtime.py` | Maps Skill subcommands onto shared workflow implementations for plan, command, smoke, analysis, comparison, sweep and release. 共享 CLI 保留各子命令原有的参数和 JSON 输出。 |
| `webui.backend.catalog.RepositoryCatalog` | Exposes registered components and allowlisted CLI overrides. 生成可供 CLI 检视与复现的参数。 |
| `webui.backend.results.ResultStore` | Reads existing runs, probes and metrics; comparison includes fairness warnings and stable codes. 比较结果保留条件差异与受影响的运行。 |
| `webui.backend.playground` | Checkpoint discovery and curation are distinct from explicit model loading and generation. 打开页面可浏览检查点，点击加载后才启动模型对比。 |

[Configuration](experiments.md) · [Component contracts](components.md) · [Evaluation](evaluation.md) · [Agent guide](agent_mode.md) · [Python API](python-api.md) · [WebUI](../webui/README.md)
