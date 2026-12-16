# Know-Surgery contributor and agent guide

The latest user instruction sets the scope. Read applicable Skills and any nearer
AGENTS.md before editing. Inspect the working tree and preserve existing changes.
Use a task branch and keep each change reproducible.

## 1. Entrypoints and operations

- Use `know-surgery` or `python src/surgery.py` from a checkout.
- The public operations are `unlearning`, `inject` and `edit`. Keep operation
  names, Hydra group names, overrides and import facades compatible.
- Select text or multimodal execution with `modality`. Each route keeps its own
  data requirements, trainer/editor, evaluation and side-effect probes.
- `know_surgery.run_surgery` exposes text recipes in Python. The FastAPI/React
  workbench and the 19 shared Skills use the same routing and commands.
- Start with a config preview. Before an authorized model run, review preflight
  inputs, layers, data, and the current configuration hash.

## 2. Evidence and scientific integrity

- Distinguish a plan, composed recipe, local validation, verified smoke and full
  result. Report the command, input provenance, environment, output and limits.
- Assess the intended change and retention/locality or generalization. Preserve
  missing measurements as null or N/A. Never invent a prediction or a metric.
- Compare runs only under the documented fairness contract. Preserve the review
  hashes, conflict handling, CLI/UI equivalence and model-process isolation.
- Label prototype and configured coverage accurately. Paper claims require
  auditable results and source checks. Respect any manuscript-specific rules.
- For public-facing UI, preserve EN/ZH, theme, keyboard and mobile support.

## 3. Architecture and file boundaries

- Compose reusable YAML under `configs/`. Resolve components via the existing
  registries and keep training and numerical evaluation in the ML layer.
- Put shared application primitives in `src/know_surgery/core/`, extension
  validation in `extensions/` and reusable operations in `workflows/`.
  CLI/Skill and WebUI adapters call those implementations.
- Keep new source files at or below 20,480 bytes. Existing oversized product
  files may shrink. When editing one, record its new measured size in
  `scripts/size-baseline.json`; remove the entry when it drops below the cap or is deleted.
- Keep security policies specific to their callers. Extract common filesystem
  primitives without broadening accepted model or data paths.

## 4. Local verification

Run from the checkout root with Python 3.11+ and the project dependencies.

```bash
make quality
python scripts/check_file_sizes.py --all
python -m pytest tests/ webui/backend/tests/
npm --prefix webui/frontend run check
npm --prefix webui/frontend test
npm --prefix webui/frontend run build
know-surgery operation=edit experiment=edit/demo/eiffel_tower_ft --cfg job
python -m webui.backend.app --host 127.0.0.1 --port 17860
```

Use targeted tests during development. Validate relevant saved outputs as well
as exit codes. The file-size hook checks staged Git blobs; CI uses the merge base.

## 5. Local safety and cluster use

- Keep credentials, machine paths, checkpoints and private research outside
  distributable source. Check allowlists before packaging or syncing.
- Downloads use direct network access with TLS verification. Do not change
  unrelated API proxy settings. Prefer existing local models and data.
- Query cluster status only on explicit request, once and read-only within the
  stated request budget. Preserve authentication pause state; stop on 401.
  Never start watchers, refresh tokens, submit jobs or stop processes implicitly.
- Calibrate authorized training on the intended hardware. Record effective
  batch, actual peak memory, throughput, sample budget and resume evidence.
- When present, local historical operational instructions live under
  `.local/ops-notes.md`. Older credentials and job states require verification.
  Keep local research and runtime artifacts on disk during release preparation.

## 6. Project references

- [Architecture](docs/architecture.md) and [experiment configuration](docs/experiments.md)
- [Component contracts](docs/components.md) and [method/model catalog](docs/algorithm-model-catalog.md)
- [Evaluation and evidence](docs/evaluation.md) and [Python API](docs/python-api.md)
- [Agent guide](docs/agent_mode.md) and [shared Skills](.claude/skills)
- [WebUI](webui/README.md), [Docker](docs/docker.md) and [license notices](LICENSES/THIRD_PARTY_NOTICES.md)
