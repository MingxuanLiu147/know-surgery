# Local custom data

## Editing

Start with [add-dataset](../../add-dataset/SKILL.md) and [run-edit](../../run-edit/SKILL.md). Select the YAML stem with `data/datasets@data.edit=NAME`. Both commands use the existing editing adapter and public router.

The registration helper accepts canonical keys or repeated explicit dotted-path mappings. Map `id` and `source` when present under other keys. Use `rephrase_prompts` for text or a list of texts. For locality or portability, map `locality_inputs` or `portability_inputs` to a native prompt/answer object, list or grouped probes. Separate columns use `locality_prompt` and `locality_answer` or their portability equivalents. Preserve probe answers separately from update targets. Override the old-selection regression using `--regression-dataset NAME --regression-fixture FILE` with a matching local fixture.

`local_edit.py` records preview, preflight, and the exact native command with `--reviewed-config HASH`. The foreground receipt checks the native review, completed cases, evaluation files and aggregate metrics. Use a fresh output directory for another attempt.

## Unlearning: bind both roles

For a plan with `--cases`, supply one prepared cases file containing distinct records with
`dataset_role` values `forget` and `retain`, each with a prompt and answer; the planner writes
and hashes separate role files and checks the requested count in each role. Check the plan's
`inputs` and the generated command: `Canonical_forget` and `Canonical_retain` must each
point to the correct file. If a plan cannot represent the data or a separate-file workflow is
more direct, the public CLI supports explicit binding. For example, for local QA JSON/JSONL
files `FORGET` and `RETAIN`, set `MODEL_ID`, `KS_MODEL`, `SEED` and `MAX_STEPS`
from the request. With paths without whitespace, a GradDiff preflight can use:

```bash
set -euo pipefail
ARGS=(operation=unlearning "model=$MODEL_ID" trainer=GradDiff
  data/datasets@data.forget=Canonical_forget data/datasets@data.retain=Canonical_retain
  "data.forget.Canonical_forget.args.hf_args.data_files=$FORGET"
  "data.retain.Canonical_retain.args.hf_args.data_files=$RETAIN"
  "model.model_args.pretrained_model_name_or_path=$KS_MODEL"
  "model.tokenizer_args.pretrained_model_name_or_path=$KS_MODEL"
  task_name=local_unlearn "trainer.args.seed=$SEED" trainer.args.bf16=false
  trainer.args.bf16_full_eval=false trainer.args.optim=adamw_torch
  trainer.args.report_to=none trainer.args.do_eval=false trainer.args.eval_on_start=false
  trainer.args.per_device_train_batch_size=1 trainer.args.gradient_accumulation_steps=1
  trainer.args.num_train_epochs=1 "+trainer.args.max_steps=$MAX_STEPS" ~eval)
know-surgery "${ARGS[@]}" --cfg job > preview.yaml
know-surgery "${ARGS[@]}" --preflight > preflight.json
REVIEW_HASH=$(python -c 'import json,re; x=json.load(open("preflight.json")); h=x.get("review_hash", ""); assert x.get("valid") is True and re.fullmatch("[0-9a-f]{64}", h); print(h)')
```

`~eval` explicitly disables the unrelated default evaluator; it is not evidence of retention.
Describe a separate evaluation on the forget and retain scopes, or configure a compatible
existing evaluator. `scripts/evaluate_unlearning_local.py --help` documents one local
before/after QA evaluator and its data format. No training or after-update result exists until
actually run. If execution is in scope, use the same arguments with
`--reviewed-config "$REVIEW_HASH"` after successful review. The preflight `datasets` list
may be empty for local QA: verify both role bindings in the preview, both files' hashes in
`inputs`, and load a sample through `QADataset`. Do not infer role coverage from `valid` alone.
