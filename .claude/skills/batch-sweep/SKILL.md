---
name: batch-sweep
description: "Expand a plan into pending commands for each method and distinct random seed so the user can review a batch before running it."
---

# Plan a method and seed sweep

## Generate and verify a pending sweep directly from local cases

Choose registered methods and the common budget explicitly. This example binds one local edit and caps FT and GRACE at one inner iteration per case.

```bash
python .claude/skills/batch-sweep/scripts/run.py --operation edit --model-id gpt2 \
  --model-path "$KS_MODEL" --dataset-id Canonical_edit --cases inputs/edits.jsonl \
  --methods FT,GRACE --seeds 3,7 --num-cases 1 --update-steps 1 \
  --output artifacts/edit-sweep/manifest.json
```

The helper composes and preflights every saved argv on CPU, checks the resolved output destinations, actual seeds, case and iteration caps, and leaves each entry pending. Inspect the resolved YAML and preflight beside the manifest. The command runs zero models. Retrieval-only methods have no optimizer steps. Other methods can differ in per-iteration compute, and an unknown budget mapping is recorded as unverified. With a saved plan, `--update-steps N` requests the same checks. Omitting it preserves the existing plan budget and generates pending commands.

## Inputs

A plan, a list of seeds, an output path, and the total experiment budget.

## Workflow

When starting from a request, create the plan with `python scripts/skill_runtime.py plan --intent "$INTENT" --operation "$OP" --model-id "$MODEL_ID" --dataset-id "$DATASET_ID" --methods "$METHODS" --num-cases "$COUNT" --output "$PLAN"`. Give method IDs as a comma-separated list and add `--cases "$CASES"` for prepared custom cases. Generate the pending manifest, then compose a representative saved argv with `--cfg job`. Record missing model-only prerequisites alongside the relevant entry.

```bash
python .claude/skills/batch-sweep/scripts/run.py --plan PLAN --seeds 42,43,44 \
  --output artifacts/TASK/sweep.json
```

1. Check the registered components, shared inputs, methods, and budget. The helper deduplicates
   repeated seeds.
2. Inspect the sweep manifest. Each method and seed pair should have its own task name, command,
   and run hash. Compare the resolved output paths, including explicit overrides. To review a pending entry, append `--cfg job` or `--preflight` to its saved argv. An authorized execution uses that entry’s returned review hash.
3. Verify sample coverage and update steps, then preflight and smoke-test a representative
   configuration before scheduling an authorized sweep through the usual run entrypoint.

## Completion criteria

Return the manifest of `pending` commands and summarize the variations and expected cost. Record
failures and unfinished runs if the sweep is later executed.

[Shared workflow conventions](../_shared/references/workflow.md)
