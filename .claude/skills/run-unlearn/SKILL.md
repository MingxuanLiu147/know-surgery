---
name: run-unlearn
description: "Preview, preflight, or execute an unlearning plan with explicit forget and retain sets and evaluate both scopes."
---

# Run machine unlearning

## Use local forget and retain QA files

For one authorized native GradDiff update, provide the two original JSON/JSONL files, a registered model and its matching local checkpoint. Run in the foreground with a fresh output directory.

```bash
python scripts/bounded_training.py --operation unlearning --model-id gpt2 --model "$KS_MODEL" \
  --forget inputs/forget.jsonl --retain inputs/retain.jsonl --max-length 64 \
  --num-cases 2 --seed 42 --output-dir artifacts/unlearning-step --execute
```

For a CPU-only preview, replace `--execute` with `--device cpu`. The helper hashes and inspects both entire sources before slicing, composes the original role configuration and saves its native preflight. A shared question across roles blocks updates even when IDs or answers differ. The report identifies both source indices. Review the separate `proposed/` retain file and its preflight, or provide a replacement retain set if all rows conflict. Confirm intended role ownership before starting a new run with corrected inputs. Read `metrics.json` for fixed forget and retain NLL before/after, token counts and per-row scores. `receipt.json` and the native checkpoint record the optimizer update and measured resources.

## Inputs

A plan with `operation=unlearning`, a starting checkpoint, method, separate forget and retain
data, and an update budget.

For local custom cases, see [Local custom data: binding, preflight and execution](../_shared/references/custom-data-execution.md).

## Workflow

```bash
python .claude/skills/run-unlearn/scripts/run.py --plan PLAN \
  --output artifacts/TASK/unlearn_trace.json
```

1. Verify the starting checkpoint, loss and evaluation settings, counts and source hashes.
   Check overlap and confirm distinct forget/retain file bindings in the plan and preview.
2. Preview the plan, then add `--preflight` for the same selection. Inspect the method's
   `review_hash`, both file identities and any blockers. A valid report with an empty dataset
   list does not verify role coverage; inspect its input hashes and load both datasets.
3. Follow the [model execution workflow](../_shared/references/execution.md) for the authorized
   configuration. Repeat preflight if a dataset or other reviewed input changes.
4. Inspect both forget efficacy and retained utility. Report the scope of each measurement and
   distinguish a low score from missing data, a skipped evaluation, or a failed run.

## Completion criteria

Return the trace, configuration, and measured forget and retain results. Limit conclusions about
forgetting to the behavior the probes tested, including when answer quality falls. Mark
unmeasured outcomes as unavailable.

[Shared workflow conventions](../_shared/references/workflow.md)
