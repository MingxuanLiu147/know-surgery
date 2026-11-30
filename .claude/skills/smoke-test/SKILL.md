---
name: smoke-test
description: "Check a plan's resolved configuration and optionally run a few cases to verify model loading and output creation before a larger run."
---

# Smoke-test a plan

## Run one local text injection step

With authorization for one FP32 update, run the following from the checkout. Set `KS_MODEL` to the local checkpoint, choose its registered `--model-id`, and substitute the QA file and a fresh output directory.

```bash
python scripts/bounded_training.py --operation inject --model-id gpt2 --model "$KS_MODEL" \
  --input inputs/inject.jsonl --num-cases 2 --max-length 64 --seed 42 \
  --output-dir artifacts/injection-smoke --execute
```

The helper waits for native configuration review, one FT step and before/after target-token NLL on the same supplied rows. Add `--retain PATH` for held-out QA, or `--device cpu` for CPU execution. Omit `--execute` for a configuration-only check. A completed receipt records the actual learning rate, gradient norm, changed parameter digests, optimizer state, elapsed time and observed memory. Read `metrics.json` for per-example scores and token counts. Rerun with `replay.sh FRESH_DIRECTORY`. Other methods and operations use the plan workflow below.

## Inputs

A valid plan, selected method, local inputs, and an authorized budget for any model execution.

## Workflow

```bash
python .claude/skills/smoke-test/scripts/run.py --plan PLAN \
  --output artifacts/TASK/smoke_trace.json
```

1. Choose a separate output directory for the model run and a path for the trace. The helper
   caps the case budget at two and sets `trainer.args.max_steps=1` for injection and unlearning.
   Editing uses the selected editor's method settings.
2. Preview and preflight this bounded configuration with the same method. Use its own
   `review_hash` for the [model execution workflow](../_shared/references/execution.md).
3. If an injection or unlearning check needs a different update budget, set that budget on the
   corresponding run skill and preflight it there.
4. Inspect the actual case and step counts, model loading, generated files, and any errors. Use
   `configured` for a composed preview and `verified_smoke` only when the real run produced the
   expected evidence.

For a training smoke, read `global_step` in the saved `trainer_state.json`, the per-device peak bytes and elapsed time in `run_trace.json`, and the evaluator’s per-example outputs. If the recipe runs evaluation separately, use the saved model with the requested probes and keep their IDs and denominator with the trace. Check that every command in the replay script points to a saved file.

## Completion criteria

Return the trace, the cases or steps actually checked, and the files or error that establish the
outcome.

[Shared workflow conventions](../_shared/references/workflow.md)
