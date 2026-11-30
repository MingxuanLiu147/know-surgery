---
name: run-edit
description: "Preview, preflight, or execute a registered editing plan and check its effect on the target, paraphrases, and unrelated knowledge."
---

# Run a knowledge edit

For independent FT on local records, first [register the requested dataset](../add-dataset/SKILL.md) if it has no selectable config. Run the following from the checkout root with the requested budget and an unused output directory.

```bash
python scripts/local_edit.py --dataset "$DATASET" --model "$MODEL_ID" --checkpoint "$KS_MODEL" \
  --cases "$CASES" --steps "$STEPS" --max-length "$TOKENS" --seed "$SEED" \
  --output-dir "$OUT" --execute
```

Add `--layers` for model-specific FT layer indices. The helper inherits the worker's device, previews the public command, checks its preflight hash, then executes in the foreground. Omit `--execute` for preview/preflight only. Wait for exit. Read `$OUT/receipt.json`, `reproduce.sh`, and each `edit_EVAL.json`. The receipt links each registered input ID and original line to its evaluation. Each case reports the number of committed optimizer updates and the loss used for the final update. Report the completed count, reliability, paraphrase generalization and locality, with denominators. Keep missing scores unavailable.

For other methods or an existing plan, preview with `python .claude/skills/run-edit/scripts/run.py --plan PLAN --output TRACE_JSON`, add `--preflight`, then use `--execute --reviewed-config METHOD=HASH` for an authorized run. Verify the selected editor's layers, statistics and auxiliary assets. [Plan execution](../_shared/references/execution.md)
