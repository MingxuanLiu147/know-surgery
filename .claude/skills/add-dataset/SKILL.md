---
name: add-dataset
description: "Map a custom dataset to a supported data contract and register its configuration for use through the Know-Surgery CLI."
---

# Add a dataset

For local text edits, read the first JSONL record to identify fields, then register the user's selection from the checkout root. Repeat `--map DEST=SOURCE.PATH` for every renamed field including old targets, probes and provenance.

```bash
python scripts/register_edit_dataset.py --input "$INPUT" --name "$DATASET" \
  --map subject=entity.name --map prompt=fact.question --map target_new=fact.answer \
  --map target_old=fact.previous --map rephrase_prompts=alternate \
  --map locality_prompt=control.question --map locality_answer=control.answer
```

Use the actual input keys. Canonical fields are read directly. The command writes a new selectable YAML and prepared cases, loads the new selection, and compares a shipped selection on a local fixture before and after registration. Read `registration.json` for input hashes, loaded fields and the regression. For an authorized model smoke continue directly to [run-edit](../run-edit/SKILL.md).

For another operation, select its existing handler in `configs/data/datasets/`, create the YAML, validate it with `python .claude/skills/add-dataset/scripts/run.py --path CONFIG_YAML --output RECEIPT_JSON`, then compose and load the new and existing selections. [Local data conventions](../_shared/references/custom-data-execution.md)
