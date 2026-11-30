---
name: normalize-knowledge
description: "Convert JSON, JSONL, CSV, or TXT into records for a specific operation before importing data or building cases."
---

# Normalize knowledge records

## Inputs

The source file, operation, and any known knowledge type or role. Use the targets and provenance
supplied with the records.

## Workflow

Choose the knowledge type per record before running the command. Preserve explicit row labels. For unlabelled rows, a change of state with an effective date is an `event`; a stable attribute is a `fact` even if its source has a collection or publication date. Keep the effective date and source date in separate fields. Check other types against the content (for example, a conditional instruction is a `rule`). For mixed inputs, write the reviewed `knowledge_type` on each row in a working copy and omit the file-wide flag. Untyped rows otherwise default to `fact`; the helper does not infer types from prose. Use `--knowledge-type TYPE` only after checking that the whole input shares that type, because it overrides row labels.

```bash
python .claude/skills/normalize-knowledge/scripts/run.py --input INPUT --operation edit \
  --output artifacts/TASK/normalized.jsonl
```

1. Inspect the source fields and select the operation. Injection uses the `train` role and
   editing uses `edit`. For unlearning, preserve each record's `dataset_role` or pass
   `--role forget` and `--role retain` on separate inputs.
2. Read the accepted JSONL, `.rejected.json`, and `.manifest.json`. Check the counts and
   rejection reasons, including empty input.
3. Verify that supplied IDs, source details, timestamps, conditions, and probes survive
   conversion. TXT input splits on blank lines. Resolve missing questions or targets from the
   source.

Compare `accepted` with `unique_id_count` in the manifest. Each entry in `duplicate_id_rows` gives the zero-based source record indices for a repeated output ID, across roles. The counts cover accepted rows.

## Completion criteria

Return the normalized records, source manifest, and accepted and rejected counts. Report
unresolved fields so the user can correct the input.

[Shared workflow conventions](../_shared/references/workflow.md)
