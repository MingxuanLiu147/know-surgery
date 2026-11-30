---
name: release-checklist
description: "Check entrypoints, configuration, installed dependencies, and skill wrappers before using or sharing a Know-Surgery checkout."
---

# Check local release readiness

From the checkout root, generate the handoff checklist first.

```bash
python .claude/skills/release-checklist/scripts/run.py --output artifacts/release/checklist.json
```

Read `checks` for entrypoints, dependency discovery and licensing files. Read `release_materials` for the paper, demo video and run records, their local paths, missing files and next checks. For materials elsewhere, add `--paper FILE --video FILE --run-dir DIRECTORY`; each option is independent. External file locations are abbreviated in the report.

Report each missing material as pending. A present file still needs content and redistribution review. Public download, live availability and successful reproduction each require separate evidence. The legacy `release_ready` field covers the structural check only. Use the saved checklist as the handoff, and run further checks when the requested release requires them.

[Shared workflow conventions](../_shared/references/workflow.md)
