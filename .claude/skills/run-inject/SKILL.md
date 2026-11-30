---
name: run-inject
description: "Run injection plans or extend a text trainer. Use scripts/injection_extension.py create, implement the objective, then start compare immediately and wait for its final receipt."
---

# Run knowledge injection

## Extend a text injection trainer

A new objective uses the existing trainer interface. For an authorized short run, check the supplied input fields and checkpoint path in the same shell call that creates the child. The generated source documents the loss callback. Consult the architecture guides when changing the interface itself.

Use the registered parent ID `FT` for full-parameter fine-tuning. To extend an adapter instead, select its registered ID, such as `LoRA`.

```bash
python scripts/injection_extension.py create --name CHILD --parent FT
```

Edit `objective` in the printed source file. It receives the primary loss, outputs, independently collated batches, and a token denominator for each source. Use `self.source_loss(model, batches["auxiliary"], counts.get("auxiliary"))` for the parent's loss and outputs on the auxiliary source. Supply the requested formula and its configurable `self.strength`.

```bash
python scripts/injection_extension.py compare --method CHILD --model MODEL_CONFIG \
  --checkpoint "$KS_MODEL" --primary PRIMARY.jsonl --auxiliary AUXILIARY.jsonl \
  --strength VALUE --steps STEPS --seed SEED --max-length TOKENS --learning-rate LR \
  --output artifacts/COMPARISON
```

Launch this comparison as soon as the objective is implemented. The comparison itself is the smoke run: it saves the public configurations and preflight checks for each training arm, runs the requested updates, and evaluates the checkpoints. Use a separate configuration inspection only to diagnose a failure or answer a configuration question. Use a fresh output path, inherit the assigned device, and pass the full per-arm budget as `--steps`. Supply `--target-eval FILE --side-eval FILE` for independent probes. The defaults score the two training files.

**Wait in the foreground.** Start the comparison while there is time for training and receipt inspection. Use the shell client's foreground wait. Keep each wait within the task's remaining time and tool-call allowance.

In Codex, start `exec_command` with `yield_time_ms: 30000` (or less if time is shorter). If it returns a `session_id`, continue that same process with `write_stdin`, empty `chars`, and a wait of up to 60000 ms. If the outer `functions.exec` yields a cell ID, resume it with `functions.wait`. Count each tool call and check the remaining allowance before waiting again.

After the process exits, check its exit code and read the final console receipt and `comparison.json`: actual steps and evaluations per arm and the enabled and disabled weight differences. The file also records intermediate stages. If the process fails or the remaining budget expires, report the last recorded stage, error if present, and missing results. Per-example outputs are under each arm’s `evaluation/`. [Input and evaluation details](references/bounded-extension.md)

## Run an existing injection plan

```bash
python .claude/skills/run-inject/scripts/run.py --plan PLAN \
  --output artifacts/TASK/inject_trace.json
```

1. Check the recipe, model, adapter, training inputs, and budget. For image-text injection, set
   `modality=multimodal`. For that multimodal route, bound cases populate `data.train_path`. Set the `data.retain_path` key
   in the plan's `overrides` mapping for separate retention probes.
2. Preview the plan and repeat the same selection with `--preflight`. Inspect the method's
   `review_hash` and resolve any missing inputs.
3. Check the evaluation entrypoint, enabled evaluators, and their data. For WikiDYK, check the
   acquisition and generalization questions, the locality set, and the reference predictions
   used for retention.
4. Follow the [model execution workflow](../_shared/references/execution.md) when authorized.
   Select `--method`, `--cuda`, or `--timeout` as needed.
5. Read the actual step count, sample scope, output directory, and evaluation results. Identify
   which measurements used held-out data and which used training examples.

## Completion criteria

Return the run status, configuration, trace, and measured target and side-effect metrics. Mark
missing measurements as unavailable.

[Shared workflow conventions](../_shared/references/workflow.md)
