# CounterFact Workbench example

This read-only snapshot contains the measured outputs of four independent
CounterFact edits with Qwen2.5-7B-Instruct and native MEMIT+AnyEdit. Each edit
starts from the original model state. The requested targets are Danielle
Darrieux → English, Edwin → Islam, Toko → piano, and Autonomous University
of Madrid → Sweden.

| Measurement | Recorded result | Evaluation probes |
| --- | --- | --- |
| Target token accuracy | 100% | 4 |
| Paraphrase token accuracy | 25% | 8 |
| Locality: unchanged token predictions | 77.5% | 40 |
| Portability | N/A | 0 |
| Generated answer strict exact match | 0% | 4 |

Target and paraphrase accuracy use teacher-forced token predictions. Generated
answer exact match scores the complete greedy continuation against the short
target; the generation budget is target length plus 16 tokens. Locality compares
the original and edited argmax predictions. For example, the saved locality
probe “The mother tongue of Léon Blum is” changes from “French” to “English”.

The Workbench shows this saved example only for its matching registered recipe,
`edit/counterfact/workbench`. **Open saved result** opens its metrics and original
per-example outputs under **Runs → Saved experiment results**. The example is
separate from workbench job history. Running the current configuration creates
a new experiment.

The snapshot retains the native summaries, evaluations, input identity, model
configuration, execution trace and public audit summary. `public_export_manifest.json`
records original and exported file hashes and path substitutions. No model
weights are bundled. Export an existing completed run with:

```bash
python scripts/export_workbench_demo.py saves/edit/COMPLETED_RUN
```

The recorded checkpoint configuration SHA256 is
`945ea4bf3fe3cf110e39167eea2805dba05bad4fc0647590d84bf004d52042ce`.
Its YaRN configuration uses factor 4 and original context length 32,768; the full
configuration is in `results/model_configuration.json`. Reproducing the recorded
measurements requires that checkpoint configuration and model identity. Set
`KNOW_SURGERY_QWEN_MODEL_PATH` before starting the backend to use a matching local
checkpoint. `results/command.txt` is a same-recipe command example; the original
measured command's hash is retained in the export manifest.
