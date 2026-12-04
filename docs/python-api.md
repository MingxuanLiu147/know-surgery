# Python API

Use Python 3.11 or later with the toolkit installed. The convenience functions and CLI select the same Hydra jobs. Preview an inline fact without loading weights.

```python
from know_surgery import edit

result = edit(model="gpt2", method="FT", prompt="Northstar is in",
              target="Lima", subject="Northstar", preview=True)
print(result["resolved_config"])
```

The equivalent command is `know-surgery edit -m gpt2 -M FT --prompt "Northstar is in" --target Lima --subject Northstar --preview`. Use `inject` and `unlearn` for the other operations. The catalog and doctor functions can also be called directly.

```python
from know_surgery import doctor, list_datasets, list_methods, list_models, list_recipes

print(list_methods(operation="edit", search="ROME"))
print(list_datasets(modality="multimodal"))
print(list_models(search="Qwen"))
print(list_recipes(operation="inject", search="wikidyk"))
print(doctor()["torch"])
```

## Paper API and review

`run_surgery(config, *, evaluate=True, preview=False, reviewed_config=None, auto_confirm=False)` returns a dictionary with the operation, status, command, resolved configuration, output directory, preflight report, metrics and summary files. Start from a named preset or a registered experiment.

```python
from know_surgery import run_surgery

config = {"operation": "unlearning", "model": "Llama-3.2-1B",
          "dataset": "TOFU:forget10", "method": "NPO"}
review = run_surgery(config, preview=True)
print(review["preflight"])
```

After inspecting a valid preflight and preparing the inputs, pass its hash as `run_surgery(config, reviewed_config=reviewed_hash)`. Alternatively, `run_surgery(config, auto_confirm=True)` performs the full check and runs when it succeeds. An actual run saves the configuration review. A model or input change can invalidate a previously reviewed hash. A preview has empty metrics. Evaluation during a real run reads the native summary files and preserves protocol metadata and missing values. Use `evaluate=False` for training without evaluation. Independent editing requires evaluation.

## Presets and custom configurations

The preset table binds checkpoint, dataset and method to a specific experiment. It covers WikiDYK and RuleTaker injection, CounterFact, zsRE and UnKEBench editing, and TOFU and MLLMU-Bench unlearning. TOFU starts from the trained full-data checkpoint and selects forget10/retain90. UnKEBench uses the public AnyEdit dataset recipe. [Exact preset selectors](../configs/api/presets.yaml)

To customize a recipe, specify its experiment path and Hydra overrides. Use a fresh output directory for an actual run.

```python
from know_surgery import run_surgery

cfg = {"operation": "edit", "experiment": "edit/model_coverage/gpt2_ft_counterfact",
       "overrides": ["max_edits=2", "trainer.method_args.num_steps=1"],
       "output_dir": "saves/edit/python-example"}
preview = run_surgery(cfg, preview=True)
print(preview["command"])
```

The API returns files and metrics rather than a live model in memory. For independent editing, each case starts from restored weights. For other modes the recipe controls saving. [Experiments](experiments.md) · [Data contracts](components.md) · [Tutorials](tutorials.md)
