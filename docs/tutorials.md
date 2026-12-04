# Know-Surgery tutorials

Start with a configuration preview on CPU. For a model run, prepare a local checkpoint, the benchmark inputs and any auxiliary weights required by the method. The commands below use the same Hydra configurations as the Python API and workbench.

## 1. Install and inspect the environment

From the v0.3 source checkout, create a Python 3.11 or newer environment. An editable CLI install needs only Python. A non-editable install or package build from a fresh Git checkout compiles the frontend with Node.js 22.18+ and npm. Published wheels and source distributions include the compiled frontend.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[webui]"
know-surgery doctor
know-surgery list models --modality text
know-surgery list methods --operation edit
know-surgery list recipes --search wikidyk
```

Check the Python executable, PyTorch build, CUDA availability, optional packages and configuration directory. For a CPU preview, CUDA can be unavailable. Install the `reft` extra for LoReFT. Set `HF_HOME` to an existing cache if needed. `KNOW_SURGERY_MODEL_ROOTS` and `KNOW_SURGERY_DATA_ROOTS` help resolve local inputs. The pinned uv environment and container targets are described in the [installation guide](docker.md).

## 2. Edit one fact, then a benchmark

This counterfactual example changes an answer for one prompt and supplies an unrelated question to probe locality. Preview prints the underlying command and the configuration.

```bash
know-surgery edit -m gpt2 -M FT \
  --prompt "The capital of France is" --subject France --target Berlin \
  --rephrase "What is the capital of France?" \
  --locality-prompt "The capital of Italy is" --locality-target Rome --preview
```

Repeat with `--preflight` to check local files and method inputs. Supply a compatible local GPT-2 directory with `-m` for actual execution. Review the preflight issues, parameters and hash. Repeat the same command with `--reviewed-config HASH`, or choose `--yes` to run if all checks pass. Keep the same source data and settings between review and execution. To evaluate separate cases, use independent mode. To update once from a group of requests, choose batch mode and a method that supports joint updates.

```bash
know-surgery edit -e edit/model_coverage/gpt2_ft_counterfact --edit-type independent -n 2 --preview
know-surgery edit -e edit/zsre/qwen25_7b/rome -M ROME --edit-type independent --preview
```

Bind your benchmark file with `-d /path/to/counterfact.json` or `-d /path/to/ZsRE-test-all.json`. The zsRE paper recipe expects its original 1,301-case file even for a capped run. Rank editors also require the corresponding layer mapping and statistics. Text runs save the resolved config, configuration review and input manifest. Read the evaluator's per-case output alongside its summary. Reliability measures target-token accuracy, generalization repeats it on paraphrases, locality compares predictions before and after the edit, and portability tests related questions. The paper reports per-case macro averages. Read `edit_requests_preview.json` for the normalized requests and `independent_SUMMARY.json` for the independent-run aggregate. [Editing recipes and auxiliary assets](editing.md) · [Metric definitions](evaluation.md)

## 3. Inject knowledge and evaluate a saved update

WikiDYK uses a Qwen2.5-1.5B **base** checkpoint. Its five methods share the same prepared QA-only training data. Compare the resolved LoRA and DoRA settings before choosing a run. LoReFT additionally requires PyReFT. RuleTaker uses rule contexts and entailment questions.

```bash
know-surgery inject -e inject/wikidyk/lora --preview
know-surgery inject -e inject/wikidyk/dora --preview
know-surgery inject -e inject/wikidyk/loreft --preview
know-surgery inject -e inject/ruletaker/lora --preview
know-surgery inject -e inject/ruletaker/default -M DoRA --preview
know-surgery inject -e inject/ruletaker/default -M LoReFT --preview
```

For WikiDYK, supply the local training QA using `-d`, the matching base checkpoint using `-m`, and held-out evaluation questions using `WIKIDYK_EVAL_PATH`. The paper recipe disables evaluation during training. Preview its dedicated evaluator with a saved full model, adapter or intervention. Replace the example path before evaluation and set `WIKIDYK_BASE_MODEL` for the original reference.

```bash
know-surgery eval -e eval/inject/wikidyk --preview -- inject_model_path=/path/to/saved_update
```

Acquisition and paraphrase generalization use case-insensitive answer matching. Relative retention compares performance on the same retain tasks against the original model. For RuleTaker, preview the saved-update evaluator with the small target and retention files included in the checkout. Replace the checkpoint paths before evaluation.

```bash
know-surgery eval -e eval/inject/default --preview -- \
  inject_model_path=/path/to/saved_update original_model_path=/path/to/base_model \
  eval_data_path=demos/inject/basic/data/rule_ruletaker.json \
  benchmark_data_path=demos/inject/basic/data/retention_benchmark.json
```

[Data preparation and paper settings](injection.md) · [Standalone evaluation](evaluation.md)

## 4. Unlearn text or image–text knowledge

For TOFU, begin with the checkpoint trained on the complete TOFU corpus and choose disjoint forget and retain splits. For MLLMU-Bench, prepare the benchmark-trained Vanilla checkpoint, its processor and the benchmark directory with the original identity splits and images.

```bash
know-surgery unlearn -e unlearn/tofu/default -M NPO --forget forget10 --retain retain90 --preview
know-surgery unlearn -e unlearn/multimodal/mllmu_ga_qwen25vl3b --modality multimodal --preview
```

For the image–text recipe, point `-m` to Vanilla and pass `-- data.data_dir=/path/to/MLLMU-Bench`. Inspect which parameters update and whether the method needs a frozen reference. Report target forgetting and retained performance separately. The paper uses visual classification, visual generation and text-only classification, each on the forget and shared-retain sets. [Unlearning protocols](unlearning.md)

## 5. Import your own data

Save a record like this to `edits.jsonl`. Preserve observed sources, effective dates and held-out probes when available.

```json
{"id":"observatory","knowledge_type":"fact","subject":"Northstar","prompt":"The Northstar observatory is in","target_new":"Lima","target_old":"Quito","rephrase_prompts":["Where is the Northstar observatory?"],"locality_inputs":{"cities":[{"prompt":"The capital of Italy is","ground_truth":"Rome"}]}}
```

The normalizer accepts JSON, JSONL and CSV. Choose explicit column mappings in the WebUI when your headers differ. Keep a forget/retain role on each unlearning example. Read the accepted records, rejected rows and coverage before training.

```bash
python .claude/skills/normalize-knowledge/scripts/run.py --input edits.jsonl --operation edit \
  --output artifacts/import/edits.jsonl
python .claude/skills/build-cases/scripts/run.py --input artifacts/import/edits.jsonl \
  --operation edit --output artifacts/import/cases.jsonl
```

For image–text injection, provide a prompt, target and readable image. Relative paths resolve beside the data file or under the configured image root.

```json
{"prompt":"Which label is on the box?","target_new":"cobalt","images":["images/box.png"]}
```

The uploaded edit and injection examples need the adapter for their record shape. Use the canonical adapter for canonical records and the benchmark adapter for original benchmark files. [Data contracts and runnable Hydra bindings](components.md)

## 6. Add a model, dataset or method in three steps

1. Choose the closest working component. A new checkpoint can reuse an existing loader, and a differently named file can reuse an existing dataset adapter. For a new editor, implement the edit in an `EditTrainer` subclass. For new objectives, extend `InjectTrainer` or `UnlearnTrainer`. The paper's imports are available as written.

   ```python
   from trainer.edit.base import EditTrainer
   from trainer.inject.base import InjectTrainer
   from trainer.unlearn.base import UnlearnTrainer
   from data.editing import EditingDataset
   ```

2. Add the model YAML in `configs/model/`, data YAML in `configs/data/datasets/`, or method YAML in `configs/trainer/`. Register a new data or trainer class in the corresponding registry using `_register_data` or `_register_trainer`. Set the YAML handler to the class name. Copy the model-specific layer mapping and adapt it to the new checkpoint before using a rank editor. [Data registry](../src/data/__init__.py) · [Trainer registry](../src/trainer/__init__.py)
3. Compose an experiment that selects the component. Use `--preview` to check the resolved handler, then `--preflight` to check inputs. Run a bounded case and inspect its prediction and saved manifest before extending the budget. For a named UI recipe, add its bindings in the [recipe registry](../configs/extensions/recipes.yaml). [Component guide](components.md)

## 7. Use the same workflow in the WebUI and with an agent

```bash
(cd webui/frontend && npm ci && npm run build)
know-surgery serve
```

Open `http://127.0.0.1:7860`, choose the operation and recipe, and preview. Compare its command with the CLI, then inspect the run log, predictions and metrics. The Performance page also contains the reported paper benchmarks.

Open the checkout in Codex or Claude Code and ask, “Preview one GPT-2 CounterFact edit. Show me the matched method, required assets and locality inputs.” Both agents read the same 19 English workflows. The installed CLI can export those workflows into a writable source checkout. The built-in agent also accepts a prompt after you configure the selected provider's key in the server environment.

```bash
know-surgery export-skills --output .
know-surgery agent --root . --provider openai --intent "Preview a GPT-2 CounterFact FT edit"
```

[WebUI walkthrough](../webui/README.md) · [Agent tools and saved traces](agent_mode.md)
