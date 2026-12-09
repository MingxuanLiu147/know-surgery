"""Edit the Eiffel Tower's city in a counterfactual experiment."""
import json
import os
from pathlib import Path

from know_surgery import run_surgery

recipe = {"operation": "edit", "experiment": "edit/demo/eiffel_tower_ft"}
result = run_surgery(recipe, reviewed_config=os.environ["KS_REVIEWED_CONFIG"])
probes = json.loads((Path(result["output_dir"]) / "edit_EVAL.json").read_text())

print("\nQwen2.5-7B-Instruct  /  Eiffel Tower counterfactual")
print(f"{'Probe':<24} {'Original Output':<18} Edited Output")
for key, label in [("reliability", "Direct"), ("generalization", "Rephrased"),
                   ("locality", "Control / Locality")]:
    row = probes[key]["per_example"][0]
    before = row["pre_prediction_text"].strip()
    after = row.get("post_prediction_text", row.get("prediction_text")).strip()
    mark = "✓" if row["score"] == 1 else "·"
    print(f"{label:<24} {before:<18} \033[96m{after:<8}\033[0m {mark}")
