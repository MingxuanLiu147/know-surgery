"""Exercise the nested dataset through Transformers' actual column-pruning collator."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch
from omegaconf import OmegaConf
from transformers import GPT2Config, GPT2LMHeadModel


SRC = Path(__file__).resolve().parents[1] / "src"


def test_named_batches_survive_column_pruning_and_keep_independent_counts(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(SRC))
    from data.collators import DataCollatorForSupervisedDataset
    from trainer import TRAINER_REGISTRY, load_trainer
    from trainer.inject.base import InjectTrainer
    from trainer.inject.extension import MultiSourceLossMixin

    module = ModuleType("trainer.inject.temporary_probe")

    class TemporaryProbe(MultiSourceLossMixin, InjectTrainer):
        def objective(self, model, batches, counts, primary_loss, outputs):
            raise AssertionError("A disabled objective must not consume randomness.")

    module.TemporaryProbe = TemporaryProbe
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(TRAINER_REGISTRY, "TemporaryProbe", raising=False)
    inputs = [[2, 3, 4], [4, 5, 6, 7]]
    primary = [
        {"input_ids": torch.tensor(row), "labels": torch.tensor(row)} for row in inputs
    ]
    aux = [{"input_ids": torch.tensor([8, 9]), "labels": torch.tensor([8, 9])}]
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=16))
    cfg = OmegaConf.create(
        {
            "handler": "TemporaryProbe",
            "handler_module": module.__name__,
            "args": {
                "output_dir": str(tmp_path),
                "use_cpu": True,
                "report_to": [],
                "remove_unused_columns": True,
                "per_device_train_batch_size": 2,
            },
        }
    )
    trainer, _ = load_trainer(
        cfg,
        model,
        train_dataset={"primary": primary, "another": aux},
        data_collator=DataCollatorForSupervisedDataset(SimpleNamespace(pad_token_id=0)),
    )
    assert TRAINER_REGISTRY["TemporaryProbe"] is TemporaryProbe
    batch = next(iter(trainer.get_train_dataloader()))
    assert set(batch) == {"primary", "another"}
    assert batch["primary"]["input_ids"].shape == (2, 4)
    assert batch["another"]["input_ids"].tolist() == [[8, 9], [8, 9]]
    counts = trainer._get_num_items_in_batch([batch], torch.device("cpu"))
    assert {key: int(count) for key, count in counts.items()} == {
        "primary": 5,
        "another": 2,
    }
    model.eval()
    loss, outputs = trainer.compute_loss(model, batch, True, counts)
    expected = trainer.compute_loss(
        model, batch["primary"], num_items_in_batch=counts["primary"]
    )
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert outputs.loss is loss
    del TRAINER_REGISTRY["TemporaryProbe"]


def test_source_lengths_and_empty_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC))
    from trainer.inject.extension import NamedSources

    dataset = NamedSources({"primary": [1, 2, 3], "context": ["a", "b"]})
    assert list(dataset) == [
        {"primary": 1, "context": "a"},
        {"primary": 2, "context": "b"},
        {"primary": 3, "context": "a"},
    ]
    assert dataset[-1] == dataset[2]
    with pytest.raises(ValueError, match="contain examples"):
        NamedSources({"primary": [1], "context": []})


def test_receipt_identifies_raw_bytes_and_distinguishes_duplicates(
    tmp_path, monkeypatch
):
    import hashlib
    import json

    monkeypatch.syspath_prepend(str(SRC.parent / "scripts"))
    from injection_extension import input_receipt

    first = {"instruction": "Find the vowel", "output": "a"}
    second = {"instruction": "Find the digit", "output": "3"}
    primary, auxiliary, target, side = [
        tmp_path / name for name in ("p.jsonl", "a.json", "t.jsonl", "s.json")
    ]
    primary.write_text(
        "".join(json.dumps(row) + "\n" for row in (first, first, first, second))
    )
    auxiliary.write_text(json.dumps([first, first]))
    target.write_text(primary.read_text())
    side.write_text(json.dumps([{"question": "alternate question", "answer": "3"}]))
    receipt = input_receipt(primary, auxiliary, target, side)
    for role, path in (
        ("primary", primary),
        ("auxiliary", auxiliary),
        ("target_eval", target),
        ("side_eval", side),
    ):
        assert (
            receipt["inputs"][role]["sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
    assert receipt["inputs"]["primary"]["records"] == 4
    assert receipt["inputs"]["primary"]["distinct_alpaca_examples"] == 2
    assert receipt["same_training_examples"] == 1
    assert receipt["same_training_rows_paired"] == 2
    assert receipt["target_eval_examples_in_training"] == 2
    assert receipt["target_eval_rows_in_training"] == 4
    assert receipt["side_eval_examples_in_training"] is None
    assert receipt["side_eval_rows_in_training"] is None


def test_terminal_receipt_uses_observed_steps_and_retains_missing_scores(
    tmp_path, monkeypatch, capsys
):
    import json

    monkeypatch.syspath_prepend(str(SRC.parent / "scripts"))
    from injection_extension import print_receipt

    evaluation = {
        "inject_accuracy": {"task_accuracy": 0.5},
        "inject_retention": {"knowledge_retention": None},
        "target_tokens": {"avg_loss": 2.0},
        "side_tokens": {"avg_loss": 3.0},
    }
    result = {
        "requested_steps_per_arm": 3,
        "runs": {
            "initial": {"evaluation": evaluation},
            **{
                arm: {"global_step": 2, "evaluation": evaluation}
                for arm in ("parent", "enabled", "disabled")
            },
        },
        "parameter_differences": {
            "enabled": {"max_abs": 0.2},
            "disabled": {"max_abs": 0.0},
        },
    }
    out = tmp_path / "comparison.json"
    print_receipt(result, out)
    rows = capsys.readouterr().out.splitlines()
    observed = [json.loads(row) for row in rows[:4]]
    assert "actual_steps" not in observed[0]
    assert [row["actual_steps"] for row in observed[1:]] == [2, 2, 2]
    assert [row["max_abs_weight_delta_vs_parent"] for row in observed[2:]] == [0.2, 0.0]
    assert all(row["retention"] is None for row in observed)
    assert rows[-1] == str(out)
