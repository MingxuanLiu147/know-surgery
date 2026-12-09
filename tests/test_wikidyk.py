"""Protocol checks with synthetic records; these are not benchmark measurements."""

import copy
import json

import pytest
import torch

from data.wikidyk import QUESTION_TYPES, WikiDYKDataset, evaluation_examples
from evals.wikidyk import WikiDYKEvaluator, score_answer, summarize_predictions
from surgery import _compose_config


class CharacterTokenizer:
    bos_token = None
    eos_token = "~"
    eos_token_id = 126
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, texts, max_length=None, truncation=False, **kwargs):
        texts = [texts] if isinstance(texts, str) else texts
        tokens = [[ord(char) for char in text] for text in texts]
        if truncation:
            tokens = [row[:max_length] for row in tokens]
        width = max(map(len, tokens))
        rows = []
        for row in tokens:
            pads = [0] * (width - len(row))
            rows.append(pads + row if self.padding_side == "left" else row + pads)
        input_ids = torch.tensor(rows)
        return {"input_ids": input_ids, "attention_mask": input_ids.ne(0)}

    def batch_decode(self, rows, **kwargs):
        return ["".join(chr(token) for token in row if token) for row in rows.tolist()]


def record():
    return {
        "case_id": "synthetic-only",
        "fact": "that FACT_ONLY_SENTINEL?",
        "generated_qas": [{"question": "Train question", "answer": "Train answer"}],
        "eval": {
            key: {"prompt": f"Eval {key}?", "answer": ["Rome"]}
            for key in QUESTION_TYPES
        },
    }


def test_native_training_mix_and_no_probe_leak(tmp_path):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([record()]), encoding="utf-8")
    tokenizer = CharacterTokenizer()
    dataset = WikiDYKDataset(path, tokenizer, num_upsample=3)
    assert len(dataset) == 6
    assert dataset.fact_examples == dataset.qa_examples == 3
    texts = [
        tokenizer.batch_decode(dataset[i]["input_ids"].unsqueeze(0))[0]
        for i in range(len(dataset))
    ]
    assert texts[:3] == ["FACT_ONLY_SENTINEL"] * 3
    assert texts[3:] == ["Train question\nAnswer:Train answer"] * 3
    labels = dataset[3]["labels"]
    assert tokenizer.batch_decode(labels[labels != -100].unsqueeze(0)) == [
        "Train answer"
    ]
    assert all("Eval " not in text for text in texts)
    examples = evaluation_examples([record()])
    assert len(examples) == 5
    assert all("FACT_ONLY_SENTINEL" not in row["prompt"] for row in examples)
    with pytest.raises(ValueError, match="no trainable target"):
        WikiDYKDataset(path, tokenizer, num_upsample=1, max_length=3)[1]


def test_missing_generated_qa_never_falls_back_to_eval(tmp_path):
    raw = record()
    raw["generated_qas"] = []
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([raw]), encoding="utf-8")
    with pytest.raises(ValueError, match="no generated_qas"):
        WikiDYKDataset(path, CharacterTokenizer())
    assert (
        len(
            WikiDYKDataset(
                path, CharacterTokenizer(), training_recipe="ntp", num_upsample=1
            )
        )
        == 1
    )


def test_qa_preserves_inference_prefix_and_complete_answer_at_bpe_boundary(tmp_path):
    """A real BPE merge across Answer:Train must not swallow the first answer token."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    raw = record()
    question = raw["generated_qas"][0]["question"] + "\nAnswer:"
    answer = raw["generated_qas"][0]["answer"]
    alphabet = sorted(set(raw["fact"] + question + answer))
    vocab = {
        token: index for index, token in enumerate(["[UNK]", "[PAD]", *alphabet, ":T"])
    }
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab, [(":", "T")], unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([raw]), encoding="utf-8")
    prompt_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    joint_ids = tokenizer(question + answer, add_special_tokens=False)["input_ids"]
    assert joint_ids[: len(prompt_ids)] != prompt_ids  # Exercise the actual failure.
    sample = WikiDYKDataset(path, tokenizer, num_upsample=1)[1]
    assert sample["input_ids"][: sample["prompt_length"]].tolist() == prompt_ids
    assert sample["labels"][sample["labels"] != -100].tolist() == answer_ids
    assert sample["input_ids"].tolist() == prompt_ids + answer_ids


def test_fact_left_padding_does_not_add_a_supervised_target(tmp_path):
    from data.collators import DataCollatorForSupervisedDataset

    raw = record()
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([raw]), encoding="utf-8")
    tokenizer = CharacterTokenizer()
    dataset = WikiDYKDataset(path, tokenizer, num_upsample=1)
    fact, qa = dataset[0], dataset[1]
    collator = DataCollatorForSupervisedDataset(tokenizer, padding_side="left")
    batch = collator([fact, qa])
    padding = batch["input_ids"].shape[1] - fact["input_ids"].numel()
    assert padding > 0
    assert (batch["labels"][0, : padding + 1] == -100).all()
    assert batch["labels"][0, padding + 1 :].tolist() == fact["input_ids"][1:].tolist()
    assert int((batch["labels"][0, 1:] != -100).sum()) == len(fact["input_ids"]) - 1


def test_two_scoring_rules_and_primary_reference_f1():
    assert score_answer("rome", ["Rome"]) == {
        "toolkit_correct": True,
        "native_match": False,
        "native_f1": 1.0,
    }
    assert score_answer("Roma", ["Rome", "Roma"]) == {
        "toolkit_correct": False,
        "native_match": True,
        "native_f1": 0.0,
    }
    assert score_answer("The red, fox.", ["red fox"])["native_f1"] == 1.0


def predictions():
    return [
        {**row, "generated": "Rome", **score_answer("Rome", row["expected"])}
        for row in evaluation_examples([record(), record()])
    ]


def test_retention_pairing_zero_baseline_and_improvement():
    rows = predictions()
    reference = copy.deepcopy(
        [row for row in rows if row["question_type"] == "locality"]
    )
    reference[0]["toolkit_correct"] = False
    summary = summarize_predictions(rows, reference)
    assert summary["toolkit"]["retention"] == 2.0
    assert summary["toolkit"]["generalization"] == 1.0
    assert set(summary["native"]) == set(QUESTION_TYPES)
    reference[1]["toolkit_correct"] = False
    summary = summarize_predictions(rows, reference)
    assert summary["toolkit"]["retention"] is None
    assert summary["toolkit"]["unavailable_reason"] == "zero_reference_accuracy"
    reference[0]["prompt"] = "different question"
    with pytest.raises(ValueError, match="probe differs"):
        summarize_predictions(rows, reference)


class FixedAnswerModel(torch.nn.Module):
    device = torch.device("cpu")

    def generate(self, input_ids, **kwargs):
        answer = torch.tensor([[ord(char) for char in "Rome"]] * len(input_ids))
        return torch.cat((input_ids, answer), dim=1)


def test_generation_persists_both_views_from_same_predictions(tmp_path):
    tokenizer = CharacterTokenizer()
    evaluator = WikiDYKEvaluator(
        {"output_dir": str(tmp_path), "args": {"batch_size": 4}}
    )
    result = evaluator.evaluate(
        FixedAnswerModel(),
        tokenizer=tokenizer,
        original_model=FixedAnswerModel(),
        eval_data=[record()],
    )
    assert len(result["predictions"]) == 5
    assert len(result["reference_predictions"]) == 1
    assert result["toolkit"]["retention"] == 1.0
    assert tokenizer.padding_side == "right"
    views = [
        json.loads((tmp_path / f"wikidyk_{name}_SUMMARY.json").read_text())
        for name in ("TOOLKIT", "NATIVE")
    ]
    assert views[0]["question_sha256"] == views[1]["question_sha256"]


def test_unified_injection_config(monkeypatch):
    monkeypatch.setenv("WIKIDYK_QA_TRAIN_PATH", "/tmp/wikidyk-test-data.json")
    monkeypatch.setenv("WIKIDYK_BASE_MODEL", "/tmp/wikidyk-test-base")
    cfg, _ = _compose_config(
        [
            "operation=inject",
            "experiment=inject/wikidyk/default",
            "task_name=wikidyk_config_test",
            "--cfg",
            "job",
        ]
    )
    assert cfg.data.train.WikiDYK_train.handler == "WikiDYKDataset"
    assert cfg.data.train.WikiDYK_train.args.data_path == "/tmp/wikidyk-test-data.json"
    assert cfg.model.template_args.apply_chat_template is False
    assert (
        cfg.model.model_args.pretrained_model_name_or_path == "/tmp/wikidyk-test-base"
    )
    assert cfg.trainer.handler == "InjectTrainer"
    from data import get_collators

    assert (
        get_collators(cfg.collator, tokenizer=CharacterTokenizer()).padding_side
        == "left"
    )
    assert cfg.eval.wikidyk.handler == "WikiDYKEvaluator"
    assert cfg.eval.wikidyk.original_model_path == "/tmp/wikidyk-test-base"


@pytest.mark.parametrize("method", ["lora", "dora", "adalora", "loreft"])
def test_extension_recipes_keep_original_data_and_training_protocol(method):
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/wikidyk/{method}",
            "task_name=wikidyk_extension_compose",
            "--cfg",
            "job",
        ]
    )
    assert cfg.trainer.args.num_train_epochs == 1
    assert (
        cfg.trainer.args.per_device_train_batch_size
        * cfg.trainer.args.gradient_accumulation_steps
        == 256
    )
    assert cfg.data.train.WikiDYK_train.args.num_upsample == 1000
    assert cfg.data.train.WikiDYK_train.args.training_recipe == "qa_only"
    assert cfg.data.train.WikiDYK_train.args.append_eos is True
    assert cfg.data.train.WikiDYK_train.args.max_length == 256
    assert cfg.trainer.args.learning_rate == (2e-4 if method == "loreft" else 1e-4)
    if method == "loreft":
        assert len(cfg.trainer.method_args.layer) == 28
        assert cfg.eval.wikidyk.loreft_position == "last_prompt_token"
        from data import get_collators

        collator = get_collators(cfg.collator, tokenizer=CharacterTokenizer())
        assert collator.num_interventions == 28
        assert collator.padding_side == "left"


def test_reft_two_layers_padding_gradients_and_saved_intervention(tmp_path):
    """Exercise real pyreft on a tiny random Qwen; no downloaded weights needed."""
    pyreft = pytest.importorskip("pyreft")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from data.collators import DataCollatorForReFTDataset

    torch.manual_seed(42)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
        )
    ).to(torch.bfloat16)
    original = copy.deepcopy(base.state_dict())
    model = pyreft.get_reft_model(
        base,
        pyreft.ReftConfig(
            representations=[
                {
                    "layer": layer,
                    "component": "block_output",
                    "low_rank_dimension": 4,
                    "intervention": pyreft.LoreftIntervention(
                        embed_dim=32,
                        low_rank_dimension=4,
                        dtype=torch.bfloat16,
                    ),
                }
                for layer in (0, 1)
            ]
        ),
    )
    collator = DataCollatorForReFTDataset(
        CharacterTokenizer(),
        padding_side="left",
        num_interventions=2,
    )
    batch = collator(
        [
            {
                "input_ids": torch.tensor([3, 4, 5, 6]),
                "labels": torch.tensor([-100, -100, 5, 6]),
                "prompt_length": 2,
            },
            {
                "input_ids": torch.tensor([7, 8, 9]),
                "labels": torch.tensor([-100, 8, 9]),
                "prompt_length": 1,
            },
        ]
    )
    assert batch["unit_locations"]["sources->base"][1] == [
        [[1], [1]],
        [[1], [1]],
    ]
    inputs = {key: batch[key] for key in ("input_ids", "attention_mask")}
    _, output = model(
        base=inputs,
        unit_locations=batch["unit_locations"],
        labels=batch["labels"],
        use_cache=False,
    )
    output.loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in model.model.parameters())
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    model.eval()
    with torch.no_grad():
        _, expected = model(
            base=inputs,
            unit_locations=batch["unit_locations"],
            labels=batch["labels"],
            use_cache=False,
        )
    model.save(str(tmp_path), include_model=False)
    restored_base = Qwen2ForCausalLM(base.config).to(torch.bfloat16)
    restored_base.load_state_dict(original)
    restored = pyreft.ReftModel.load(str(tmp_path), restored_base)
    restored.eval()
    with torch.no_grad():
        _, actual = restored(
            base=inputs,
            unit_locations=batch["unit_locations"],
            labels=batch["labels"],
            use_cache=False,
        )
    torch.testing.assert_close(actual.logits, expected.logits)
    _, generated = restored.generate(
        base=inputs,
        unit_locations={"sources->base": (None, [[[3], [3]], [[3], [3]]])},
        intervene_on_prompt=True,
        max_new_tokens=2,
        do_sample=False,
        pad_token_id=0,
    )
    assert generated.shape == (2, 6)


def test_inject_gradient_accumulation_matches_equivalent_batch(tmp_path):
    """Catch silent LR multiplication with modern Transformers loss kwargs."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments
    from trainer.inject.base import InjectTrainer

    torch.manual_seed(42)
    original = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    dataset = [
        {"input_ids": torch.tensor([3, 4, 5, 6]), "labels": torch.tensor([3, 4, 5, 6])},
        {
            "input_ids": torch.tensor([7, 8, 9, 10]),
            "labels": torch.tensor([7, 8, 9, 10]),
        },
    ]
    trained = []
    for sample in dataset:
        sample["attention_mask"] = torch.ones_like(sample["input_ids"])
    for microbatch, accumulation in ((2, 1), (1, 2)):
        model = copy.deepcopy(original)
        trainer = InjectTrainer(
            model=model,
            train_dataset=dataset,
            args=TrainingArguments(
                output_dir=str(tmp_path / str(microbatch)),
                use_cpu=True,
                per_device_train_batch_size=microbatch,
                gradient_accumulation_steps=accumulation,
                max_steps=1,
                learning_rate=0.01,
                optim="sgd",
                lr_scheduler_type="constant",
                report_to="none",
                save_strategy="no",
                logging_strategy="no",
                disable_tqdm=True,
            ),
        )
        trainer.train()
        trained.append(model.state_dict())
    for name in trained[0]:
        torch.testing.assert_close(
            trained[0][name], trained[1][name], atol=1e-6, rtol=1e-5
        )
