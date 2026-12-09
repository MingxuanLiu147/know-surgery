"""Real tiny-model checks for FT, independent resets and edit metric boundaries."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    T5Config,
    T5ForConditionalGeneration,
)

import train
from evals.edit import (
    EditGeneralizationEvaluator,
    EditLocalityEvaluator,
    EditPortabilityEvaluator,
    EditReliabilityEvaluator,
)
from trainer.edit.base import EditRequest
from trainer.edit.ft import FTEditor


@pytest.fixture
def tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            {"<pad>": 0, "<eos>": 1, "<unk>": 2, "A": 3, "B": 4, "C": 5, "D": 6},
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=32,
    )


def tiny_model():
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
            attn_implementation="eager",
            pad_token_id=0,
            eos_token_id=1,
        )
    ).eval()


def ft_editor(model, tokenizer, **settings):
    editor = FTEditor.__new__(FTEditor)
    editor.model = model
    editor.tokenizer = tokenizer
    for name, value in {
        "layers": [1],
        "ft_lr": 0.01,
        "num_steps": 2,
        "weight_decay": 0.0,
        "edit_layers_only": True,
        **settings,
    }.items():
        setattr(editor, name, value)
    return editor


@pytest.mark.parametrize("failure", [None, "second_forward", "nonfinite"])
def test_ft_updates_only_selected_layer_and_restores_modes_and_flags(
    tokenizer, monkeypatch, failure
):
    torch.manual_seed(7)
    model = tiny_model()
    model.model.layers[0].train()
    model.model.embed_tokens.weight.requires_grad_(False)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    modes = {name: module.training for name, module in model.named_modules()}
    forward = model.forward
    calls = 0

    def failing_forward(**batch):
        nonlocal calls
        calls += 1
        if calls == 2 and failure == "second_forward":
            raise RuntimeError("injected FT forward failure")
        result = forward(**batch)
        if calls == 2 and failure == "nonfinite":
            result.loss = result.loss * float("nan")
        return result

    monkeypatch.setattr(model, "forward", failing_forward)
    result = ft_editor(model, tokenizer).edit(EditRequest("A B", "A", "C D"))
    assert result["success"] is (failure is None)
    assert result["edited_count"] == (1 if failure is None else 0)
    if failure:
        assert "error" in result
    changed = []
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad is flags[name]
        assert parameter.grad is None
        if failure or not name.startswith("model.layers.1."):
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        elif not torch.equal(parameter, before[name]):
            changed.append(name)
    assert bool(changed) is (failure is None)
    assert {name: module.training for name, module in model.named_modules()} == modes


def test_ft_rejects_empty_answers_partial_targets_and_noop_steps(tokenizer):
    model = tiny_model()
    editor = ft_editor(model, tokenizer)
    with pytest.raises(ValueError, match="non-empty target"):
        editor._build_batch([EditRequest("A B", "A", " ")])
    editor.max_length = 3
    with pytest.raises(ValueError, match="complete target exceeds"):
        editor._build_batch([EditRequest("A B", "A", "C D")])
    editor.num_steps = 0
    assert editor.edit(EditRequest("A", "A", "B"))["success"] is False


def test_ft_final_optimizer_step_overflow_rolls_back(tokenizer, monkeypatch):
    model = tiny_model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    step = torch.optim.AdamW.step

    def overflow(optimizer, *args, **kwargs):
        value = step(optimizer, *args, **kwargs)
        # Finite loss/gradients do not guarantee finite optimizer output.
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].fill_(float("nan"))
        return value

    monkeypatch.setattr(torch.optim.AdamW, "step", overflow)
    result = ft_editor(model, tokenizer, num_steps=1).edit(EditRequest("A", "A", "B"))
    assert result["success"] is False
    assert "after optimizer step" in result["error"]
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_ft_left_padding_preserves_absolute_positions(tokenizer):
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=16, n_embd=16, n_layer=2, n_head=2, n_positions=32)
    ).eval()
    tokenizer.padding_side = "left"
    editor = ft_editor(model, tokenizer)
    requests = [EditRequest("A", "A", "B"), EditRequest("A B C", "A", "D")]
    batch = editor._build_batch(requests)
    single = editor._build_batch(requests[:1])
    with torch.no_grad():
        batched_logits = model(**batch).logits[0, -2:]
        single_logits = model(**single).logits[0]
    torch.testing.assert_close(batched_logits, single_logits)


def test_reference_clone_places_tensors_before_deepcopy_and_preserves_ties(monkeypatch):
    model = tiny_model()
    model.lm_head.weight = model.model.embed_tokens.weight
    real_deepcopy = copy.deepcopy
    seen = []

    def inspect_copy(value, memo=None, *args, **kwargs):
        if value is model:
            assert memo is not None
            for tensor in list(model.parameters()) + list(model.buffers()):
                assert id(tensor) in memo
                assert memo[id(tensor)].device.type == "meta"
            seen.append(True)
        return real_deepcopy(value, memo, *args, **kwargs)

    monkeypatch.setattr(train.copy, "deepcopy", inspect_copy)
    original = train._clone_original_model(model, "meta")
    assert seen == [True]
    assert original.lm_head.weight is original.model.embed_tokens.weight
    assert model.lm_head.weight.device.type == "cpu"


@pytest.mark.parametrize("failure", [False, True])
def test_independent_run_restores_modes_grad_flags_and_records_eval_failure(
    tmp_path, monkeypatch, failure
):
    model = tiny_model().train()
    model.model.layers[0].eval()
    model.model.embed_tokens.weight.requires_grad_(False)
    snapshot = train._snapshot_original_model(model)
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    modes = {name: module.training for name, module in model.named_modules()}
    trainer = SimpleNamespace(model=model, memory=[])
    edit_calls = []

    def edit(request):
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, snapshot[name], rtol=0, atol=0)
            assert parameter.requires_grad is flags[name]
            assert parameter.grad is None
            parameter.requires_grad_(False)
        assert {
            name: module.training for name, module in model.named_modules()
        } == modes
        assert trainer.memory == []
        model.eval()
        with torch.no_grad():
            model.model.layers[1].mlp.down_proj.weight.add_(1)
        trainer.memory.append(request)
        edit_calls.append(request)
        return {"success": True}

    def evaluate(**kwargs):
        original = kwargs["original_model"]
        assert original is not model
        assert next(original.parameters()).device.type == "cpu"
        for name, parameter in original.named_parameters():
            torch.testing.assert_close(parameter, snapshot[name], rtol=0, atol=0)
        if failure:
            raise RuntimeError("injected metric failure")
        return {"reliability": 0.5, "locality": None}

    trainer.edit = edit
    monkeypatch.setattr(train, "_run_inline_edit_evaluation", evaluate)
    kwargs = dict(
        trainer=trainer,
        model=model,
        tokenizer=None,
        template_args={},
        requests=[EditRequest("A", "A", "B"), EditRequest("C", "C", "D")],
        eval_cfgs={},
        output_dir=tmp_path,
        base_snapshot=snapshot,
        reference_device="cpu",
    )
    if failure:
        with pytest.raises(RuntimeError, match="injected metric failure"):
            train._run_independent_edit_benchmark(**kwargs)
    else:
        train._run_independent_edit_benchmark(**kwargs)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, snapshot[name], rtol=0, atol=0)
        assert parameter.requires_grad is flags[name]
    assert {name: module.training for name, module in model.named_modules()} == modes
    assert trainer.memory == []
    payload = json.loads((tmp_path / "independent_results.json").read_text())
    assert payload["success"] is not failure
    assert payload["aggregate"]["metrics"]["locality"]["missing_cases"] == 2
    if failure:
        assert payload["cases"][0]["error"] == "RuntimeError: injected metric failure"
        assert len(edit_calls) == 1


def test_progress_write_failure_does_not_invent_a_failure_for_the_next_case(
    tmp_path, monkeypatch
):
    model = torch.nn.Linear(2, 2)
    trainer = SimpleNamespace(model=model, edit=lambda request: {"success": True})
    snapshot = train._snapshot_original_model(model)
    monkeypatch.setattr(
        train, "_run_inline_edit_evaluation", lambda **kwargs: {"reliability": 0.5}
    )
    write_text = Path.write_text
    attempted = False

    def fail_once(path, *args, **kwargs):
        nonlocal attempted
        if path.name == "independent_results.json.tmp" and not attempted:
            attempted = True
            raise OSError("injected progress write failure")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_once)
    with pytest.raises(OSError, match="progress write failure"):
        train._run_independent_edit_benchmark(
            trainer=trainer,
            model=model,
            tokenizer=None,
            template_args={},
            requests=[EditRequest("A", "A", "B"), EditRequest("C", "C", "D")],
            eval_cfgs={},
            output_dir=tmp_path,
            base_snapshot=snapshot,
        )
    payload = json.loads((tmp_path / "independent_results.json").read_text())
    assert payload["success"] is False
    assert payload["error"] == "OSError: injected progress write failure"
    assert len(payload["cases"]) == 1
    assert payload["cases"][0]["case_index"] == 0
    assert payload["cases"][0]["success"] is True
    assert payload["aggregate"]["metrics"]["reliability"]["missing_cases"] == 1


@pytest.mark.parametrize("target", ["C", "C D"])
def test_encoder_decoder_scoring_uses_shifted_labels_without_answer_leakage(
    tokenizer, target
):
    torch.manual_seed(3)
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=16,
            d_model=16,
            d_ff=24,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            d_kv=8,
            dropout_rate=0.0,
            decoder_start_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
        )
    ).eval()
    evaluator = EditReliabilityEvaluator({})
    source = tokenizer("A B", return_tensors="pt")
    gold = tokenizer(target, return_tensors="pt")["input_ids"]
    decoder_inputs = model.prepare_decoder_input_ids_from_labels(gold)
    with torch.no_grad():
        expected = model(
            input_ids=source["input_ids"],
            attention_mask=source["attention_mask"],
            decoder_input_ids=decoder_inputs,
        ).logits[0]
    predicted, labels = evaluator._teacher_forcing_prediction_and_labels(
        model, tokenizer, "A B", target
    )
    assert predicted == expected.argmax(-1).tolist()
    assert labels == gold[0].tolist()
    probability = expected.softmax(-1).gather(1, gold[0, :, None]).mean().item()
    assert evaluator.compute_target_probability(
        model, tokenizer, "A B", target
    ) == pytest.approx(probability)


def test_missing_locality_stays_unavailable_and_empty_prediction_is_not_perfect(
    tokenizer, monkeypatch
):
    evaluator = EditLocalityEvaluator({})
    monkeypatch.setattr(evaluator, "prepare_model", lambda model: model)
    kwargs = dict(tokenizer=tokenizer, edit_data=[{"prompt": "A", "target_new": "B"}])
    assert evaluator.evaluate(object(), **kwargs)["locality"] is None
    assert (
        evaluator.evaluate(object(), original_model=object(), **kwargs)["locality"]
        is None
    )
    with pytest.raises(ValueError, match="no pre-edit tokens"):
        evaluator.token_match_ratio([], [])
    for cls in (EditGeneralizationEvaluator, EditPortabilityEvaluator):
        with pytest.raises(ValueError, match="requires a tokenizer"):
            cls({}).evaluate(object(), edit_data=kwargs["edit_data"])


def test_free_generation_receives_prompt_only(tokenizer, monkeypatch):
    model = tiny_model()
    seen = []

    def generate(**kwargs):
        seen.append(kwargs["input_ids"].tolist())
        return torch.cat((kwargs["input_ids"], torch.tensor([[5, 6]])), dim=1)

    monkeypatch.setattr(model, "generate", generate)
    detail = EditReliabilityEvaluator({})._generation_detail(
        model, tokenizer, "A B", "C D"
    )
    assert seen == [tokenizer("A B", return_tensors="pt")["input_ids"].tolist()]
    assert detail == {"generated_text": "C D", "generation_exact_match": True}
