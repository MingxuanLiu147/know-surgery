"""Factor-MEND contracts on small real causal LMs, without network or GPUs."""

import copy

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    TrainingArguments,
)

from trainer.edit.base import EditRequest
from trainer.edit.mend_official import MENDFactorEditor, _FactorTransform


@pytest.fixture(autouse=True)
def single_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def tokenizer():
    words = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        "Alice",
        "Bob",
        "Carol",
        "Dave",
        "Erin",
        "city",
        "home",
        "Paris",
        "Rome",
        "Oslo",
        "Tokyo",
        "?",
        "lives",
    ]
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )


def make_editor(path, *, model=None, gpt=False, **kwargs):
    if model is None:
        torch.manual_seed(42)
        if gpt:
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=16,
                    n_positions=32,
                    n_embd=8,
                    n_inner=12,
                    n_layer=1,
                    n_head=2,
                    resid_pdrop=0,
                    embd_pdrop=0,
                    attn_pdrop=0,
                )
            )
        else:
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=16,
                    hidden_size=8,
                    intermediate_size=12,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=32,
                    attn_implementation="eager",
                )
            )
    options = {
        "layers": [0] if gpt else [0, 1],
        "inner_params": ["transformer.h.0.mlp.c_proj.weight"]
        if gpt
        else [
            f"model.layers.{i}.mlp.{proj}_proj.weight"
            for i in (0, 1)
            for proj in ("up", "down")
        ],
        "rank": 2,
        "n_hidden": 1,
        "max_length": 32,
        "edit_lr": 1e-4,
        "normalize": True,
        "cedit": 0.1,
        "cloc": 1.0,
    }
    options.update(kwargs)
    return MENDFactorEditor(
        model=model,
        tokenizer=tokenizer(),
        args=TrainingArguments(
            output_dir=str(path), use_cpu=True, report_to=[], disable_tqdm=True
        ),
        **options,
    )


def request(name, target="Paris"):
    return EditRequest(
        f"{name} city ?",
        name,
        target,
        rephrase_prompts=[f"{name} home ?"],
        locality_inputs={
            "retain": [{"prompt": f"{name} lives ?", "ground_truth": "Oslo"}]
        },
    )


def splits():
    return [request("Alice"), request("Bob", "Rome"), request("Carol", "Tokyo")], [
        request("Dave", "Rome")
    ]


@pytest.mark.parametrize("gpt", [False, True])
def test_token_factors_reconstruct_autograd_gradient(tmp_path, gpt):
    editor = make_editor(tmp_path, gpt=gpt, normalize=False)
    req = request("Alice")
    factors = editor.capture_factors(req)
    output = editor.model(**editor._batch(req), use_cache=False)
    weights = [editor._targets[name][1] for name in editor.inner_params]
    gradients = torch.autograd.grad(output.loss, weights)
    for name, expected in zip(editor.inner_params, gradients):
        x, delta = factors[name]
        x, delta = x.reshape(-1, x.shape[-1]), delta.reshape(-1, delta.shape[-1])
        actual = x.T @ delta if gpt else delta.T @ x
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-8)
    # Identity initialization recovers the true gradient when normalization is disabled.
    updates = editor._updates(req, update_stats=False)
    for name, expected in zip(editor.inner_params, gradients):
        torch.testing.assert_close(
            updates[name], expected * editor.initial_edit_lr, rtol=2e-5, atol=1e-8
        )


def test_shared_shapes_modes_and_running_normalization_are_persistent(tmp_path):
    editor = make_editor(tmp_path)
    assert len(editor.networks) == 2
    assert (
        editor._network_for["model.layers.0.mlp.up_proj.weight"][0]
        == editor._network_for["model.layers.1.mlp.up_proj.weight"][0]
    )
    assert (
        editor._network_for["model.layers.0.mlp.up_proj.weight"][1]
        != editor._network_for["model.layers.1.mlp.up_proj.weight"][1]
    )
    network = _FactorTransform(2, 3, rank=2, n_hidden=1, modes=1, normalize=True)
    x, delta = torch.randn(7, 2), torch.randn(7, 3)
    a, b = network(x, delta, 0, update_stats=True)
    joined = torch.cat((x, delta), -1)
    torch.testing.assert_close(
        torch.cat((a, b), -1), (joined - joined.mean(0)) / (joined.std(0) + 1e-7)
    )
    state = copy.deepcopy(network.state_dict())
    network(x, delta, 0, update_stats=False)
    for key, value in network.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def train(editor, path, **kwargs):
    training, validation = splits()
    return editor.train_edit_network(
        training,
        validation_requests=validation,
        max_steps=3,
        batch_size=2,
        lr=1e-5,
        lr_lr=1e-5,
        seed=6,
        checkpoint_path=path,
        save_every=1,
        **kwargs,
    )


def test_training_uses_rephrase_and_locality_and_keeps_base(tmp_path):
    editor = make_editor(tmp_path)
    original = copy.deepcopy(editor.model.state_dict())
    network_before = [p.detach().clone() for p in editor.networks.parameters()]
    metadata = train(editor, tmp_path / "state.pt")
    assert metadata["optimizer_steps"] == 3
    assert metadata["validation"]["sample_count"] == 1
    assert metadata["completed"]
    assert any(
        not torch.equal(before, after)
        for before, after in zip(network_before, editor.networks.parameters())
    )
    assert not torch.equal(
        editor.edit_lrs, torch.full_like(editor.edit_lrs, editor.initial_edit_lr)
    )
    for key, value in editor.model.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    checkpoint = tmp_path / "editor.pt"
    editor.save_edit_network(checkpoint)
    loaded = make_editor(
        tmp_path / "loaded",
        model=copy.deepcopy(editor.model),
        edit_network_path=str(checkpoint),
    )
    for name, update in editor._updates(request("Dave"), update_stats=False).items():
        torch.testing.assert_close(
            update,
            loaded._updates(request("Dave"), update_stats=False)[name],
            rtol=0,
            atol=0,
        )
    loaded.edit(request("Dave"))
    assert any(
        not torch.equal(original[key], value)
        for key, value in loaded.model.state_dict().items()
    )


def test_validation_overlap_missing_probes_and_truncation_fail_closed(tmp_path):
    editor = make_editor(tmp_path)
    training, validation = splits()
    with pytest.raises(ValueError, match="overlap"):
        editor.train_edit_network(training, validation_requests=training, max_steps=1)
    validation[0].locality_inputs = None
    with pytest.raises(ValueError, match="locality"):
        editor.train_edit_network(training, validation_requests=validation, max_steps=1)
    req = request("Alice")
    req.prompt = "Alice " * 32
    with pytest.raises(ValueError, match="target|limit"):
        editor.capture_factors(req)


def test_reviewed_layers_must_cover_exact_target_matrices(tmp_path):
    with pytest.raises(ValueError, match="outside reviewed"):
        make_editor(tmp_path, layers=[0])
    with pytest.raises(ValueError, match="coverage"):
        make_editor(tmp_path, inner_params=["model.layers.0.mlp.down_proj.weight"])


def test_locality_kl_matches_full_attention_mask_reference(tmp_path):
    editor = make_editor(tmp_path, normalize=False)
    req = request("Alice")
    with editor._frozen_base():
        _, metrics = editor._meta_loss(req, update_stats=True)
        updates = editor._updates(req, update_stats=False)
        loc = next(editor._locality_requests(req))
        batch = editor._batch(loc)
        batch.pop("labels")
        from torch.func import functional_call

        with torch.no_grad():
            base = editor.model(**batch, use_cache=False).logits.float().log_softmax(-1)
            post = (
                functional_call(
                    editor.model,
                    editor._virtual(updates),
                    (),
                    {**batch, "use_cache": False},
                )
                .logits.float()
                .log_softmax(-1)
            )
        mask = batch["attention_mask"].bool()
        reference = (base.exp() * (base - post)).sum(-1)[mask].mean().item()
        assert metrics["locality_kl"] == pytest.approx(reference, abs=1e-8)


@pytest.mark.parametrize("overlap", ["source_id", "subject", "locality", "portability"])
def test_training_cli_checks_raw_source_fields_before_conversion(tmp_path, overlap):
    import importlib.util
    import json
    from dataclasses import asdict
    from types import SimpleNamespace
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "scripts/train_mend_edit_network.py"
    spec = importlib.util.spec_from_file_location("train_mend_cli_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    train_row = {"id": "aux-1", **asdict(request("Alice"))}
    valid_row = {"id": "aux-2", **asdict(request("Dave"))}
    if overlap == "source_id":
        valid_row["id"] = train_row["id"]
    elif overlap == "subject":
        valid_row["subject"] = train_row["subject"]
    else:
        valid_row[f"{overlap}_inputs"] = {
            "nested": [{"prompt": train_row["prompt"], "ground_truth": "Oslo"}]
        }
    train_path, valid_path = tmp_path / "train.json", tmp_path / "validation.json"
    train_path.write_text(json.dumps([train_row]))
    valid_path.write_text(json.dumps([valid_row]))
    args = SimpleNamespace(
        dtype="float32",
        editor="mend",
        validation_data=str(valid_path),
        data=str(train_path),
        inner_params=["model.layers.0.mlp.down_proj.weight"],
        checkpoint_path=str(tmp_path / "train.pt"),
        max_edits=1,
        max_validation_edits=1,
        exclude_data=[],
        preview=True,
    )
    with pytest.raises(ValueError, match="overlaps"):
        module._train_factor(args)


def test_published_plus_update_sign_is_not_disguised_as_gradient_descent(tmp_path):
    # Both eric-mitchell/mend e04fdb9 algs/mend.py:227,236 and EasyEdit
    # 14cea824 trainer/algs/MEND.py:103,489 use p + lr * transformed_gradient.
    # The learned rate is signed. An untrained identity map with positive lr
    # is not a useful editor, which is why pretrained weights are mandatory.
    from torch.func import functional_call

    editor = make_editor(tmp_path, normalize=False)
    req = request("Alice")
    batch = editor._batch(req)
    with editor._frozen_base():
        before = float(editor.model(**batch).loss)
        with torch.no_grad():
            editor.edit_lrs.fill_(0.01)
        plus = float(
            functional_call(
                editor.model,
                editor._virtual(editor._updates(req, update_stats=False)),
                (),
                batch,
            ).loss
        )
        with torch.no_grad():
            editor.edit_lrs.fill_(-0.01)
        minus = float(
            functional_call(
                editor.model,
                editor._virtual(editor._updates(req, update_stats=False)),
                (),
                batch,
            ).loss
        )
    assert plus > before > minus


def test_running_statistics_alone_do_not_qualify_as_optimized_weights(tmp_path):
    editor = make_editor(tmp_path)
    initial = {
        name: value.detach().clone()
        for name, value in editor.networks.named_parameters()
    }
    lrs = editor.edit_lrs.detach().clone()
    train(editor, tmp_path / "training.pt")
    assert any(network.count.item() > 0 for network in editor.networks.values())
    with torch.no_grad():
        for name, parameter in editor.networks.named_parameters():
            parameter.copy_(initial[name])
        editor.edit_lrs.copy_(lrs)
    # Leave all learned normalization statistics in place. They must not be
    # accepted as evidence that the actual optimizer parameters changed.
    with pytest.raises(RuntimeError, match="trainable parameters did not change"):
        editor.save_edit_network(tmp_path / "statistics_only.pt")


def test_too_small_optimizer_step_cannot_unlock_in_memory_edit(tmp_path):
    editor = make_editor(tmp_path)
    training, validation = splits()
    metadata = editor.train_edit_network(
        training,
        validation_requests=validation,
        max_steps=1,
        batch_size=2,
        lr=1e-60,
        lr_lr=1e-60,
    )
    assert metadata["completed"]
    assert (
        metadata["initial_parameters_sha256"] == metadata["trained_parameters_sha256"]
    )
    assert not editor._pretrained_loaded
    with pytest.raises(RuntimeError, match="trained factor"):
        editor.edit(request("Dave"))
    with pytest.raises(RuntimeError, match="trainable parameters did not change"):
        editor.save_edit_network(tmp_path / "unchanged.pt")
