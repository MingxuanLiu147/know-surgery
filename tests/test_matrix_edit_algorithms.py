"""CPU regressions for matrix editor inputs, preservation caches and solves."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    TrainingArguments,
)

from trainer.edit.alphaedit import AlphaEditEditor
from trainer.edit.anyedit import AnyEditEditor
from trainer.edit.base import EditRequest
from trainer.edit.memit import MEMITEditor
from trainer.edit.rome import ROMEEditor
from trainer.edit.utils.layer_stats import (
    _load_statistics_split,
    _statistics_file_digest,
    layer_stats,
    statistics_data_identity,
)
from trainer.edit.utils.reference import (
    reference_stats_kwargs,
    validate_statistics_configuration,
)


def tiny_model_and_tokenizer():
    torch.manual_seed(7)
    words = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        "Alice",
        "Bob",
        "is",
        "a",
        "the",
        "city",
        "Paris",
        "Rome",
        "knows",
        ".",
        "lives",
        "in",
    ]
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(words),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
            attn_implementation="eager",
        )
    )
    return model, tokenizer


def make_editor(kind, tmp_path, **overrides):
    model, tokenizer = tiny_model_and_tokenizer()
    options = dict(
        model=model,
        processing_class=tokenizer,
        layers=[0, 1],
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        v_num_grad_steps=2,
        v_lr=0.05,
        v_weight_decay=0.0,
        v_loss_layer=1,
        mom2_n_samples=2,
        mom2_batch_tokens=32,
        stats_dir=str(tmp_path / "stats"),
    )
    if kind is ROMEEditor:
        options["layers"] = [0]
    if kind is not AnyEditEditor:
        options.update(context_templates=["{}"], kl_factor=0.0)
    options.update(overrides)
    return kind(**options)


@pytest.mark.parametrize("suffix", ["arrow", "parquet", "jsonl"])
def test_explicit_statistics_files_do_not_query_hub(tmp_path, monkeypatch, suffix):
    # The public utils package re-exports this function; import the module explicitly.
    import importlib

    module = importlib.import_module("trainer.edit.utils.layer_stats")
    monkeypatch.setattr(
        module, "load_dataset", lambda *a, **k: pytest.fail("Hub lookup")
    )
    source = Dataset.from_dict({"text": ["Alice lives in Paris", "Bob lives in Rome"]})
    path = tmp_path / f"corpus.{suffix}"
    if suffix == "arrow":
        folder = tmp_path / "saved"
        source.save_to_disk(str(folder))
        path.write_bytes(next(folder.glob("*.arrow")).read_bytes())
    elif suffix == "parquet":
        source.to_parquet(str(path))
    else:
        source.to_json(str(path))
    split = _load_statistics_split("wikipedia", "20200501.en", path)
    assert split["text"] == source["text"]
    assert statistics_data_identity(path)["files"][0]["size"] == path.stat().st_size


def test_explicit_saved_dataset_and_missing_path(tmp_path, monkeypatch):
    source = Dataset.from_dict({"text": ["Alice lives in Paris"]})
    source_path = tmp_path / "corpus"
    DatasetDict(train=source).save_to_disk(str(source_path))
    assert len(_load_statistics_split("wikipedia", "version", source_path)) == 1
    with pytest.raises(FileNotFoundError):
        _load_statistics_split("wikipedia", "version", tmp_path / "missing")


def test_local_content_digest_reuses_unchanged_file_and_detects_rewrite(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text":"Alice"}\n')
    _statistics_file_digest.cache_clear()
    original = statistics_data_identity(path)
    assert original == statistics_data_identity(path)
    assert _statistics_file_digest.cache_info().hits == 1
    path.write_text('{"text":"Rome"}\n')
    assert original != statistics_data_identity(path)
    assert _statistics_file_digest.cache_info().misses == 2


def test_incomplete_statistics_budget_fails_before_forward(tmp_path):
    model, tokenizer = tiny_model_and_tokenizer()
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text":"Alice lives in Paris"}\n')
    with pytest.raises(ValueError, match="fewer than requested"):
        layer_stats(
            model,
            tokenizer,
            "model.layers.0.mlp.down_proj",
            tmp_path / "stats",
            data_path=path,
            sample_size=2,
        )
    assert not (tmp_path / "stats").exists()


def test_statistics_use_local_contents_and_restore_model_state(tmp_path):
    model, tokenizer = tiny_model_and_tokenizer()
    model.train()
    next(model.parameters()).requires_grad_(False)
    original_states = [parameter.requires_grad for parameter in model.parameters()]
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text":"Alice lives in Paris"}\n{"text":"Bob lives in Rome"}\n')
    kwargs = dict(data_path=path, sample_size=2, max_length=16, batch_tokens=32)
    actual = layer_stats(
        model, tokenizer, "model.layers.0.mlp.down_proj", tmp_path / "stats", **kwargs
    )
    assert actual["mom2"].shape == (24, 24)
    assert actual["count"].item() == 8
    assert model.training
    assert original_states == [
        parameter.requires_grad for parameter in model.parameters()
    ]
    again = layer_stats(
        model, tokenizer, "model.layers.0.mlp.down_proj", tmp_path / "stats", **kwargs
    )
    torch.testing.assert_close(actual["mom2"], again["mom2"])
    assert len(list((tmp_path / "stats").rglob("*.pt"))) == 1


def test_native_statistics_preserve_explicit_options():
    editor = SimpleNamespace(
        implementation_variant="native_adapted",
        mom2_dataset_config="corpus-v2",
        mom2_data_path="local.arrow",
        mom2_batch_tokens=4096,
        mom2_max_length=512,
    )
    assert reference_stats_kwargs(editor) == dict(
        dataset_config="corpus-v2",
        data_path="local.arrow",
        batch_tokens=4096,
        max_length=512,
    )


@pytest.mark.parametrize(
    "kind,module_name", [(ROMEEditor, "rome"), (AlphaEditEditor, "alphaedit")]
)
def test_native_editors_forward_statistics_options(
    tmp_path, monkeypatch, kind, module_name
):
    import importlib

    module = importlib.import_module(f"trainer.edit.{module_name}")
    editor = make_editor(
        kind, tmp_path, mom2_dataset_config="local-version", mom2_max_length=16
    )
    calls = []

    def stats(*args, **kwargs):
        calls.append(kwargs)
        return {"mom2": torch.eye(24)}

    monkeypatch.setattr(module, "layer_stats", stats)
    if kind is ROMEEditor:
        editor._whiten_key(torch.ones(24), "model.layers.0.mlp.down_proj")
    else:
        editor._get_covariance("model.layers.0.mlp.down_proj")
    assert calls[0]["dataset_config"] == "local-version"
    assert calls[0]["batch_tokens"] == 32
    assert calls[0]["max_length"] == 16


def test_statistics_reject_model_or_corpus_replacement(tmp_path):
    editor = make_editor(MEMITEditor, tmp_path)
    validate_statistics_configuration(editor)
    # Ordinary sequential changes intentionally preserve the base C0.
    with torch.no_grad():
        next(editor.model.parameters()).add_(0.01)
    validate_statistics_configuration(editor)
    editor.model, _ = tiny_model_and_tokenizer()
    with pytest.raises(ValueError, match="fresh editor"):
        validate_statistics_configuration(editor)
    del editor._statistics_configuration
    validate_statistics_configuration(editor)
    editor.mom2_dataset_config = "different-version"
    with pytest.raises(ValueError, match="fresh editor"):
        validate_statistics_configuration(editor)


def test_alphaedit_preserves_explicit_subject_template(tmp_path, monkeypatch):
    import trainer.edit.alphaedit as module

    editor = make_editor(AlphaEditEditor, tmp_path, layers=[0])
    editor._projection_cache[0] = torch.eye(24)
    observed = []

    def value(model, tokenizer, request, layer, **kwargs):
        observed.append(request["prompt"])
        return torch.ones(16)

    def keys(model, tokenizer, prompts, subjects, module_name, **kwargs):
        observed.extend(prompts)
        return torch.ones((1, 24)), torch.zeros((1, 16))

    def current(model, tokenizer, prompts, subjects, layer, **kwargs):
        observed.extend(prompts)
        return torch.zeros((1, 16))

    monkeypatch.setattr(module, "compute_z", value)
    monkeypatch.setattr(module, "get_module_input_output_at_words", keys)
    monkeypatch.setattr(module, "get_layer_outputs_at_words", current)
    request = EditRequest(
        prompt="Alice knows Alice",
        prompt_template="Alice knows {}",
        subject="Alice",
        target_new="Paris",
    )
    result = editor.edit(request)
    assert result["success"], result
    assert observed and set(observed) == {"Alice knows {}"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_memit_factor_reuse_matches_dense_solve(tmp_path, monkeypatch, dtype):
    editor = make_editor(
        MEMITEditor, tmp_path, mom2_update_weight=3.0, covariance_ridge=0.01
    )
    basis = torch.randn(24, 24)
    covariance = basis @ basis.T + torch.eye(24)
    monkeypatch.setattr(editor, "_get_covariance", lambda name: covariance)
    original = torch.linalg.cholesky_ex
    calls = []

    def factor(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", factor)
    for count in (1, 3, 2):
        keys = torch.randn(24, count, dtype=dtype)
        system = (
            3.0 * covariance.to(dtype)
            + keys @ keys.T
            + 0.01 * torch.eye(24, dtype=dtype)
        )
        expected = torch.linalg.solve(system, keys)
        actual = editor._solve_adjusted_keys(keys, "rewrite")
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert len(calls) == 1
    editor.mom2_update_weight = 4.0
    editor._solve_adjusted_keys(keys, "rewrite")
    assert len(calls) == 2


def test_memit_singular_base_keeps_original_solve(tmp_path, monkeypatch):
    editor = make_editor(
        MEMITEditor, tmp_path, mom2_update_weight=1.0, covariance_ridge=0.0
    )
    covariance = torch.diag(torch.tensor([0.0, 1.0]))
    monkeypatch.setattr(editor, "_get_covariance", lambda name: covariance)
    keys = torch.tensor([[1.0], [0.0]])
    torch.testing.assert_close(editor._solve_adjusted_keys(keys, "rewrite"), keys)
    assert not editor._cov_factor_cache


def test_memit_asymmetric_external_covariance_keeps_direct_solve(tmp_path, monkeypatch):
    editor = make_editor(
        MEMITEditor, tmp_path, mom2_update_weight=1.0, covariance_ridge=0.0
    )
    covariance = torch.tensor([[2.0, 0.4], [0.1, 1.0]])
    monkeypatch.setattr(editor, "_get_covariance", lambda name: covariance)
    keys = torch.tensor([[1.0], [0.5]])
    expected = torch.linalg.solve(covariance + keys @ keys.T, keys)
    torch.testing.assert_close(editor._solve_adjusted_keys(keys, "rewrite"), expected)
    assert not editor._cov_factor_cache


def test_projection_metadata_binds_local_native_corpus_and_budget(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text":"Alice lives in Paris"}\n{"text":"Bob lives in Rome"}\n')
    editor = make_editor(
        AlphaEditEditor,
        tmp_path,
        mom2_data_path=str(path),
        mom2_dataset_config="local-v1",
    )
    original = editor._projection_metadata()
    assert original["dataset_config"] == "local-v1"
    assert original["batch_tokens"] == 32
    assert original["local_source"]["files"][0]["sha256"]
    editor.mom2_batch_tokens = 16
    assert original != editor._projection_metadata()


@pytest.mark.parametrize(
    "kind", [ROMEEditor, MEMITEditor, AlphaEditEditor, AnyEditEditor]
)
def test_tiny_qwen_edit_executes_and_failure_restores_weights(
    tmp_path, monkeypatch, kind
):
    editor = (
        make_editor(kind, tmp_path, mom2_adjustment=False)
        if kind in (ROMEEditor, MEMITEditor, AnyEditEditor)
        else make_editor(kind, tmp_path)
    )
    if kind is AlphaEditEditor:
        editor._projection_cache = {0: torch.eye(24), 1: torch.eye(24)}
    before = {
        name: value.detach().clone()
        for name, value in editor.model.state_dict().items()
    }
    request = EditRequest(prompt="Alice lives in", subject="Alice", target_new="Paris")
    result = editor.edit(request)
    assert result["success"], result
    assert any(
        not torch.equal(value, before[name])
        for name, value in editor.model.state_dict().items()
    )
    after = {
        name: value.detach().clone()
        for name, value in editor.model.state_dict().items()
    }
    # A downstream layer failure after writes must roll the public call back.
    if kind is ROMEEditor:
        original = editor._apply_rome_edit

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected failure")

        monkeypatch.setattr(editor, "_apply_rome_edit", fail)
    else:
        method = {
            MEMITEditor: "_apply_memit_edit",
            AlphaEditEditor: "_apply_alphaedit",
            AnyEditEditor: "_apply_joint_requests",
        }[kind]
        original = getattr(editor, method)

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected failure")

        monkeypatch.setattr(editor, method, fail)
    result = editor.edit(request)
    assert not result["success"] and result["edited_count"] == 0
    for name, value in editor.model.state_dict().items():
        torch.testing.assert_close(value, after[name], rtol=0, atol=0)


@pytest.mark.parametrize("kind", [ROMEEditor, MEMITEditor, AlphaEditEditor])
def test_nonfinite_update_is_not_reported_as_success(tmp_path, monkeypatch, kind):
    import importlib

    module = importlib.import_module(
        f"trainer.edit.{kind.__name__.removesuffix('Editor').lower()}"
    )
    editor = (
        make_editor(kind, tmp_path, mom2_adjustment=False)
        if kind in (ROMEEditor, MEMITEditor)
        else make_editor(kind, tmp_path)
    )
    if kind is AlphaEditEditor:
        editor._projection_cache = {0: torch.eye(24), 1: torch.eye(24)}
    monkeypatch.setattr(
        module, "compute_z", lambda *a, **k: torch.full((16,), float("nan"))
    )
    before = {
        name: value.detach().clone()
        for name, value in editor.model.state_dict().items()
    }
    result = editor.edit(
        EditRequest(prompt="Alice lives in", subject="Alice", target_new="Paris")
    )
    assert not result["success"] and result["edited_count"] == 0
    for name, value in editor.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind", [ROMEEditor, MEMITEditor, AlphaEditEditor, AnyEditEditor]
)
def test_reference_profiles_execute_tiny_qwen(tmp_path, monkeypatch, kind):
    import importlib

    module = importlib.import_module(
        f"trainer.edit.{kind.__name__.removesuffix('Editor').lower()}"
    )
    options = dict(
        implementation_variant="official_reference", v_num_grad_steps=3, v_loss_layer=2
    )
    if kind is not AnyEditEditor:
        options.update(
            v_loss_mode="final_logits" if kind is ROMEEditor else "intermediate_logits",
            kl_direction="edited_to_base",
        )
    if kind is MEMITEditor:
        options["edit_weight"] = 1.0
    editor = make_editor(kind, tmp_path, **options)
    monkeypatch.setattr(module, "layer_stats", lambda *a, **k: {"mom2": torch.eye(24)})
    if kind is AlphaEditEditor:
        editor._projection_cache = {0: torch.eye(24), 1: torch.eye(24)}
    before = {
        name: value.detach().clone()
        for name, value in editor.model.state_dict().items()
    }
    result = editor.edit(
        EditRequest(prompt="Alice lives in", subject="Alice", target_new="Paris")
    )
    assert result["success"], result
    assert any(
        not torch.equal(value, before[name])
        for name, value in editor.model.state_dict().items()
    )


def test_bfloat16_value_optimization_preserves_fp32_target(tmp_path):
    from trainer.edit.utils.compute_z import compute_z, get_layer_outputs_at_words

    model, tokenizer = tiny_model_and_tokenizer()
    model.to(torch.bfloat16)
    request = dict(prompt="Alice lives in", subject="Alice", target_new="Paris")
    initial = get_layer_outputs_at_words(
        model, tokenizer, [request["prompt"]], ["Alice"], 1
    )[0]
    target = compute_z(
        model,
        tokenizer,
        request,
        1,
        v_lr=1e-5,
        v_num_grad_steps=2,
        v_weight_decay=0.0,
        kl_factor=0.0,
        clamp_norm_factor=100.0,
    )
    assert initial.dtype == torch.bfloat16
    assert target.dtype == torch.float32
    assert not torch.equal(target, target.to(torch.bfloat16).float())
    assert (target - initial.float()).abs().max() > 0


def test_anyedit_bfloat16_boundaries_preserve_fp32_targets(tmp_path):
    editor = make_editor(AnyEditEditor, tmp_path, mom2_adjustment=False, v_lr=1e-5)
    editor.model.to(torch.bfloat16)
    editor.model.eval()
    _, _, targets = editor._compute_autoregressive_targets(
        EditRequest(prompt="Alice lives in", subject="Alice", target_new="Paris"), 1
    )
    assert targets.dtype == torch.float32
    assert not torch.equal(targets, targets.to(torch.bfloat16).float())
