"""Keep fixed rank-editor caches bound to their original attention policy."""

import copy
import importlib

import pytest
import torch
from datasets import Dataset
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
from trainer.edit.utils.reference import validate_statistics_configuration

EDITORS = [ROMEEditor, MEMITEditor, AlphaEditEditor, AnyEditEditor]
PROJECTED_EDITORS = [AlphaEditEditor, AnyEditEditor]


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_editor(kind, path, monkeypatch, **statistics_options):
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    words = ["[PAD]", "[UNK]", "[EOS]", "Alice", "Bob", "lives", "in", "Paris", "Rome"]
    backend = Tokenizer(
        models.WordLevel(
            {word: index for index, word in enumerate(words)}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(words),
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
            attn_implementation="eager",
        )
    )
    options = dict(
        model=model,
        processing_class=tokenizer,
        layers=[0],
        args=TrainingArguments(output_dir=str(path), use_cpu=True, report_to=[]),
        v_num_grad_steps=1,
        v_lr=0.01,
        v_loss_layer=1,
        v_weight_decay=0,
        mom2_n_samples=2,
        mom2_batch_tokens=32,
        stats_dir=str(path / "stats"),
    )
    if kind is AnyEditEditor:
        options.update(
            preservation_data_path=None,
            require_preservation=False,
            preservation_loss_weight=0,
            ft_epochs=1,
        )
    else:
        options.update(context_templates=["{}"], kl_factor=0)
    if kind in PROJECTED_EDITORS:
        options["projection_path"] = str(path / "projection.pt")
    options.update(statistics_options)
    editor = kind(**options)
    module = importlib.import_module(
        f"trainer.edit.{kind.__name__.removesuffix('Editor').lower()}"
    )
    calls = []

    def statistics(*args, **kwargs):
        calls.append(editor.model.config._attn_implementation)
        return {"mom2": torch.eye(12)}

    monkeypatch.setattr(module, "layer_stats", statistics)
    rank_state = importlib.import_module("trainer.edit.rank_state")
    split = Dataset.from_dict({"text": ["Alice lives in Paris", "Bob lives in Rome"]})
    monkeypatch.setattr(rank_state, "_load_statistics_split", lambda *a, **k: split)
    return editor, calls


def covariance(editor):
    name = editor.rewrite_module_tmp.format(0)
    if isinstance(editor, ROMEEditor):
        return editor._whiten_key(torch.ones(12), name)
    return editor._get_covariance(name)


def projection(editor):
    if isinstance(editor, AlphaEditEditor):
        return editor._compute_nullspace_projections([0])[0]
    return editor._get_projection(0, editor.rewrite_module_tmp.format(0))


QUERY_STATISTICS = {
    "mom2_attention_policy": "qwen2_eager_query_chunked",
    "mom2_query_chunk_size": 256,
    "mom2_placement_policy": "qwen2_prefix",
    "mom2_require_cached": True,
}


@pytest.mark.parametrize("kind", EDITORS)
def test_statistics_variant_reaches_covariance_without_changing_edit_attention(
    tmp_path, monkeypatch, kind
):
    editor, _ = make_editor(kind, tmp_path, monkeypatch, **QUERY_STATISTICS)
    module = importlib.import_module(
        f"trainer.edit.{kind.__name__.removesuffix('Editor').lower()}"
    )
    calls = []

    def statistics(*args, **kwargs):
        calls.append(kwargs)
        assert editor.model.config._attn_implementation == "eager"
        return {"mom2": torch.eye(12)}

    monkeypatch.setattr(module, "layer_stats", statistics)
    covariance(editor)
    assert len(calls) == 1
    assert calls[0]["attention_policy"] == "qwen2_eager_query_chunked"
    assert calls[0]["query_chunk_size"] == 256
    assert calls[0]["placement_policy"] == "qwen2_prefix"
    assert calls[0]["cache_only"] is True
    assert editor.model.config._attn_implementation == "eager"


@pytest.mark.parametrize("kind", EDITORS)
@pytest.mark.parametrize(
    "field,value",
    [("mom2_query_chunk_size", 128), ("mom2_placement_policy", "model_default")],
)
def test_fixed_covariance_rejects_changed_statistics_execution(
    tmp_path, monkeypatch, kind, field, value
):
    editor, calls = make_editor(kind, tmp_path, monkeypatch, **QUERY_STATISTICS)
    expected = covariance(editor).clone()
    original = getattr(editor, field)
    setattr(editor, field, value)
    with pytest.raises(ValueError, match="attention policy"):
        covariance(editor)
    setattr(editor, field, original)
    torch.testing.assert_close(covariance(editor), expected, rtol=0, atol=0)
    assert calls == ["eager"]


def test_projection_rejects_different_statistics_chunk_before_loading(
    tmp_path, monkeypatch
):
    source, _ = make_editor(
        AlphaEditEditor, tmp_path / "source", monkeypatch, **QUERY_STATISTICS
    )
    source._projection_cache = {0: torch.eye(12)}
    source._save_rank_projections()
    payload = torch.load(source.projection_path, weights_only=True)
    assert "statistics_execution" in payload["metadata"]
    target, _ = make_editor(
        AlphaEditEditor,
        tmp_path / "target",
        monkeypatch,
        **{**QUERY_STATISTICS, "mom2_query_chunk_size": 128},
    )
    target.projection_path = source.projection_path
    with pytest.raises(ValueError, match="Projection cache identity"):
        target._load_rank_projections()
    assert target._projection_cache == {}


def test_projection_rejects_changed_statistics_implementation_in_memory(
    tmp_path, monkeypatch
):
    editor, _ = make_editor(AlphaEditEditor, tmp_path, monkeypatch, **QUERY_STATISTICS)
    expected = projection(editor).clone()
    context = importlib.import_module("trainer.edit.utils.statistics_context")
    identify = context.statistics_execution_identity

    def changed(*args, **kwargs):
        return {**identify(*args, **kwargs), "test_changed_implementation": True}

    monkeypatch.setattr(context, "statistics_execution_identity", changed)
    with pytest.raises(ValueError, match="attention policy"):
        projection(editor)
    monkeypatch.setattr(context, "statistics_execution_identity", identify)
    torch.testing.assert_close(projection(editor), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", EDITORS)
def test_statistics_validation_can_check_without_binding(tmp_path, monkeypatch, kind):
    editor, _ = make_editor(kind, tmp_path, monkeypatch)
    validate_statistics_configuration(editor, bind=False)
    assert not hasattr(editor, "_statistics_configuration")
    validate_statistics_configuration(editor)
    original = editor._statistics_configuration
    validate_statistics_configuration(editor, bind=False)
    assert editor._statistics_configuration is original


def test_direct_projection_io_rejects_changed_execution_from_first_metadata(
    tmp_path, monkeypatch
):
    editor, _ = make_editor(AlphaEditEditor, tmp_path, monkeypatch, **QUERY_STATISTICS)
    metadata = editor._projection_metadata()
    original_identity = copy.deepcopy(metadata["source_model"])
    original_binding = editor._statistics_configuration
    editor._projection_cache = {0: torch.eye(12)}
    editor._save_rank_projections()
    state_path = tmp_path / "state.pt"
    editor.save_editor_state(state_path)
    original_files = {
        editor.projection_path: editor.projection_path.read_bytes(),
        state_path: state_path.read_bytes(),
    }
    context = importlib.import_module("trainer.edit.utils.statistics_context")
    identify = context.statistics_execution_identity

    def changed(*args, **kwargs):
        return {**identify(*args, **kwargs), "test_changed_implementation": True}

    monkeypatch.setattr(context, "statistics_execution_identity", changed)
    for operation in (
        editor._projection_metadata,
        editor._load_rank_projections,
        editor._save_rank_projections,
        lambda: editor.save_editor_state(tmp_path / "invalid.pt"),
        lambda: editor.load_editor_state(state_path),
    ):
        with pytest.raises(ValueError, match="attention policy"):
            operation()
    assert not (tmp_path / "invalid.pt").exists()
    assert editor._statistics_configuration is original_binding
    assert editor._projection_source_identity == original_identity
    for path, contents in original_files.items():
        assert path.read_bytes() == contents
    monkeypatch.setattr(context, "statistics_execution_identity", identify)
    with torch.no_grad():
        next(editor.model.parameters()).add_(0.125)
    assert editor._projection_metadata() == metadata


def test_fresh_state_load_rejects_changed_execution_without_binding_or_mutation(
    tmp_path, monkeypatch
):
    source, _ = make_editor(
        AlphaEditEditor, tmp_path / "source", monkeypatch, **QUERY_STATISTICS
    )
    source._projection_metadata()
    source._projection_cache = {0: torch.eye(12)}
    state_path = tmp_path / "state.pt"
    source.save_editor_state(state_path)
    saved = torch.load(state_path, weights_only=True)
    assert "statistics_execution" in saved["config"]
    context = importlib.import_module("trainer.edit.utils.statistics_context")
    identify = context.statistics_execution_identity

    def changed(*args, **kwargs):
        return {**identify(*args, **kwargs), "test_changed_implementation": True}

    monkeypatch.setattr(context, "statistics_execution_identity", changed)
    target, _ = make_editor(
        AlphaEditEditor, tmp_path / "target", monkeypatch, **QUERY_STATISTICS
    )
    original = {
        name: getattr(target, name)
        for name in (
            "_projection_cache",
            "_sequential_key_cache",
            "_cov_cache",
            "edit_history",
            "context_templates",
        )
    }
    with pytest.raises(ValueError, match="method/config/tokenizer mismatch"):
        target.load_editor_state(state_path)
    assert not hasattr(target, "_statistics_configuration")
    assert not hasattr(target, "_projection_source_identity")
    for name, value in original.items():
        assert getattr(target, name) is value
    monkeypatch.setattr(context, "statistics_execution_identity", identify)
    target.load_editor_state(state_path)
    assert (
        target._statistics_configuration["statistics_execution"]
        == saved["config"]["statistics_execution"]
    )
    assert target._projection_source_identity == source._projection_source_identity


def test_default_projection_and_state_config_do_not_add_execution_metadata(
    tmp_path, monkeypatch
):
    editor, _ = make_editor(AlphaEditEditor, tmp_path, monkeypatch)
    assert "statistics_execution" not in editor._rank_config()
    assert "statistics_execution" not in editor._projection_metadata()


@pytest.mark.parametrize("kind", EDITORS)
def test_covariance_cache_rejects_backend_change_and_keeps_c0_after_edits(
    tmp_path, monkeypatch, kind
):
    editor, calls = make_editor(kind, tmp_path, monkeypatch)
    original = covariance(editor).clone()
    binding = copy.deepcopy(editor._statistics_configuration)
    editor.model.set_attn_implementation("sdpa")
    with pytest.raises(ValueError, match="attention policy"):
        covariance(editor)
    assert calls == ["eager"]
    assert editor._statistics_configuration == binding
    editor.model.set_attn_implementation("eager")
    torch.testing.assert_close(covariance(editor), original, rtol=0, atol=0)
    with torch.no_grad():
        next(editor.model.parameters()).add_(0.125)
    torch.testing.assert_close(covariance(editor), original, rtol=0, atol=0)
    assert calls == ["eager"]
    assert editor._statistics_configuration == binding


@pytest.mark.parametrize("kind", PROJECTED_EDITORS)
def test_projection_hits_and_io_keep_first_base_identity_and_policy(
    tmp_path, monkeypatch, kind
):
    editor, _ = make_editor(kind, tmp_path, monkeypatch)
    rank_state = importlib.import_module("trainer.edit.rank_state")
    identity_calls = []
    original_identity = rank_state.model_cache_identity

    def identify(model):
        identity_calls.append(1)
        return original_identity(model)

    monkeypatch.setattr(rank_state, "model_cache_identity", identify)
    original_metadata = editor._projection_metadata()
    base_identity = copy.deepcopy(original_metadata["source_model"])
    editor._projection_cache = {0: torch.eye(12)}
    expected = projection(editor).clone()
    editor._save_rank_projections()
    state_path = tmp_path / "state.pt"
    editor.save_editor_state(state_path)
    projection_bytes = editor.projection_path.read_bytes()
    state_bytes = state_path.read_bytes()
    editor.model.set_attn_implementation("sdpa")
    for operation in (
        editor._projection_metadata,
        lambda: projection(editor),
        editor._load_rank_projections,
        editor._save_rank_projections,
        lambda: editor.save_editor_state(tmp_path / "invalid.pt"),
        lambda: editor.load_editor_state(state_path),
    ):
        with pytest.raises(ValueError, match="attention policy"):
            operation()
    assert not (tmp_path / "invalid.pt").exists()
    assert editor.projection_path.read_bytes() == projection_bytes
    assert state_path.read_bytes() == state_bytes
    assert editor._projection_source_identity == base_identity
    editor.model.set_attn_implementation("eager")
    torch.testing.assert_close(projection(editor), expected, rtol=0, atol=0)
    with torch.no_grad():
        next(editor.model.parameters()).add_(0.125)
    assert editor._projection_metadata()["source_model"] == base_identity
    editor._save_rank_projections()
    assert identity_calls == [1]
    editor.save_editor_state(tmp_path / "edited.pt")
    edited = torch.load(tmp_path / "edited.pt", weights_only=True)
    assert edited["projection_source_identity"] == base_identity
    assert (
        edited["edited_model_identity"]["state_sha256"] != base_identity["state_sha256"]
    )


@pytest.mark.parametrize("kind", PROJECTED_EDITORS)
@pytest.mark.parametrize("cache", ["projections", "sequential_keys", "covariances"])
def test_state_load_rejects_cross_backend_or_unbound_cache_atomically(
    tmp_path, monkeypatch, kind, cache
):
    source, _ = make_editor(kind, tmp_path / "source", monkeypatch)
    validate_statistics_configuration(source)
    attribute = {
        "projections": "_projection_cache",
        "sequential_keys": "_sequential_key_cache",
        "covariances": "_cov_cache",
    }[cache]
    key = source.rewrite_module_tmp.format(0) if cache == "covariances" else 0
    setattr(source, attribute, {key: torch.eye(12)})
    path = tmp_path / "state.pt"
    source.save_editor_state(path)
    saved = torch.load(path, weights_only=True)
    assert saved["projection_source_identity"] is None
    target, _ = make_editor(kind, tmp_path / "target", monkeypatch)
    before = {
        name: getattr(target, name)
        for name in (
            "_projection_cache",
            "_sequential_key_cache",
            "_cov_cache",
            "edit_history",
        )
    }
    target.model.set_attn_implementation("sdpa")
    with pytest.raises(ValueError, match="attention policy"):
        target.load_editor_state(path)
    for name, value in before.items():
        assert getattr(target, name) is value
    assert not hasattr(target, "_statistics_configuration")
    saved.pop("attention_implementation")
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    target.model.set_attn_implementation("eager")
    with pytest.raises(ValueError, match="attention policy"):
        target.load_editor_state(legacy)
    for name, value in before.items():
        assert getattr(target, name) is value
    assert not hasattr(target, "_statistics_configuration")
    target.load_editor_state(path)
    assert target._statistics_configuration["attention_implementation"] == "eager"
    target.model.set_attn_implementation("sdpa")
    with pytest.raises(ValueError, match="attention policy"):
        covariance(target)


@pytest.mark.parametrize("kind", PROJECTED_EDITORS)
def test_empty_legacy_state_can_bind_current_policy(tmp_path, monkeypatch, kind):
    source, _ = make_editor(kind, tmp_path / "source", monkeypatch)
    path = tmp_path / "state.pt"
    source.save_editor_state(path)
    payload = torch.load(path, weights_only=True)
    payload.pop("attention_implementation")
    torch.save(payload, path)
    target, _ = make_editor(kind, tmp_path / "target", monkeypatch)
    target.model.set_attn_implementation("sdpa")
    target.load_editor_state(path)
    assert target._statistics_configuration["attention_implementation"] == "sdpa"


@pytest.mark.parametrize("kind", EDITORS)
def test_continued_edit_rejects_changed_policy_and_resumes_original_policy(
    tmp_path, monkeypatch, kind
):
    editor, _ = make_editor(kind, tmp_path, monkeypatch)
    covariance(editor)
    before = copy.deepcopy(editor.model.state_dict())
    request = EditRequest(prompt="Alice lives in", subject="Alice", target_new="Paris")
    editor.model.set_attn_implementation("sdpa")
    failed = editor.edit(request)
    assert not failed["success"] and failed["edited_count"] == 0
    assert "attention policy" in failed["error"]
    for name, value in before.items():
        torch.testing.assert_close(
            value, editor.model.state_dict()[name], rtol=0, atol=0
        )
    assert not editor.edit_history
    editor.model.set_attn_implementation("eager")
    completed = editor.edit(request)
    assert completed["success"], completed
    assert completed["edited_count"] == 1
