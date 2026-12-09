"""AnyEdit consumes canonical C0 caches without changing its default protocol."""

import importlib
import json
import sys

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    TrainingArguments,
)

from scripts import prepare_rank_statistics as worker
from trainer.edit.anyedit import AnyEditEditor
from trainer.edit.checkpoint_identity import stream_model_persistent_state_sha256
from trainer.edit.utils.reference import reference_stats_kwargs

stats = importlib.import_module("trainer.edit.utils.layer_stats")
LAYER = "model.layers.0.mlp.down_proj"
EXECUTION_FIELDS = (
    "mom2_attention_policy",
    "mom2_query_chunk_size",
    "mom2_placement_policy",
    "mom2_execution_device",
    "mom2_checkpoint_every_batches",
    "mom2_require_cached",
)
QUERY = {
    "mom2_attention_policy": "qwen2_eager_query_chunked",
    "mom2_query_chunk_size": 256,
    "mom2_placement_policy": "qwen2_prefix",
    "mom2_execution_device": "cpu",
    "mom2_checkpoint_every_batches": 1,
}


@pytest.fixture(autouse=True)
def cpu_arithmetic():
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision(precision)


@pytest.fixture
def assets(tmp_path):
    torch.manual_seed(42)
    words = ["[PAD]", "[UNK]", "[EOS]", "one", "two", "three", "four"]
    backend = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]")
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
    model_path, corpus_path = tmp_path / "model", tmp_path / "corpus"
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    Dataset.from_dict(
        {"text": ["one two three " * (10 + i % 3) for i in range(6)]}
    ).save_to_disk(corpus_path)
    return model_path, corpus_path


def editor(assets, path, **overrides):
    model_path, corpus_path = assets
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, attn_implementation="eager"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    options = {
        "model": model,
        "processing_class": tokenizer,
        "args": TrainingArguments(
            output_dir=str(path / "output"), use_cpu=True, report_to=[]
        ),
        "layers": [0],
        "implementation_variant": "official_reference",
        "strategy": "memit_are",
        "mom2_data_path": str(corpus_path),
        "mom2_n_samples": 6,
        "mom2_max_length": 32,
        "mom2_batch_tokens": 32,
        "stats_dir": str(path / "stats"),
        "preservation_data_path": None,
        "require_preservation": False,
        "preservation_loss_weight": 0,
        "ft_epochs": 1,
    }
    return AnyEditEditor(**{**options, **overrides})


def no_statistics_forward(monkeypatch):
    monkeypatch.setattr(
        stats,
        "statistics_execution_context",
        lambda *a, **k: pytest.fail("cache-only lookup entered model execution"),
    )


def test_worker_cache_is_reused_offline_and_editor_state_round_trips(
    tmp_path, assets, monkeypatch
):
    source = editor(assets, tmp_path, **QUERY, mom2_require_cached=True)
    manifest = tmp_path / "worker.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_rank_statistics.py",
            "--model",
            str(assets[0]),
            "--data-path",
            str(assets[1]),
            "--stats-dir",
            source.stats_dir,
            "--layer",
            "0",
            "--manifest",
            str(manifest),
            "--profile-jsonl",
            str(tmp_path / "worker.jsonl"),
            "--sample-size",
            "6",
            "--dataset-config",
            "20220301.en",
            "--max-length",
            "32",
            "--batch-tokens",
            "32",
            "--dtype",
            "float32",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--checkpoint-every-batches",
            "1",
        ],
    )
    assert worker.main() == 0
    receipt = json.loads(manifest.read_text())
    assert receipt["status"] == "complete" and receipt["finite"] is True
    assert receipt["persistent_state_restored"] is True
    assert receipt["parameter_placement_dtype_grad_restored"] is True
    cache = next((tmp_path / "stats" / "v4").glob("*.pt"))
    payload = torch.load(cache, weights_only=True)
    no_statistics_forward(monkeypatch)
    covariance = source._get_covariance(LAYER)
    assert torch.equal(covariance, payload["mom2"])
    assert source._rank_config()["statistics_execution"] == receipt["execution"]
    state = tmp_path / "editor.pt"
    source.save_editor_state(state)
    target = editor(assets, tmp_path / "restored", **QUERY, mom2_require_cached=True)
    target.load_editor_state(state)
    assert torch.equal(target._get_covariance(LAYER), covariance)
    assert source.model.config._attn_implementation == "eager"


@pytest.mark.parametrize(
    "change",
    [
        {"mom2_query_chunk_size": 128},
        {"mom2_placement_policy": "model_default"},
        {"mom2_execution_device": "cuda:0"},
        {"mom2_dataset_config": "20200501.en"},
        {"mom2_sample_seed": 2},
        {"mom2_max_length": 24},
        {"mom2_batch_tokens": 64},
    ],
)
def test_cache_and_state_reject_other_statistics_identity(
    tmp_path, assets, monkeypatch, change
):
    source = editor(assets, tmp_path, **QUERY)
    expected = source._get_covariance(LAYER).clone()
    state = tmp_path / "editor.pt"
    source.save_editor_state(state)
    target = editor(assets, tmp_path, **{**QUERY, **change}, mom2_require_cached=True)
    no_statistics_forward(monkeypatch)
    with pytest.raises(ValueError, match="method/config/tokenizer mismatch"):
        target.load_editor_state(state)
    assert target._cov_cache == {}
    assert not hasattr(target, "_statistics_configuration")
    with pytest.raises(FileNotFoundError, match="Required complete"):
        target._get_covariance(LAYER)
    assert target._cov_cache == {}
    assert torch.equal(source._get_covariance(LAYER), expected)


def test_partial_cache_is_not_accepted_and_anyedit_resumes_exactly(
    tmp_path, assets, monkeypatch
):
    source = editor(assets, tmp_path, **QUERY)
    before = stream_model_persistent_state_sha256(source.model)
    forwards = []

    def fail_second_forward(*args):
        forwards.append(1)
        if len(forwards) == 2:
            assert list((tmp_path / "stats").rglob("*.partial.pt"))
            raise RuntimeError("injected statistics interruption")

    hook = source.model.register_forward_pre_hook(fail_second_forward)
    with pytest.raises(RuntimeError, match="injected statistics interruption"):
        source._get_covariance(LAYER)
    hook.remove()
    assert source._cov_cache == {}
    assert stream_model_persistent_state_sha256(source.model) == before
    partial = next((tmp_path / "stats").rglob("*.partial.pt"))
    saved = torch.load(partial, weights_only=True)
    assert saved["completed_batches"] == 1
    assert saved["metadata"]["dataset_config"] == "20220301.en"
    with monkeypatch.context() as context:
        no_statistics_forward(context)
        cached = editor(assets, tmp_path, **QUERY, mom2_require_cached=True)
        with pytest.raises(FileNotFoundError, match="Required complete"):
            cached._get_covariance(LAYER)
    resumed = editor(assets, tmp_path, **QUERY)
    actual = resumed._get_covariance(LAYER)
    assert not partial.exists()
    full = editor(assets, tmp_path / "uninterrupted", **QUERY)
    expected = full._get_covariance(LAYER)
    assert torch.equal(actual, expected)
    assert stream_model_persistent_state_sha256(resumed.model) == before
    assert resumed.model.config._attn_implementation == "eager"


def test_legacy_default_cache_and_continuation_keep_their_identity(
    tmp_path, assets, monkeypatch
):
    legacy = editor(assets, tmp_path)
    for name in EXECUTION_FIELDS:
        delattr(legacy, name)
    expected = legacy._get_covariance(LAYER).clone()
    state = tmp_path / "legacy.pt"
    legacy.save_editor_state(state)
    cache = next((tmp_path / "stats" / "v3").glob("*.pt"))
    payload = torch.load(cache, weights_only=True)
    assert "statistics_execution" not in payload["metadata"]
    current = editor(assets, tmp_path, mom2_require_cached=True)
    assert current._rank_config() == legacy._rank_config()
    assert "statistics_execution" not in current._projection_metadata()
    no_statistics_forward(monkeypatch)
    assert torch.equal(current._get_covariance(LAYER), expected)
    restored = editor(assets, tmp_path / "restored", mom2_require_cached=True)
    restored.load_editor_state(state)
    assert torch.equal(restored._get_covariance(LAYER), expected)
    explicit = editor(assets, tmp_path, **QUERY, mom2_require_cached=True)
    with pytest.raises(ValueError, match="method/config/tokenizer mismatch"):
        explicit.load_editor_state(state)
    with pytest.raises(FileNotFoundError, match="Required complete"):
        explicit._get_covariance(LAYER)


def test_anyedit_science_defaults_and_worker_resource_defaults_are_preserved(
    tmp_path, assets
):
    default = editor(
        assets,
        tmp_path,
        mom2_max_length=None,
        mom2_batch_tokens=None,
        mom2_n_samples=100_000,
    )
    assert default.target_prefix is None
    assert default.mom2_dataset_config == "20220301.en"
    assert default.mom2_sample_seed == 1
    assert default.mom2_n_samples == 100_000
    assert reference_stats_kwargs(default) == {
        "dataset_config": "20220301.en",
        "data_path": str(assets[1]),
        "batch_tokens": 12288,
        "max_length": 4096,
        "checkpoint_every_batches": 100,
        "sample_policy": "upstream_random",
        "sample_seed": 1,
    }
    arguments = worker.parser().parse_args(
        [
            "--model",
            "model",
            "--data-path",
            "corpus",
            "--stats-dir",
            "stats",
            "--layer",
            "0",
            "--manifest",
            "manifest.json",
            "--profile-jsonl",
            "profile.jsonl",
        ]
    )
    assert arguments.dataset_config == "20200501.en"
    assert arguments.max_length == arguments.batch_tokens == 32768
