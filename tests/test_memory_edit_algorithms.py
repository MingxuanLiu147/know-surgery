"""Memory-editor regressions with local tiny models and no downloads or GPUs."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BertConfig,
    BertModel,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    TrainingArguments,
)

from know_surgery.edit_data import file_sha256
from trainer.edit.base import EditRequest
from trainer.edit.ike import IKEEditor
from trainer.edit.serac import SERACEditor
from trainer.edit.wise import WISEEditor
from trainer.edit.wise_merge import WISEMergeEditor


ROOT = Path(__file__).resolve().parents[1]


def load_preparation():
    spec = importlib.util.spec_from_file_location(
        "memory_data_preparation", ROOT / "scripts/prepare_memory_editor_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenizer():
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[EOS]",
        "Alice",
        "Bob",
        "Carol",
        "Dave",
        "Erin",
        "Frank",
        "Grace",
        "where",
        "city",
        "home",
        "born",
        "Paris",
        "Rome",
        "Oslo",
        "Tokyo",
        "?",
        "unrelated",
        "neighbor",
        "answer",
    ]
    backend = Tokenizer(
        WordLevel(dict(zip(vocabulary, range(len(vocabulary)))), unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        eos_token="[EOS]",
    )


def tiny_lm():
    return GPT2LMHeadModel(
        GPT2Config(
            vocab_size=24,
            n_positions=64,
            n_embd=16,
            n_layer=1,
            n_head=2,
            resid_pdrop=0,
            embd_pdrop=0,
            attn_pdrop=0,
            eos_token_id=4,
            pad_token_id=0,
        )
    ).eval()


def trainer_args(path):
    return TrainingArguments(
        output_dir=str(path), report_to=[], use_cpu=True, disable_tqdm=True
    )


def auxiliary_rows():
    return [
        {
            "prompt": "Alice city ?",
            "target_new": "Paris",
            "scope_training_prompts": ["Alice home ?"],
            "scope_training_negatives": ["Bob city ?"],
        },
        {
            "prompt": "Carol city ?",
            "target_new": "Rome",
            "scope_training_prompts": ["Carol home ?"],
            "scope_training_negatives": ["Dave city ?"],
        },
    ]


@pytest.fixture
def trained_serac(tmp_path):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    base = tiny_lm()
    original = copy.deepcopy(base.state_dict())
    editor = SERACEditor(
        model=base,
        tokenizer=tokenizer(),
        args=trainer_args(tmp_path / "train"),
        scope_model=BertModel(
            BertConfig(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=64,
                hidden_dropout_prob=0,
                attention_probs_dropout_prob=0,
            )
        ),
        scope_tokenizer=tokenizer(),
        counterfactual_model=tiny_lm(),
        counterfactual_tokenizer=tokenizer(),
        max_length=64,
        aux_device="cpu",
    )
    editor.train_serac(auxiliary_rows(), num_epochs=1, batch_size=2, lr=1e-3)
    assert editor.training_metadata["optimizer_steps"] == 1
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    return editor


def test_serac_trains_two_auxiliaries_and_roundtrips_archive(trained_serac, tmp_path):
    editor = trained_serac
    for name in ("scope", "counterfactual"):
        assert (
            editor.training_metadata["initial_weights_sha256"][name]
            != editor.training_metadata["trained_weights_sha256"][name]
        )
    editor.edit(EditRequest("Erin city ?", "Erin", "Oslo"))
    before = editor.target_distribution("Erin home ?", "Oslo")
    archive = tmp_path / "archive.pt"
    editor.save_archive(archive)
    receipt = json.loads(archive.with_name(archive.name + ".metadata.json").read_text())
    assert receipt["archive_sha256"] == file_sha256(archive)
    assert receipt["edit_memory_count"] == 1
    loaded = SERACEditor(
        model=copy.deepcopy(editor.model),
        tokenizer=tokenizer(),
        args=trainer_args(tmp_path / "reload"),
        archive=str(archive),
        max_length=64,
        aux_device="cpu",
    )
    after = loaded.target_distribution("Erin home ?", "Oslo")
    torch.testing.assert_close(after[0], before[0], rtol=0, atol=0)
    assert torch.equal(after[1], before[1])


def test_serac_lazy_independent_reset_clears_archive_edits(trained_serac, tmp_path):
    editor = trained_serac
    editor.edit(EditRequest("Erin city ?", "Erin", "Oslo"))
    archive = tmp_path / "archive.pt"
    editor.save_archive(archive)
    loaded = SERACEditor(
        model=copy.deepcopy(editor.model),
        tokenizer=tokenizer(),
        args=trainer_args(tmp_path / "reload"),
        archive=str(archive),
        max_length=64,
        aux_device="cpu",
    )
    assert not loaded._is_initialized
    loaded.reset_independent_state()
    assert loaded._pretrained_loaded and not loaded.edit_memory
    assert not hasattr(loaded.model, "_edit_runtime")
    loaded.edit(EditRequest("Frank city ?", "Frank", "Tokyo"))
    assert [row["prompt"] for row in loaded.edit_memory] == ["Frank city ?"]
    loaded.reset_independent_state()
    assert not loaded.edit_memory


def test_serac_archive_cannot_override_reviewed_parameters(trained_serac, tmp_path):
    archive = tmp_path / "archive.pt"
    trained_serac.save_archive(archive)
    loaded = SERACEditor(
        model=copy.deepcopy(trained_serac.model),
        tokenizer=tokenizer(),
        args=trainer_args(tmp_path / "reload"),
        archive=str(archive),
        max_length=64,
        scope_threshold=0.9,
        aux_device="cpu",
    )
    with pytest.raises(ValueError, match="scope_threshold.*archive=0.5.*runtime=0.9"):
        loaded.load_archive(archive)
    assert loaded.scope_threshold == 0.9
    assert loaded.classifier is None and not loaded.edit_memory


def test_serac_auxiliary_training_leaves_no_benchmark_cache(trained_serac):
    assert not trained_serac.edit_memory
    assert all(not p.requires_grad for p in trained_serac.classifier.parameters())
    assert all(not p.requires_grad for p in trained_serac.replacement.parameters())
    with pytest.raises(ValueError, match="overlap"):
        trained_serac.edit(EditRequest("Alice city ?", "Alice", "Tokyo"))


def test_serac_hard_route_accepts_different_unused_padding_vocab_rows(
    trained_serac, monkeypatch
):
    editor = trained_serac
    # Qwen checkpoints share token IDs but can have different output padding.
    editor.model.resize_token_embeddings(28, mean_resizing=False)
    entry = {"prompt": "Erin city ?", "target_new": "Oslo"}
    monkeypatch.setattr(editor, "_retrieve", lambda prompt: (entry, 1.0))
    distribution, gold = editor.target_distribution("Erin home ?", "Oslo")
    assert distribution.shape == (1, 24)
    assert gold.tolist() == tokenizer().encode("Oslo", add_special_tokens=False)
    monkeypatch.setattr(editor, "_retrieve", lambda prompt: (entry, 0.0))
    distribution, gold = editor.target_distribution("Erin home ?", "Oslo")
    assert distribution.shape == (1, 28)
    assert gold.tolist() == tokenizer().encode("Oslo", add_special_tokens=False)
    editor.soft_weighting = True
    with pytest.raises(ValueError, match="distributions are incompatible"):
        editor.target_distribution("Erin home ?", "Oslo")


def test_ike_unicode_heldout_overlap_is_rejected():
    editor = object.__new__(IKEEditor)
    editor.demonstration_records = [
        {
            "prompt": "Ａlice city ?",
            "rephrase_prompts": ["Alice home ?"],
            "locality_prompts": ["Bob city ?"],
        }
    ]
    with pytest.raises(ValueError, match="overlaps"):
        editor._check_demonstration_split(EditRequest("alice CITY ?", "Alice", "Tokyo"))


def test_ike_zero_embeddings_cannot_silently_become_semantic_retrieval(monkeypatch):
    import trainer.edit.ike as module

    monkeypatch.setattr(
        module, "st_util", SimpleNamespace(normalize_embeddings=lambda x: x)
    )
    editor = object.__new__(IKEEditor)
    editor.model = torch.nn.Linear(1, 1)
    editor._sentence_model = SimpleNamespace(
        encode=lambda texts, **kw: torch.zeros(len(texts), 4)
    )
    with pytest.raises(ValueError, match="zero-norm"):
        editor._encode_queries(["Alice city ?"])


def test_wise_unicode_negative_overlap_is_rejected():
    request = EditRequest(
        "Alice city ?",
        "Alice",
        "Paris",
        rephrase_prompts=["Alice home ?"],
        scope_training_negatives=["Ａlice home ?"],
    )
    with pytest.raises(ValueError, match="overlap"):
        WISEEditor._scope_training_negatives(request)


def test_wise_real_edit_reset_and_failed_transaction_restore_routing(
    tmp_path, monkeypatch
):
    torch.manual_seed(4)
    torch.set_num_threads(1)
    model = tiny_lm()
    pristine = copy.deepcopy(model.state_dict())
    editor = WISEMergeEditor(
        model=model,
        tokenizer=tokenizer(),
        args=trainer_args(tmp_path),
        layers=[0],
        inner_params="transformer.h.0.mlp.c_proj",
        n_iter=2,
        edit_lr=0.1,
        save_freq=1,
        merge_freq=1,
        mask_ratio=1.0,
        density=1.0,
        context_templates=["{}"],
        activation_metric="paper",
    )
    request = EditRequest(
        "Alice city ?", "Alice", "Paris", scope_training_negatives=["Bob city ?"]
    )
    result = editor.edit(request)
    assert result["success"] and result["edited_count"] == 1
    adapter = editor._get_adapter()
    assert adapter.editing_total_cnt == 1 and torch.isfinite(
        torch.tensor(adapter._min_act)
    )
    previous_mask = adapter.attention_mask.clone()
    previous_positive_rows = adapter.positive_rows
    previous_weight = adapter.layer.weight.detach().clone()

    def failing_edit(request):
        adapter.attention_mask = torch.zeros(5, 5)
        adapter.positive_rows = 5
        with torch.no_grad():
            adapter.layer.weight.add_(1)
        raise RuntimeError("injected after routing mutation")

    monkeypatch.setattr(editor, "_apply_wise_edit", failing_edit)
    failed = editor.edit(request)
    assert not failed["success"]
    assert adapter.positive_rows == previous_positive_rows
    assert torch.equal(adapter.attention_mask, previous_mask)
    torch.testing.assert_close(adapter.layer.weight, previous_weight, rtol=0, atol=0)
    editor.reset_layer()
    assert not editor._adapter_installed
    assert editor._attention_mask_hook is None
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, pristine[name], rtol=0, atol=0)


def test_auxiliary_preparation_checks_plural_probes_and_raw_case_ids():
    module = load_preparation()
    with pytest.raises(ValueError, match="overlap"):
        module.validate_disjoint(
            [{"prompt": "A?", "locality_prompts": ["Ｆoo?"]}], [{"prompt": "foo?"}]
        )
    with pytest.raises(ValueError, match="overlap"):
        module.validate_disjoint(
            [{"case_id": 4, "prompt": "A?"}], [{"case_id": 4, "prompt": "B?"}]
        )


def test_auxiliary_preparation_skips_repeated_and_heldout_ids():
    module = load_preparation()

    def row(index, identity):
        return {
            "id": identity,
            "prompt": f"Q{index}",
            "subject": f"S{index}",
            "target_new": f"A{index}",
            "rephrase_prompt": f"R{index}",
            "locality": [{"prompt": f"L{index}", "ground_truth": f"N{index}"}],
        }

    splits, manifest = module.prepare(
        [
            row(0, "reserved"),
            row(1, "same"),
            row(2, "same"),
            row(3, "third"),
            row(4, "fourth"),
        ],
        [row(9, "reserved")],
        train_count=1,
        validation_count=1,
        negative_count=1,
        heldout_count=1,
    )
    assert manifest["selection"]["auxiliary"] == [1, 3, 4]
    assert splits["ike_demonstrations.json"][0]["id"] == "same"


def test_serac_model_asset_check_reads_no_weights_and_rejects_tokenizer_drift(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "train_serac_script", ROOT / "scripts/train_serac.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base, replacement, scope = (
        tmp_path / name for name in ("base", "replacement", "scope")
    )
    for path, size in ((base, 28), (replacement, 24)):
        GPT2Config(vocab_size=size, n_embd=16, n_layer=1, n_head=2).save_pretrained(
            path
        )
        tokenizer().save_pretrained(path)
    BertConfig(vocab_size=24, hidden_size=16).save_pretrained(scope)
    tokenizer().save_pretrained(scope)
    args = SimpleNamespace(
        model=str(base),
        counterfactual_model=str(replacement),
        scope_model=str(scope),
        distance_heads=1,
    )
    result = module.validate_model_assets(args)
    assert not result["weights_loaded"]
    assert result["matching_base_counterfactual_tokenizers"]
    assert not result["soft_weighting_supported"]
    changed = tokenizer()
    changed.add_tokens(["NEW"])
    changed.save_pretrained(replacement)
    GPT2Config(vocab_size=28, n_embd=16, n_layer=1, n_head=2).save_pretrained(
        replacement
    )
    with pytest.raises(ValueError, match="matching base/counterfactual tokenizers"):
        module.validate_model_assets(args)


def resume_editor(path):
    torch.set_num_threads(1)
    torch.manual_seed(314)
    return SERACEditor(
        model=tiny_lm(),
        tokenizer=tokenizer(),
        args=trainer_args(path),
        scope_model=BertModel(
            BertConfig(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=64,
                hidden_dropout_prob=0.2,
                attention_probs_dropout_prob=0.15,
            )
        ),
        scope_tokenizer=tokenizer(),
        counterfactual_model=GPT2LMHeadModel(
            GPT2Config(
                vocab_size=24,
                n_positions=64,
                n_embd=16,
                n_layer=1,
                n_head=2,
                resid_pdrop=0.2,
                embd_pdrop=0.15,
                attn_pdrop=0.1,
                eos_token_id=4,
                pad_token_id=0,
            )
        ),
        counterfactual_tokenizer=tokenizer(),
        max_length=64,
        aux_device="cpu",
    )


def resume_rows():
    return auxiliary_rows() + [
        {
            "prompt": "Erin city ?",
            "target_new": "Oslo",
            "scope_training_prompts": ["Erin home ?"],
            "scope_training_negatives": ["Frank city ?"],
        }
    ]
