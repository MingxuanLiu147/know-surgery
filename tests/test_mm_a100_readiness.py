"""Regression checks for the multimodal A100 preparation fixes; CPU only."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trainer.unlearn.mm_kl_min import retain_kl_divergence  # noqa: E402
from trainer.unlearn.mmunlearner import MMUnlearner  # noqa: E402
from trainer.unlearn.sfron import (  # noqa: E402
    generate_saliency_mask,
    load_and_validate_saliency_mask,
)
from test_mm_vkd import collate, example, tiny_model  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(19)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def adapter_module():
    spec = importlib.util.spec_from_file_location(
        "mm_adapter_readiness",
        Path(__file__).resolve().parents[1] / "src/model/multimodal.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("family", ["qwen2_vl", "qwen2_5_vl"])
def test_language_lora_never_updates_visual_tower(monkeypatch, adapter_module, family):
    model = tiny_model(family)
    visual_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if ".visual." in n
    }
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(
        adapter_module.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *_a, **_k: model,
    )
    monkeypatch.setattr(
        adapter_module.AutoProcessor, "from_pretrained", lambda *_a, **_k: processor
    )
    cfg = OmegaConf.create(
        {
            "model_path": "unused",
            "lora": {
                "enabled": True,
                "r": 8,
                "alpha": 16,
                "dropout": 0.1,
                "init_lora_weights": True,
                "target_policy": "explicit-language-projections",
                "target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            },
        }
    )
    adapted, _ = adapter_module.get_mm_model(cfg)
    targets = [n for n, m in adapted.named_modules() if hasattr(m, "lora_A")]
    assert len(targets) == 7
    assert all("language_model." in n for n in targets)
    assert all(
        "language_model." in n for n, p in adapted.named_parameters() if p.requires_grad
    )
    before = {n: p.clone() for n, p in adapted.named_parameters() if p.requires_grad}
    optimizer = torch.optim.Adam(adapted.parameters(), lr=1e-3)
    adapted.train()
    adapted(**collate([example()])).loss.backward()
    optimizer.step()
    assert any(
        not torch.equal(before[n], p)
        for n, p in adapted.named_parameters()
        if n in before
    )
    for n, p in model.named_parameters():
        if n in visual_before:
            assert torch.equal(visual_before[n], p)


@pytest.mark.parametrize(
    "training,preserve", [(True, True), (False, None), (True, False)]
)
def test_processor_checkpoint_policy(
    monkeypatch, tmp_path, adapter_module, training, preserve
):
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {"image_processor_type": "Qwen2VLImageProcessor", "max_pixels": 200704}
        )
    )
    calls = []

    def processor_load(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

    monkeypatch.setattr(
        adapter_module.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *_a, **_k: torch.nn.Linear(2, 2),
    )
    monkeypatch.setattr(adapter_module.AutoProcessor, "from_pretrained", processor_load)
    cfg = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "processor_path": "base-cache",
            "processor_args": {"max_pixels": 1003520},
        }
    )
    if preserve is not None:
        cfg.preserve_saved_processor = preserve
    adapter_module.get_mm_model(cfg, for_training=training)
    path, kwargs = calls[0]
    if not training or preserve:
        assert path == str(tmp_path)
        assert "max_pixels" not in kwargs
        assert kwargs["use_fast"] is False
    else:
        assert path == "base-cache"
        assert kwargs["max_pixels"] == 1003520


@pytest.mark.parametrize("mode", ["token_mean", "mip_batchmean_all_tokens"])
def test_bf16_kl_has_no_false_update_for_identical_logits(mode):
    logits = torch.randn(2, 7, 128).bfloat16().requires_grad_()
    loss = retain_kl_divergence(
        logits,
        logits.detach().clone(),
        {"attention_mask": torch.ones(2, 7)},
        normalization=mode,
        chunk_size=3,
    )
    loss.backward()
    assert loss.dtype == torch.float32
    assert abs(loss.item()) < 1e-7
    assert logits.grad.float().norm().item() < 1e-6


def test_mip_kl_matches_full_batchmean_including_padding():
    current = torch.randn(2, 5, 11, requires_grad=True)
    reference = torch.randn_like(current)
    batch = {"attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])}
    actual = retain_kl_divergence(
        current,
        reference,
        batch,
        normalization="mip_batchmean_all_tokens",
        chunk_size=3,
    )
    expected = F.kl_div(
        F.log_softmax(current, -1), F.softmax(reference, -1), reduction="batchmean"
    )
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, current, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, current)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_mmunlearner_rejects_rounded_away_bf16_updates():
    with pytest.raises(ValueError, match="FP32 trainable weights"):
        MMUnlearner(
            model=torch.nn.Linear(2, 2).bfloat16(),
            processor=None,
            forget_loader=[],
            grad_mask_path="not-loaded",
        )


def test_fisher_cache_is_bound_to_training_source(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 1)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return SimpleNamespace(loss=self.proj(x).square().mean())

    model = Model()
    loader = DataLoader([{"x": torch.tensor([1.0, 2.0])}], batch_size=1)

    def run(source):
        return generate_saliency_mask(
            model,
            loader,
            loader,
            ["proj"],
            save_path=tmp_path,
            metadata={"training_source": source, "checkpoint_id": "tiny"},
            return_artifact=True,
        )

    run("profile_qa")
    assert model.calls == 2
    run("profile_qa")
    assert model.calls == 2
    result = run("ft_data")
    assert model.calls == 4
    assert all(v.dtype == torch.float32 for v in result["forget_grad"].values())
    mask_path = tmp_path / "final_mask.pt"
    torch.save(result, mask_path)
    with pytest.raises(ValueError, match="mask/data protocol"):
        load_and_validate_saliency_mask(
            mask_path, model, expected_metadata={"training_source": "profile_qa"}
        )
    validated, _ = load_and_validate_saliency_mask(
        mask_path, model, expected_metadata={"training_source": "ft_data"}
    )
    assert validated.keys() == result["weight"].keys()
