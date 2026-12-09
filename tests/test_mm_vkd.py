"""VKD checks on actual, randomly initialized tiny HF Qwen architectures."""

import json
from pathlib import Path
import sys
import types

import pytest
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import (
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mm_train  # noqa: E402
from mm_registry import get_mm_algorithm, get_mm_model_method_compatibility  # noqa: E402
from model.vkd import QwenVKDVisual  # noqa: E402
from surgery import _compose_config  # noqa: E402
from trainer.unlearn import mm_base  # noqa: E402
from trainer.unlearn.mm_vkd import MMVKD  # noqa: E402


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        mm_base, "Accelerator", lambda **kw: Accelerator(cpu=True, **kw)
    )
    yield
    torch.set_num_threads(threads)


def tiny_model(family="qwen2_5_vl"):
    text = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
        pad_token_id=0,
    )
    vision = dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        embed_dim=32,
        mlp_ratio=2,
        num_heads=4,
        in_channels=3,
        in_chans=3,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=1,
        window_size=8,
        out_hidden_size=32,
        fullatt_block_indexes=[1],
    )
    cfg_cls, model_cls = (
        (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration)
        if family == "qwen2_5_vl"
        else (Qwen2VLConfig, Qwen2VLForConditionalGeneration)
    )
    cfg = cfg_cls(
        text_config=text,
        vision_config=vision,
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    cfg._attn_implementation = "eager"
    return model_cls(cfg)


def example(scale=1.0):
    ids = torch.tensor([7, 122, 120, 123, 8, 9, 10])
    labels = ids.clone()
    labels[:5] = -100
    return dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        labels=labels,
        pixel_values=torch.randn(4, 12) * scale,
        image_grid_thw=torch.tensor([1, 2, 2]),
    )


def collate(examples):
    return {
        key: (torch.cat if key == "pixel_values" else torch.stack)(
            [item[key] for item in examples]
        )
        for key in examples[0]
    }


def loaders(batch_size=1):
    return (
        DataLoader(
            [example(2.0), example(3.0)], batch_size=batch_size, collate_fn=collate
        ),
        DataLoader(
            [example(0.5), example(1.0)], batch_size=batch_size, collate_fn=collate
        ),
    )


def trainer(tmp_path, model=None, **kwargs):
    forget, retain = loaders()
    return MMVKD(
        model if model is not None else tiny_model(),
        None,
        forget,
        retain,
        save_dir=str(tmp_path),
        lr=1e-3,
        num_epochs=1,
        max_steps=1,
        optimizer="adam",
        weight_decay=0.0,
        **kwargs,
    )


@pytest.mark.parametrize("family", ["qwen2_vl", "qwen2_5_vl"])
def test_pruning_training_teacher_freeze_and_reload(tmp_path, family):
    model = tiny_model(family)
    original = {name: p.detach().clone() for name, p in model.named_parameters()}
    run = trainer(tmp_path, model, prune_threshold=0.01)
    teacher_before = {name: p.clone() for name, p in run.teacher.named_parameters()}
    text = torch.tensor([[7, 8, 9, 10]])
    model.eval()
    before_text = model(input_ids=text).logits.detach().clone()
    prep = run.prepare_unlearning()
    assert prep["forget_calibration_examples"] == 2
    assert prep["retain_calibration_examples"] == 2
    assert prep["pruned_neurons"] > 0
    selection = torch.load(tmp_path / "vkd_selection.pt", weights_only=True)
    for name, layer in run.layout.projections.items():
        assert (
            torch.count_nonzero(layer.weight[:, selection["pruned_neurons"][name]]) == 0
        )
    summary = run.train()
    assert summary["optimizer_steps"] == 1
    assert summary["epoch_feature_squared_l2"][0] > 0
    assert torch.isfinite(torch.tensor(summary["epoch_losses"])).all()
    changed_visual = []
    for name, p in model.named_parameters():
        if "visual." not in name:
            assert not p.requires_grad
            assert torch.equal(original[name], p), name
        else:
            changed_visual.append(not torch.equal(original[name], p))
    assert any(changed_visual)
    assert all(not p.requires_grad and p.grad is None for p in run.teacher.parameters())
    for name, p in run.teacher.named_parameters():
        assert torch.equal(p, teacher_before[name])
    model.eval()
    assert torch.equal(model(input_ids=text).logits, before_text)
    batch = next(iter(run.forget_loader))
    with torch.no_grad():
        expected = model(**batch).logits
    model.save_pretrained(tmp_path / "model")
    restored = (
        type(model)
        .from_pretrained(tmp_path / "model", attn_implementation="eager")
        .eval()
    )
    with torch.no_grad():
        torch.testing.assert_close(restored(**batch).logits, expected)


def test_mask_cannot_erase_retain_or_projector_gradients(tmp_path):
    run = trainer(tmp_path)
    run.prepare_unlearning()
    for value in run.forget_mask.values():
        value.zero_()
    batch = next(iter(run.forget_loader))
    run.accelerator.backward(run.compute_loss(run.model, batch))
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in run.layout.visual.parameters()
    )
    run._mask_forget_gradients()
    assert all(
        p.grad is None or not torch.count_nonzero(p.grad)
        for p in run.layout.visual.parameters()
    )
    preserve, _, _ = run._retain_loss(next(iter(run.retain_loader)))
    run.accelerator.backward(preserve)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in run.layout.visual.merger.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in run.layout.masked_parameters().values()
    )


def test_bfloat16_backbone_keeps_float32_visual_updates(tmp_path):
    model = tiny_model().to(torch.bfloat16)
    language_before = {
        name: parameter.clone()
        for name, parameter in model.named_parameters()
        if "visual." not in name
    }
    run = trainer(tmp_path, model)
    assert all(p.dtype == torch.float32 for p in run.layout.visual.parameters())
    assert all(p.dtype == torch.float32 for p in run.teacher.parameters())
    result = run.train()
    assert result["optimizer_steps"] == 1
    for name, parameter in model.named_parameters():
        if name in language_before:
            assert parameter.dtype == torch.bfloat16
            assert torch.equal(parameter, language_before[name])


def test_calibration_is_independent_of_loader_batching(tmp_path):
    model = tiny_model()
    rows = [example(2), example(0.5)]
    run = trainer(tmp_path, model)
    a1, f1, n1 = run._calibrate(DataLoader(rows, batch_size=1, collate_fn=collate))
    a2, f2, n2 = run._calibrate(DataLoader(rows, batch_size=2, collate_fn=collate))
    assert n1 == n2 == 2
    for name in a1:
        torch.testing.assert_close(a1[name], a2[name])
    for name in f1:
        torch.testing.assert_close(f1[name], f2[name])


def test_split_variable_image_patches_without_corrupting_second_sample():
    batch = collate([example(), example()])
    batch["image_grid_thw"][1] = torch.tensor([1, 4, 4])
    batch["pixel_values"] = torch.arange(20 * 12).reshape(20, 12)
    first, second = list(QwenVKDVisual.examples(batch))
    assert first["pixel_values"].shape == (4, 12)
    assert second["pixel_values"].shape == (16, 12)
    assert torch.equal(second["pixel_values"], batch["pixel_values"][4:])


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"gradient_accumulation_steps": 2}, "gradient_accumulation_steps"),
        ({"calibration_max_samples": 0}, "calibration_max_samples"),
        ({"vision_layer_fraction": 0}, "vision_layer_fraction"),
        ({"distill_beta": float("nan")}, "distill_beta"),
    ],
)
def test_invalid_contracts_fail_before_training(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        trainer(tmp_path, **kwargs)


def test_new_recipe_runs_through_unified_entrypoint(tmp_path, monkeypatch):
    cfg, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/vkd_qwen25vl3b_mllmu",
            "trainer=VKD",
            f"model.model_path={tmp_path}",
            f"data.data_dir={tmp_path}",
            "device=cpu",
            "require_cuda=false",
            "save_model=false",
            "trainer.args.max_steps=1",
            "trainer.method_args.calibration_max_samples=1",
            f"output_dir={tmp_path / 'run'}",
        ]
    )
    assert not cfg.model.lora.enabled
    assert cfg.data.training_source == "ft_data"
    assert cfg.trainer.args.lr == 2e-5
    assert cfg.trainer.args.num_epochs == 4
    assert get_mm_algorithm("VKD").runnable
    assert (
        get_mm_model_method_compatibility("Qwen2.5-VL-3B", "MMVKD", "mllmu") is not None
    )
    fake_loader_module = types.ModuleType("model.multimodal")
    model = tiny_model()
    fake_loader_module.get_mm_model = lambda _: (model, None)
    monkeypatch.setitem(sys.modules, "model.multimodal", fake_loader_module)
    forget, retain = loaders()
    monkeypatch.setattr(mm_train, "_get_data_loaders", lambda *_: (forget, retain))
    mm_train.main.__wrapped__(cfg)
    result = json.loads((tmp_path / "run/run_summary.json").read_text())
    assert result["status"] == "completed"
    assert result["trainer"] == "MMVKD"
    assert result["train"]["optimizer_steps"] == 1
    assert result["train"]["preparation"]["forget_calibration_examples"] == 1
