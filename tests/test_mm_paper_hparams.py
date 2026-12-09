"""Exercise paper hyperparameters through composition and actual CPU updates."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

import mm_train  # noqa: E402
from surgery import _compose_config  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "mm_base_under_test", SOURCE / "trainer/unlearn/mm_base.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class TinyTrainer(base.MMUnlearnBase):
    def __init__(self, *args, benchmark=None, schedule_mode=None, **kwargs):
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, batch):
        return model(batch).square().mean()


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(base, "Accelerator", lambda **kw: Accelerator(cpu=True, **kw))


def test_paper_optimizer_reaches_training_loop(tmp_path, monkeypatch):
    cfg, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/mllmu_mip_qwen25vl3b",
            f"model.model_path={tmp_path}",
            f"data.data_dir={tmp_path}",
            f"output_dir={tmp_path / 'run'}",
            "device=cpu",
            "require_cuda=false",
            "save_model=false",
        ]
    )
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    loader = DataLoader(torch.ones(8, 1), batch_size=cfg.data.batch_size)
    model_module = types.ModuleType("model.multimodal")
    model_module.get_mm_model = lambda _: (model, None)
    monkeypatch.setitem(sys.modules, "model.multimodal", model_module)
    monkeypatch.setattr(mm_train, "_get_data_loaders", lambda *_: (loader, loader))
    trainers = []

    def build_trainer(**kwargs):
        trainer = TinyTrainer(**kwargs)
        trainers.append(trainer)
        return trainer

    monkeypatch.setattr(mm_train, "_import_trainer_cls", lambda _: build_trainer)
    mm_train.main.__wrapped__(cfg)
    actual = trainers[0].optimizer.optimizer
    assert type(actual) is torch.optim.Adam
    assert actual.defaults["weight_decay"] == 0.0
    assert actual.defaults["lr"] == 2e-5
    summary = json.loads((tmp_path / "run/run_summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["train"]["epochs"] == 4
    assert summary["train"]["optimizer_steps"] == 8
    assert model.weight.item() < 1.0


def test_existing_optimizer_defaults_are_preserved():
    trainer = TinyTrainer(
        torch.nn.Linear(1, 1), None, DataLoader(torch.ones(4, 1), batch_size=4)
    )
    actual = trainer.optimizer.optimizer
    assert type(actual) is torch.optim.AdamW
    assert actual.defaults["weight_decay"] == 0.01


def test_unknown_optimizer_cannot_silently_fall_back():
    with pytest.raises(ValueError, match="Unsupported multimodal optimizer"):
        TinyTrainer(
            torch.nn.Linear(1, 1),
            None,
            DataLoader(torch.ones(4, 1), batch_size=4),
            optimizer="adma",
        )


def test_paper_lora_settings_reach_real_adapter(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "mm_model_under_test", SOURCE / "model/multimodal.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/mllmu_mip_qwen25vl3b",
            "model.model_path=unused-local-model",
        ]
    )
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(16, 16)
    model.get_decoder = lambda: model.q_proj
    model.visual = torch.nn.Module()
    model.visual.qkv = torch.nn.Linear(16, 16)
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(
        module.AutoModelForImageTextToText, "from_pretrained", lambda *_a, **_k: model
    )
    monkeypatch.setattr(
        module.AutoProcessor, "from_pretrained", lambda *_a, **_k: processor
    )
    adapted, _ = module.get_mm_model(cfg.model)
    assert adapted.peft_config["default"].init_lora_weights is True
    assert adapted.base_model.model.q_proj.lora_A["default"].weight.shape[0] == 8
    assert adapted.base_model.model.q_proj.lora_dropout["default"].p == 0.1
    assert adapted.base_model.model.q_proj.lora_alpha["default"] == 16
    assert not hasattr(adapted.base_model.model.visual.qkv, "lora_A")
