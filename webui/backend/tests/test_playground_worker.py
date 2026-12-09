"""Inference contracts tested with tiny CPU modules, without model downloads."""

import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from webui.backend import playground_worker as worker


class Tokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 0
    model_max_length = 64
    special_tokens_map = {"eos_token": "eos"}

    def __init__(self):
        self.calls = []

    def get_vocab(self):
        return {"eos": 0, "word": 1}

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, tokens, **kwargs):
        return ",".join(str(token) for token in tokens)


class LanguageModel(torch.nn.Module):
    def __init__(self, token=8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.config = SimpleNamespace(n_positions=64)
        self.token = token
        self.calls = []

    def generate(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        new = (
            torch.randint(4, 8, (1, 2))
            if kwargs["do_sample"]
            else torch.tensor([[self.token]])
        )
        return torch.cat((input_ids, new), dim=1)


class Adapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model
        self.config = model.config

    @contextmanager
    def disable_adapter(self):
        token = self.base.token
        self.base.token = 9
        try:
            yield
        finally:
            self.base.token = token

    def generate(self, **kwargs):
        return self.base.generate(**kwargs)


class ReftModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config
        self.sorted_keys = ["layer_1"]
        self._loreft_position_config = {
            "last_k_prompt_tokens": 2,
            "allow_legacy_ntp": False,
        }
        self.locations = None

    def set_device(self, device):
        self.model.to(device)

    def generate(self, base, unit_locations, intervene_on_prompt, **kwargs):
        self.locations = unit_locations
        assert intervene_on_prompt is True
        return None, self.model.generate(**base, **kwargs)


@pytest.fixture
def loaders(tmp_path, monkeypatch):
    import model
    import model.checkpoint
    import peft

    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TOKENIZERS_PARALLELISM",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(worker, "select_device", lambda: "cpu")
    base, after = tmp_path / "base", tmp_path / "after"
    base.mkdir()
    after.mkdir()
    for path in (base, after):
        (path / "config.json").write_text(json.dumps({"dtype": "float32"}))
    (after / "adapter_config.json").write_text(json.dumps({"peft_type": "ADALORA"}))
    loaded = SimpleNamespace(
        base=LanguageModel(),
        after=LanguageModel(7),
        tokenizer=Tokenizer(),
        calls=[],
        restore_calls=[],
    )

    def get_model(cfg):
        loaded.calls.append(("base", cfg))
        return loaded.base, loaded.tokenizer

    def load_checkpoint(cfg):
        loaded.calls.append(("official_checkpoint", cfg))
        return loaded.after, loaded.tokenizer

    monkeypatch.setattr(model, "get_model", get_model)
    monkeypatch.setattr(model, "get_tokenizer", lambda cfg: loaded.tokenizer)
    monkeypatch.setattr(model.checkpoint, "load_checkpoint", load_checkpoint)
    monkeypatch.setattr(
        model.checkpoint,
        "_load_loreft_checkpoint",
        lambda path, model: ReftModel(model),
    )
    monkeypatch.setattr(
        model.checkpoint,
        "_restore_adalora_inference",
        lambda model, path: loaded.restore_calls.append(model),
    )
    monkeypatch.setattr(
        peft.PeftModel, "from_pretrained", lambda model, path, **kwargs: Adapter(model)
    )
    loaded.spec = {
        "before_path": str(base),
        "after_path": str(after),
        "artifact_type": "full_model",
        "dtype": "auto",
        "load_mode": "auto",
    }
    return loaded


def request(**kwargs):
    value = {
        "messages": [{"role": "user", "content": "A prompt"}],
        "prompt_mode": "completion",
        "system_prompt": "",
        "max_new_tokens": 16,
        "do_sample": False,
        "temperature": 0.7,
        "top_p": 0.9,
        "seed": 42,
    }
    return value | kwargs


def test_full_model_uses_official_loader_and_both_dtype_keys(loaders):
    from pathlib import Path

    Path(loaders.spec["after_path"], "config.json").write_text(
        json.dumps({"torch_dtype": None, "dtype": "bfloat16"})
    )
    pair = worker.ModelPair(loaders.spec, threading.Event())
    assert pair.dtype == "bfloat16" and pair.mode == "dual"
    assert [name for name, _ in loaders.calls] == ["base", "official_checkpoint"]
    assert all(cfg.model_args.torch_dtype == "bfloat16" for _, cfg in loaders.calls)
    assert pair.generate(request())["before"]["text"] == "8"


def test_edit_identity_rejects_changed_dtype(loaders):
    loaders.spec.update(artifact_type="edit_artifact", dtype="float16")
    with pytest.raises(ValueError, match="saved dtype"):
        worker.ModelPair(loaders.spec, threading.Event())
    assert loaders.calls == []


def test_peft_single_base_disable_and_adalora_restore(loaders):
    loaders.spec["artifact_type"] = "peft_adapter"
    pair = worker.ModelPair(loaders.spec, threading.Event())
    result = pair.generate(request())
    assert pair.after.base is pair.before
    assert len(loaders.calls) == 1 and loaders.restore_calls == [pair.after]
    assert result["before"]["text"] == "9" and result["after"]["text"] == "8"
    assert pair.mode == "shared_base_peft" and pair.before.token == 8
    sampled = pair.generate(request(do_sample=True))
    assert sampled["before"]["text"] == sampled["after"]["text"]
    assert (
        pair.before.calls[-1]["temperature"]
        == pair.before.calls[-2]["temperature"]
        == 0.7
    )


def test_saved_adapter_tokenizer_mismatch_is_explicit(loaders, monkeypatch):
    import model
    from pathlib import Path

    loaders.spec["artifact_type"] = "peft_adapter"
    Path(loaders.spec["after_path"], "tokenizer_config.json").write_text("{}")
    bad = Tokenizer()
    bad.get_vocab = lambda: {"new-token": 20}
    monkeypatch.setattr(model, "get_tokenizer", lambda cfg: bad)
    with pytest.raises(ValueError, match="vocabularies differ"):
        worker.ModelPair(loaders.spec, threading.Event())


def test_loreft_shared_base_and_saved_position_contract(loaders):
    loaders.spec["artifact_type"] = "loreft_intervention"
    pair = worker.ModelPair(loaders.spec, threading.Event())
    pair.generate(request())
    assert pair.after.model is pair.before
    assert len(loaders.calls) == 1
    assert pair.after.locations == {"sources->base": (None, [[[1, 2]]])}
    assert pair.mode == "shared_base_loreft"


def test_edit_runtime_routes_model_tokenizer_and_prompt(loaders):
    routed, tokenizer = LanguageModel(6), Tokenizer()
    loaders.after._edit_runtime = SimpleNamespace(
        resolve_query=lambda text: (routed, tokenizer, "new fact: " + text)
    )
    loaders.spec.update(artifact_type="edit_artifact", load_mode="swap")
    pair = worker.ModelPair(loaders.spec, threading.Event())
    result = pair.generate(request())
    assert result["after"]["text"] == "6"
    assert tokenizer.calls[0][0] == "new fact: A prompt"
    assert len(loaders.after.calls) == 0 and len(routed.calls) == 1
    assert next(routed.parameters()).device.type == "cpu"


def test_swap_offloads_even_when_tokenization_fails(loaders, monkeypatch):
    loaders.spec["load_mode"] = "swap"
    pair = worker.ModelPair(loaders.spec, threading.Event())
    moves = []
    monkeypatch.setattr(
        pair, "_move", lambda model, device, **kwargs: moves.append((model, device))
    )

    class BrokenTokenizer:
        chat_template = None

        def __call__(self, *args, **kwargs):
            raise ValueError("invalid prompt")

    pair.after_tokenizer = BrokenTokenizer()
    with pytest.raises(ValueError, match="invalid prompt"):
        pair.generate(request())
    assert moves[-1] == (pair.after, "cpu")


def test_auto_oom_retries_in_swap(loaders, monkeypatch):
    pair = worker.ModelPair(loaders.spec, threading.Event())
    calls = []

    def generate(prompt, request, after):
        calls.append((pair.mode, after))
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return {"text": str(after)}

    monkeypatch.setattr(pair, "_generate_one", generate)
    assert pair.generate(request())["load_mode"] == "swap"
    assert calls == [("dual", False), ("swap", False), ("swap", True)]


def test_stop_does_not_start_second_forward(loaders):
    stop = threading.Event()
    pair = worker.ModelPair(loaders.spec, stop)
    stop.set()
    result = pair.generate(request())
    assert (
        result["before"]["finish_reason"]
        == result["after"]["finish_reason"]
        == "stopped"
    )
    assert not loaders.base.calls and not loaders.after.calls


def test_editor_nonbuffer_tensors_move_with_model():
    class WISEAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.memory_weight = [torch.ones(2)]
            self.weight_mask = torch.ones(2)
            self._original_weight_cpu = torch.ones(2)

    class GRACEAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.keys = torch.ones(2)
            self.epsilons = torch.ones(2)

    model = torch.nn.ModuleList([WISEAdapter(), GRACEAdapter()])
    worker.ModelPair._move(model, "meta")
    assert (
        model[0].memory_weight[0].device.type
        == model[0].weight_mask.device.type
        == "meta"
    )
    assert model[1].keys.device.type == model[1].epsilons.device.type == "meta"
    assert model[0]._original_weight_cpu.device.type == "cpu"


def test_device_selection_respects_cpu_mask_and_does_not_take_busy_gpu(monkeypatch):
    monkeypatch.delenv("KNOW_SURGERY_PLAYGROUND_DEVICE", raising=False)
    monkeypatch.setattr(
        worker.subprocess,
        "check_output",
        lambda *a, **k: "0, GPU-0, 22000, 90\n4, GPU-4, 2, 0\n",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert worker.select_device() == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="No idle GPU"):
        worker.select_device()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,0")
    assert worker.select_device() == "cuda:0"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert worker.select_device() == "cuda:4"


def test_chat_fallback_and_raw_completion_share_exact_prompt():
    tok = Tokenizer()
    data = request(prompt_mode="chat", system_prompt="Be brief")
    assert (
        worker.render_prompt(tok, data)
        == "System: Be brief\nUser: A prompt\nAssistant:"
    )
    assert worker.render_prompt(tok, data | {"prompt_mode": "completion"}) == "A prompt"
