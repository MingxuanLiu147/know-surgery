"""Model inference lives only in this process; process exit releases its CUDA context."""

from __future__ import annotations

import json
import gc
import os
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path


def select_device():
    """Choose an idle device once on explicit load, respecting the server mask."""
    explicit = os.getenv("KNOW_SURGERY_PLAYGROUND_DEVICE")
    if explicit:
        if explicit == "cpu" or (
            explicit.startswith("cuda:") and explicit[5:].isdigit()
        ):
            return explicit
        raise ValueError("Invalid playground device. / 服务端推理设备配置无效。")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    mask = [v.strip() for v in visible.split(",")] if visible is not None else None
    if mask in ([""], ["-1"]):
        return "cpu"
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    for line in output.splitlines():
        index, gpu_uuid, used, utilization = [v.strip() for v in line.split(",")]
        if int(used) > 512 or int(utilization) > 5:
            continue
        if mask is None:
            return "cuda:" + index
        matches = [
            i for i, v in enumerate(mask) if v == index or gpu_uuid.startswith(v)
        ]
        if matches:
            return f"cuda:{matches[0]}"
    raise RuntimeError(
        "No idle GPU is available. Unload other playground models or retry later. / 暂无空闲推理设备，请稍后重新加载。"
    )


def render_prompt(tokenizer, request):
    """Both sides receive the same conversation and base-tokenizer prompt format."""
    if request["prompt_mode"] == "completion":
        return request["messages"][-1]["content"]
    messages = list(request["messages"])
    if request.get("system_prompt"):
        messages.insert(0, {"role": "system", "content": request["system_prompt"]})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        + "\nAssistant:"
    )


class ModelPair:
    def __init__(self, spec, stop):
        # Offline flags are process-local: the workbench remains independent.
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        selected = select_device()
        self.device_label = selected
        if selected.startswith("cuda"):
            mask = os.getenv("CUDA_VISIBLE_DEVICES")
            index = int(selected.split(":")[1])
            os.environ["CUDA_VISIBLE_DEVICES"] = (
                mask.split(",")[index].strip() if mask is not None else str(index)
            )
            self.device = "cuda:0"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            self.device = "cpu"
        import torch
        from omegaconf import OmegaConf
        from model import get_model
        from model.checkpoint import (
            load_checkpoint,
            _load_loreft_checkpoint,
            _restore_adalora_inference,
        )

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.stop, self.kind = stop, spec["artifact_type"]
        self.auto_mode = spec["load_mode"] == "auto"
        if self.device.startswith("cuda"):
            # Official editors use Trainer and may call cuda() without an index.
            # Keep those allocations on the explicitly selected idle GPU as well.
            torch.cuda.set_device(self.device)
        self.before = self.after = self.before_tokenizer = self.after_tokenizer = None
        base_path, after_path = Path(spec["before_path"]), Path(spec["after_path"])
        config_path = (
            after_path / "config.json"
            if self.kind in {"full_model", "edit_artifact"}
            else base_path / "config.json"
        )
        config = json.loads(config_path.read_text())
        dtype = spec["dtype"]
        saved_dtype = config.get("torch_dtype") or config.get("dtype") or "float32"
        if dtype == "auto":
            dtype = saved_dtype
        if dtype not in {"bfloat16", "float16", "float32"}:
            dtype = "float32"
        # Editing identities include dtype; don't silently invalidate saved runtime state.
        if self.kind == "edit_artifact" and dtype != saved_dtype:
            raise ValueError(
                "Use the saved dtype for this editing artifact. / 此编辑产物需使用保存时的精度，请选择自动。"
            )
        self.dtype = dtype

        def cfg(path, tokenizer_path):
            return OmegaConf.create(
                {
                    "model_handler": "AutoModelForCausalLM",
                    "model_args": {
                        "pretrained_model_name_or_path": str(path),
                        "torch_dtype": dtype,
                        "device_map": {"": "cpu"},
                        "attn_implementation": "eager",
                        "local_files_only": True,
                        "trust_remote_code": False,
                    },
                    "tokenizer_args": {
                        "pretrained_model_name_or_path": str(tokenizer_path),
                        "local_files_only": True,
                        "trust_remote_code": False,
                    },
                }
            )

        self.before, self.before_tokenizer = get_model(cfg(base_path, base_path))
        if (
            self.kind in {"peft_adapter", "loreft_intervention"}
            and (after_path / "tokenizer_config.json").is_file()
        ):
            from model import get_tokenizer

            saved_tokenizer = get_tokenizer(cfg(after_path, after_path).tokenizer_args)
            if (
                saved_tokenizer.get_vocab() != self.before_tokenizer.get_vocab()
                or saved_tokenizer.special_tokens_map
                != self.before_tokenizer.special_tokens_map
            ):
                raise ValueError(
                    "Adapter and base tokenizer vocabularies differ; shared-base comparison is unsupported. / 适配器与基座分词器词表或特殊符号不同，无法共享基座对比。"
                )
            self.before_tokenizer = saved_tokenizer
        if self.kind == "peft_adapter":
            from peft import PeftModel

            self.after = PeftModel.from_pretrained(
                self.before, str(after_path), is_trainable=False
            )
            adapter_config = json.loads(
                (after_path / "adapter_config.json").read_text()
            )
            if adapter_config.get("peft_type") == "ADALORA":
                _restore_adalora_inference(self.after, after_path)
            self.after_tokenizer = self.before_tokenizer
            self.mode = "shared_base_peft"
        elif self.kind == "loreft_intervention":
            self.after = _load_loreft_checkpoint(after_path, self.before)
            self.after_tokenizer = self.before_tokenizer
            self.mode = "shared_base_loreft"
        else:
            self.after, self.after_tokenizer = load_checkpoint(
                cfg(after_path, base_path)
            )
            # Trainer-backed runtime restoration may have moved this model.
            self._move(self.after, "cpu")
            self.mode = spec["load_mode"]
            if self.mode == "auto":
                bytes_needed = self._resident_bytes()
                free = (
                    torch.cuda.mem_get_info(self.device)[0]
                    if self.device.startswith("cuda")
                    else float("inf")
                )
                self.mode = (
                    "dual" if bytes_needed * 1.3 + 2 * 1024**3 < free else "swap"
                )
        for model in (self.before, self.after):
            model.eval()
        if self.mode != "swap":
            try:
                self._move(self.before, self.device)
                self._move(self.after, self.device)
            except torch.cuda.OutOfMemoryError:
                if spec["load_mode"] != "auto" or self.mode != "dual":
                    raise
                self._move(self.before, "cpu")
                self._move(self.after, "cpu")
                torch.cuda.empty_cache()
                self.mode = "swap"

    def _resident_bytes(self):
        seen = set()
        total = 0
        for model in (self.before, self.after):
            models = [model]
            runtime = getattr(model, "_edit_runtime", None)
            models.extend(
                getattr(runtime, name, None)
                for name in ("classifier", "replacement", "_sentence_model")
            )
            for module in models:
                if module is None:
                    continue
                for tensor in [*module.parameters(), *module.buffers()]:
                    if tensor.data_ptr() not in seen:
                        seen.add(tensor.data_ptr())
                        total += tensor.numel() * tensor.element_size()
                for child in module.modules():
                    for tensor in getattr(child, "memory_weight", []):
                        total += tensor.numel() * tensor.element_size()
        return total

    @staticmethod
    def _move(model, device, include_runtime=True):
        import torch

        if model.__class__.__name__ == "ReftModel":
            model.model.to(device)
            model.set_device(device)
        else:
            model.to(device)
        # These official editors store inference state outside registered buffers.
        for module in model.modules():
            if module.__class__.__name__ == "WISEAdapter":
                module.memory_weight = [
                    weight.to(device) for weight in module.memory_weight
                ]
                names = (
                    "weight_mask",
                    "attention_mask",
                    "original_layer_output",
                    "new_weight_layer_output",
                )
            elif module.__class__.__name__ == "GRACEAdapter":
                names = ("keys", "epsilons", "chosen_key", "edit_label")
            else:
                continue
            module.device = torch.device(device)
            for name in names:
                value = getattr(module, name, None)
                if isinstance(value, torch.Tensor):
                    setattr(module, name, value.to(device))
        runtime = getattr(model, "_edit_runtime", None)
        if runtime is not None and include_runtime:
            if hasattr(runtime, "aux_device"):
                runtime.aux_device = device
            for name in ("classifier", "replacement", "_sentence_model"):
                auxiliary = getattr(runtime, name, None)
                if auxiliary is not None and auxiliary is not model:
                    auxiliary.to(device)

    def _generate_one(self, prompt, request, after):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        if self.stop.is_set():
            return {
                "text": "",
                "tokens": 0,
                "latency_ms": 0,
                "finish_reason": "stopped",
            }
        model = self.after if after else self.before
        tokenizer = self.after_tokenizer if after else self.before_tokenizer
        stop = self.stop

        class StopRequested(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set()

        context = (
            self.after.disable_adapter()
            if not after and self.kind == "peft_adapter"
            else nullcontext()
        )
        start = time.perf_counter()
        encoded = output = None
        try:
            if after and getattr(model, "_edit_runtime", None) is not None:
                from evals.edit import EditEvaluator

                model, tokenizer, prompt = EditEvaluator._resolve_edit_runtime(
                    EditEvaluator.__new__(EditEvaluator), model, tokenizer, prompt
                )
            # Resolve the runtime on its current device before transferring only
            # the selected model. This keeps SERAC's replacement out of swap's
            # base-model residency budget.
            self._move(model, self.device, include_runtime=self.mode != "swap")
            model.eval()
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=not (
                    request["prompt_mode"] == "chat"
                    and getattr(self.before_tokenizer, "chat_template", None)
                ),
            )
            encoded = {
                k: v.to(self.device)
                for k, v in encoded.items()
                if k in {"input_ids", "attention_mask"}
            }
            length = encoded["input_ids"].shape[-1]
            config = getattr(model, "config", self.before.config)
            limits = [
                8192,
                getattr(config, "max_position_embeddings", None),
                getattr(config, "n_positions", None),
                getattr(tokenizer, "model_max_length", None),
            ]
            capacity = min(
                limit for limit in limits if isinstance(limit, int) and limit > 0
            )
            if not length or length + request["max_new_tokens"] > capacity:
                raise ValueError(
                    f"Prompt plus output exceeds {capacity} tokens or is empty. Shorten the conversation. / 输入及输出超过 {capacity} 个 token 或输入为空，请调整对话。"
                )
            generation = {
                "max_new_tokens": request["max_new_tokens"],
                "do_sample": request["do_sample"],
                "pad_token_id": tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
                "stopping_criteria": StoppingCriteriaList([StopRequested()]),
                "use_cache": True,
            }
            if request["do_sample"]:
                generation.update(
                    temperature=request["temperature"], top_p=request["top_p"]
                )
            torch.manual_seed(request["seed"])
            with torch.inference_mode(), context:
                if after and self.kind == "loreft_intervention":
                    from model.reft_positions import (
                        build_loreft_unit_locations,
                        get_loreft_position_config,
                    )

                    locations = build_loreft_unit_locations(
                        encoded["attention_mask"],
                        [length],
                        len(model.sorted_keys),
                        **get_loreft_position_config(model),
                    )
                    _, output = model.generate(
                        base=encoded,
                        unit_locations=locations,
                        intervene_on_prompt=True,
                        **generation,
                    )
                else:
                    output = model.generate(**encoded, **generation)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            tokens = output[0, length:].tolist()
            reason = (
                "stopped"
                if stop.is_set()
                else "length"
                if len(tokens) >= request["max_new_tokens"]
                else "eos"
            )
            return {
                "text": tokenizer.decode(tokens, skip_special_tokens=True),
                "tokens": len(tokens),
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                "finish_reason": reason,
            }
        finally:
            if self.mode == "swap":
                encoded = output = None
                self._move(model, "cpu")
                if after and model is not self.after:
                    self._move(self.after, "cpu")
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    def generate(self, request):
        prompt = render_prompt(self.before_tokenizer, request)
        try:
            before = self._generate_one(prompt, request, False)
            after = self._generate_one(prompt, request, True)
        except Exception as error:
            if (
                "out of memory" not in str(error).lower()
                or self.mode != "dual"
                or not getattr(self, "auto_mode", False)
            ):
                raise
            self._move(self.before, "cpu")
            self._move(self.after, "cpu")
            error.__traceback__ = None
            gc.collect()
            import torch

            torch.cuda.empty_cache()
            self.mode = "swap"
            before = self._generate_one(prompt, request, False)
            after = self._generate_one(prompt, request, True)
        return {
            "before": before,
            "after": after,
            "decoding": {k: v for k, v in request.items() if k != "messages"},
            "load_mode": self.mode,
        }


def worker_main(connection, stop, spec):
    """Pipe carries requests/results only. Models and CUDA never enter the API process."""
    try:
        pair = ModelPair(spec, stop)
        connection.send(
            {
                "type": "ready",
                "details": {
                    "load_mode": pair.mode,
                    "device": pair.device_label,
                    "dtype": pair.dtype,
                },
            }
        )
        while True:
            message = connection.recv()
            try:
                result = pair.generate(message["request"])
                connection.send(
                    {"type": "result", "id": message["id"], "result": result}
                )
            except Exception as error:
                oom = "out of memory" in str(error).lower()
                explanation = (
                    "Insufficient device memory; models have been unloaded. Try swap or a smaller model. / 显存不足，模型已释放；请选择顺序切换或更小的模型。"
                    if oom
                    else f"Generation failed: {error} / 生成失败，请检查输入与模型配置。"
                )
                connection.send(
                    {"type": "result", "id": message["id"], "error": explanation}
                )
                if oom:
                    connection.send({"type": "fatal", "error": explanation})
                    return
    except (EOFError, BrokenPipeError):
        return
    except Exception as error:
        connection.send(
            {
                "type": "fatal",
                "error": f"Model loading failed: {error} / 模型加载失败，请检查保存的权重与原始基座是否匹配。",
            }
        )
    finally:
        connection.close()
