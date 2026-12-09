"""Pin reviewed model and tokenizer sources to local snapshots."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import yaml

from ..schemas import ComposeRequest
from .inventory import CatalogError


class LocalSources:
    """Resolve explicit sources and pinned HF caches according to the WebUI policy."""

    @staticmethod
    def _model_cache_roots(args: dict[str, Any]) -> list[Path]:
        """Return configured Hugging Face caches, without machine-specific defaults."""
        hf_home = Path(
            os.getenv("HF_HOME")
            or Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "huggingface"
        ).expanduser()
        candidates = [
            args.get("cache_dir"),
            os.getenv("HF_HUB_CACHE"),
            os.getenv("HUGGINGFACE_HUB_CACHE"),
            os.getenv("TRANSFORMERS_CACHE"),
            hf_home / "hub",
            hf_home,
        ]
        for value in os.getenv("KNOW_SURGERY_MODEL_CACHE_ROOTS", "").split(os.pathsep):
            if value:
                candidates.extend([Path(value), Path(value) / "hub"])
        return list(
            dict.fromkeys(Path(value).expanduser() for value in candidates if value)
        )

    @staticmethod
    def _has_tokenizer_files(path: Path) -> bool:
        def exists(name):
            file = path / name
            return file.is_file() and file.stat().st_size > 0

        return any(
            exists(name)
            for name in (
                "tokenizer.json",
                "tokenizer.model",
                "spiece.model",
                "vocab.txt",
            )
        ) or (exists("vocab.json") and exists("merges.txt"))

    def resolve_cached_sources(
        self, request: ComposeRequest, resolved_config: str
    ) -> dict[str, Any]:
        """Pin standard model/tokenizer sources to complete, exact local HF snapshots.

        This is a filesystem-only preflight. It neither downloads weights nor
        chooses a different repository/revision when the requested one is absent.
        The caller must recompose the returned request and execute that request.
        """
        from huggingface_hub import try_to_load_from_cache
        from omegaconf import OmegaConf
        from omegaconf.errors import OmegaConfBaseException

        config = yaml.safe_load(resolved_config)
        interpolation_config = OmegaConf.create(config)
        model = config.get("model") or {}
        handler = model.get("model_handler", "AutoModelForCausalLM")
        args = model.get("model_args") or model
        if handler not in {
            "AutoModelForCausalLM",
            "ProbedLlamaForCausalLM",
        } or args.get("trust_remote_code"):
            return {"request": request, "changes": []}
        if model.get("model_args"):
            components = [
                ("model", "model.model_args", "pretrained_model_name_or_path", args),
                (
                    "tokenizer",
                    "model.tokenizer_args",
                    "pretrained_model_name_or_path",
                    model.get("tokenizer_args") or {},
                ),
            ]
        else:
            components = [
                ("model", "model", "model_path", model),
                ("processor", "model", "processor_path", model),
            ]
        overrides = dict(request.overrides)
        changes = []
        for component, prefix, source_key, component_args in components:
            component_args = dict(component_args)
            resolved_fields = {}
            # Resolve only loading arguments: unrelated Hydra runtime fields
            # are unavailable during the standalone composition preview.
            for key in (
                source_key,
                "revision",
                "subfolder",
                "cache_dir",
                "variant",
                "use_safetensors",
                "from_tf",
                "from_flax",
                "gguf_file",
            ):
                value = component_args.get(key)
                if isinstance(value, str) and ("${" in value or value == "???"):
                    try:
                        value = OmegaConf.select(
                            interpolation_config,
                            f"{prefix}.{key}",
                            throw_on_missing=True,
                        )
                    except OmegaConfBaseException:
                        raise CatalogError(
                            f"Cannot resolve {prefix}.{key}; check its environment variables "
                            "and configuration references. / 无法解析模型加载配置，请检查"
                            "对应环境变量、缺失字段或循环引用。"
                        ) from None
                    component_args[key] = value
                    resolved_fields[f"{prefix}.{key}"] = value
            source = component_args.get(source_key)
            if component == "processor" and not source:
                try:
                    source = OmegaConf.select(
                        interpolation_config, "model.model_path", throw_on_missing=True
                    )
                except OmegaConfBaseException:
                    raise CatalogError(
                        "Cannot resolve the processor source. / 无法解析处理器路径，请检查模型路径配置。"
                    ) from None
            if not isinstance(source, str) or not source:
                continue
            if "${" in source:
                raise CatalogError(
                    f"Resolve the {component} source before execution. / 请先明确模型或分词器的实际路径。"
                )
            local = self.root / Path(source).expanduser()
            selected = None
            selected_revision = None
            if source.startswith(("/", "./", "../", "~/")) or local.exists():
                local_model = dict(model)
                if model.get("model_args"):
                    local_model["model_args"] = component_args
                else:
                    local_model.update(component_args)
                if component == "model":
                    self._validate_local_model_weights(local_model)
                elif not self._has_tokenizer_files(
                    local / str(component_args.get("subfolder") or "")
                ):
                    raise CatalogError(
                        f"Local {component} directory has no complete tokenizer files. / "
                        "本地分词器或处理器目录缺少完整分词器文件，请检查实际路径。"
                    )
                selected = local.resolve()
            revision = str(component_args.get("revision") or "main")
            subfolder = str(component_args.get("subfolder") or "")
            if (
                urlsplit(source).scheme
                or ".." in PurePosixPath(revision).parts
                or ".." in PurePosixPath(subfolder).parts
            ):
                raise CatalogError(
                    f"Use an existing local directory or a cached Hugging Face ID for {component}. / "
                    "请选择本地完整目录或已缓存的 Hugging Face 标识。"
                )
            filenames = (
                ["config.json"]
                if component == "model"
                else ["tokenizer_config.json", "config.json", "tokenizer.json"]
            )
            for cache in self._model_cache_roots(component_args):
                if selected is not None:
                    break
                for filename in filenames:
                    cached = try_to_load_from_cache(
                        source,
                        str(PurePosixPath(subfolder) / filename),
                        cache_dir=cache,
                        revision=revision,
                    )
                    if not isinstance(cached, str):
                        continue
                    directory = Path(cached).parent
                    snapshot = directory
                    for _ in PurePosixPath(subfolder).parts:
                        snapshot = snapshot.parent
                    if component == "model":
                        local_model = dict(model)
                        if model.get("model_args"):
                            local_model["model_args"] = {
                                **component_args,
                                source_key: str(snapshot),
                            }
                        else:
                            local_model[source_key] = str(snapshot)
                        try:
                            self._validate_local_model_weights(local_model)
                        except CatalogError:
                            continue
                    elif not self._has_tokenizer_files(directory):
                        continue
                    if component == "processor" and not any(
                        (directory / name).is_file()
                        for name in (
                            "processor_config.json",
                            "preprocessor_config.json",
                        )
                    ):
                        continue
                    selected = snapshot
                    selected_revision = snapshot.name
                    break
                if selected is not None:
                    break
            if selected is None:
                raise CatalogError(
                    f"No complete local {component} cache for {source}@{revision}. "
                    "Select a complete local directory or prepare this exact model in a configured HF cache; "
                    "the workbench does not download model files when launching a run. / "
                    f"未找到 {source}@{revision} 的完整本地模型或分词器缓存。"
                    "请填写完整本地路径，或先准备对应版本的缓存；启动任务时不会自动下载模型。"
                )
            # Replace existing spellings of the same Hydra override rather than
            # retaining a stale explicit source before the newly pinned one.
            fields = {
                **resolved_fields,
                f"{prefix}.{source_key}": str(selected),
                f"{prefix}.local_files_only": True,
            }
            for key, value in fields.items():
                overrides = {
                    old: item
                    for old, item in overrides.items()
                    if old.lstrip("+") != key
                }
                overrides[f"++{key}"] = value
            changes.append(
                {
                    "component": component,
                    "source": source,
                    "path": str(selected),
                    "revision": selected_revision,
                }
            )
        updated = (
            request.model_copy(update={"overrides": overrides}) if changes else request
        )
        return {"request": updated, "changes": changes}

    def _validate_local_model_weights(self, model: dict[str, Any]) -> None:
        """Check explicit local Transformers sources without downloading weights."""
        handler = model.get("model_handler", "AutoModelForCausalLM")
        args = model.get("model_args") or model
        if handler not in {
            "AutoModelForCausalLM",
            "ProbedLlamaForCausalLM",
        } or args.get("trust_remote_code"):
            return
        source = args.get("pretrained_model_name_or_path", model.get("model_path"))
        if (
            not isinstance(source, str)
            or "${" in source
            or args.get("state_dict") is not None
        ):
            return
        path = self.root / Path(source).expanduser()
        if not source.startswith(("/", "./", "../", "~/")) and not path.exists():
            return  # Hugging Face IDs are allowed; this check never fetches them.
        if args.get("from_tf") and Path(str(path) + ".index").is_file():
            return  # TensorFlow checkpoints may be addressed by their prefix.
        if path.is_file():
            return  # Explicit supported conversion/checkpoint files reach the loader.
        path = path / str(args.get("subfolder") or "")
        if not path.is_dir():
            raise CatalogError(
                "Local model directory does not exist. / 本地模型目录不存在，请检查模型路径。"
            )
        variant = args.get("variant")

        def weight_name(name: str) -> str:
            # Match Transformers' variant placement, including index.fp16.json.
            stem, suffix = name.rsplit(".", 1)
            return f"{stem}.{variant}.{suffix}" if variant is not None else name

        names, indexes = set(), set()
        if args.get("gguf_file"):
            names.add(str(args["gguf_file"]))
        elif args.get("from_tf"):
            names.update({"tf_model.h5", "model.ckpt.index"})
        elif args.get("from_flax"):
            names.add("flax_model.msgpack")
        else:
            use_safetensors = args.get("use_safetensors")
            if use_safetensors is not False:
                names.add(weight_name("model.safetensors"))
                indexes.add(weight_name("model.safetensors.index.json"))
            if not use_safetensors:
                names.add(weight_name("pytorch_model.bin"))
                indexes.add(weight_name("pytorch_model.bin.index.json"))
            if (path / "adapter_config.json").is_file():
                if use_safetensors is not False:
                    names.add("adapter_model.safetensors")
                if not use_safetensors:
                    names.add("adapter_model.bin")
        if any(
            (path / name).is_file() and (path / name).stat().st_size for name in names
        ):
            return
        for name in indexes:
            index = path / name
            try:
                shards = set(
                    json.loads(index.read_text()).get("weight_map", {}).values()
                )
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if shards and all(
                isinstance(shard, str)
                and (path / shard).is_file()
                and (path / shard).stat().st_size
                for shard in shards
            ):
                return
        raise CatalogError(
            "Local model directory has no complete weights matching the requested variant/format; "
            "check variant, use_safetensors, from_tf/from_flax and checkpoint files. / "
            "本地模型目录缺少与所选版本和格式匹配的完整权重，请检查 variant、"
            "use_safetensors、from_tf/from_flax 与权重文件；只有配置或分词器文件无法加载模型。"
        )
