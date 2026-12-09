"""Tests for concise CLI path overrides (model_path, tokenizer_path, processor_path)."""

from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from know_surgery.core.hydra_args import expand_short_overrides  # noqa: E402
from surgery import _compose_config  # noqa: E402


def test_expand_short_overrides_text_and_multimodal():
    assert expand_short_overrides(["model_path=/tmp/qwen"], modality="text") == [
        "model.model_args.pretrained_model_name_or_path=/tmp/qwen",
        "model.tokenizer_args.pretrained_model_name_or_path=/tmp/qwen",
    ]
    assert expand_short_overrides(
        ["--model-path", "/tmp/qwen", "tokenizer_path=/tmp/tok"], modality="text"
    ) == [
        "model.model_args.pretrained_model_name_or_path=/tmp/qwen",
        "model.tokenizer_args.pretrained_model_name_or_path=/tmp/tok",
    ]
    assert expand_short_overrides(["model_path=/tmp/vlm"], modality="multimodal") == [
        "model.model_path=/tmp/vlm",
        "model.processor_path=/tmp/vlm",
    ]
    assert expand_short_overrides(
        ["model_path=/tmp/vlm", "processor_path=/tmp/proc"], modality="multimodal"
    ) == [
        "model.model_path=/tmp/vlm",
        "model.processor_path=/tmp/proc",
    ]


def test_surgery_compose_short_matches_full_paths():
    short_cfg, _ = _compose_config(
        [
            "operation=edit",
            "experiment=edit/demo/eiffel_tower_ft",
            "model_path=/tmp/demo-qwen",
        ]
    )
    full_cfg, _ = _compose_config(
        [
            "operation=edit",
            "experiment=edit/demo/eiffel_tower_ft",
            "model.model_args.pretrained_model_name_or_path=/tmp/demo-qwen",
            "model.tokenizer_args.pretrained_model_name_or_path=/tmp/demo-qwen",
        ]
    )
    assert short_cfg.model == full_cfg.model

    mm_short, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/mllmu_npo_rt_qwen25vl3b",
            "model_path=/tmp/demo-vlm",
        ]
    )
    mm_full, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/mllmu_npo_rt_qwen25vl3b",
            "model.model_path=/tmp/demo-vlm",
            "model.processor_path=/tmp/demo-vlm",
        ]
    )
    assert mm_short.model == mm_full.model


def test_eval_cli_accepts_short_model_path():
    result = subprocess.run(
        [
            sys.executable,
            "src/eval.py",
            "--config-name=eval.yaml",
            "experiment=eval/tofu/default",
            "model=Llama-3.2-1B-Instruct",
            "model_path=open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
            "retain_logs_path=saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json",
            "task_name=SAMPLE_EVAL",
            "--cfg",
            "job",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "tofu_Llama-3.2-1B-Instruct_full" in result.stdout


def test_source_module_composes_edit_recipe(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "know_surgery.cli",
            "operation=edit",
            "experiment=edit/demo/eiffel_tower_ft",
            "model_path=/tmp/demo-qwen",
            "--cfg",
            "job",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    config = yaml.safe_load(result.stdout)
    assert config["operation"] == "edit"
    assert config["model"]["model_args"]["pretrained_model_name_or_path"] == (
        "/tmp/demo-qwen"
    )
