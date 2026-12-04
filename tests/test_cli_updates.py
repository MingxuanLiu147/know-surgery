"""Exercise short and legacy commands with local, CPU-only configuration fixtures."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from know_surgery import edit, inject, run_surgery, unlearn
from know_surgery.cli import main
from know_surgery.preflight import PreflightError


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model = tmp_path / "checkpoint with spaces"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "n_layer": 12})
    )
    return model


def test_inline_roundtrip_through_preflight_and_review(
    model, tmp_path, monkeypatch, capsys
):
    flags = [
        "edit",
        "-m",
        str(model),
        "-M",
        "ft",
        "--prompt",
        "France has",
        "--target",
        "Paris",
        "--subject",
        "France",
        "--old-target",
        "Lyon",
        "--rephrase",
        "Capital of France?",
        "--locality-prompt",
        "1+1?",
        "--locality-target",
        "2",
        "--offline",
        "-o",
        str(tmp_path / "result"),
    ]
    assert main(flags + ["--preview"]) == 0
    preview = capsys.readouterr().out
    cfg = yaml.safe_load(preview)
    assert preview.startswith("# Equivalent command: know-surgery operation=edit")
    assert cfg["model"]["model_args"]["local_files_only"]
    assert cfg["model"]["tokenizer_args"]["pretrained_model_name_or_path"] == str(model)
    source = Path(cfg["data"]["edit"]["Canonical_edit"]["args"]["data_path"])
    (case,) = json.loads(source.read_text())
    assert case["rephrase_prompts"] == ["Capital of France?"]
    assert case["locality_inputs"]["locality"] == [
        {"prompt": "1+1?", "ground_truth": "2"}
    ]
    manifest = json.loads(source.with_name("input_manifest.json").read_text())
    assert manifest["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not (tmp_path / "result").exists()
    assert main(flags + ["--preflight"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["valid"] and len(first["review_hash"]) == 64
    assert main(flags + ["--preflight"]) == 0
    assert json.loads(capsys.readouterr().out)["review_hash"] == first["review_hash"]
    calls = []
    monkeypatch.setitem(sys.modules, "train", SimpleNamespace(main=calls.append))
    assert main(flags + ["--reviewed-config", first["review_hash"]]) == 0
    assert len(calls) == 1
    assert (
        json.loads((tmp_path / "result/configuration_review.json").read_text()) == first
    )
    assert main(flags + ["--yes", "--", "trainer.method_args.layers=[42]"]) == 2
    assert (
        main(
            flags
            + [
                "--reviewed-config",
                first["review_hash"],
                "--",
                "trainer.method_args.layers=[0]",
            ]
        )
        == 2
    )
    assert len(calls) == 1


def test_auto_confirmation_writes_actual_receipt(model, tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setitem(sys.modules, "train", SimpleNamespace(main=seen.append))
    output = tmp_path / "approved"
    assert (
        main(
            [
                "edit",
                "-m",
                str(model),
                "-M",
                "FT",
                "--prompt",
                "a",
                "--target",
                "b",
                "-o",
                str(output),
                "-y",
            ]
        )
        == 0
    )
    compact = json.loads(capsys.readouterr().out)
    actual = json.loads((output / "configuration_review.json").read_text())
    assert (
        actual["valid"]
        and actual["review_hash"]
        == compact["review_hash"]
        == seen[0].reviewed_config_hash
    )


def test_file_and_split_bindings(model, tmp_path, capsys):
    role_paths = {}
    for name in ("forget", "retain"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({"question": name + "?", "answer": name}) + "\n")
        role_paths[name] = path
    result = unlearn(
        model=model, method="NPO", max_samples=1, preflight=True, **role_paths
    )
    assert result["resolved_config"]["max_train_samples"] == 1
    assert result["preflight"]["role_audit"]["disjoint"]
    assert list(result["resolved_config"]["data"]["forget"]) == ["Canonical_forget"]
    role_paths["retain"].write_bytes(role_paths["forget"].read_bytes())
    with pytest.raises(PreflightError, match="Forget and retain"):
        unlearn(model=model, method="NPO", auto_confirm=True, **role_paths)
    assert (
        main(
            [
                "unlearn",
                "-e",
                "unlearn/tofu/default",
                "-M",
                "NPO",
                "--forget",
                "forget05",
                "--retain",
                "retain95",
                "--preview",
            ]
        )
        == 0
    )
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert (
        cfg["data"]["forget"]["TOFU_QA_forget"]["args"]["hf_args"]["name"] == "forget05"
    )
    assert (
        cfg["data"]["retain"]["TOFU_QA_retain"]["args"]["hf_args"]["name"] == "retain95"
    )


def test_official_recipe_and_benchmark_data_binding(tmp_path, capsys):
    file = tmp_path / "zsre.json"
    assert (
        main(
            [
                "edit",
                "-e",
                "builtin-zsre-rome-qwen25-7b",
                "-M",
                "rOmE",
                "-d",
                str(file),
                "-n",
                "10",
                "--edit-type",
                "independent",
                "--preview",
                "--",
                "trainer.args.seed=123",
            ]
        )
        == 0
    )
    raw = capsys.readouterr().out
    cfg = yaml.safe_load(raw)
    assert "trainer=edit/ROME_Official" in raw
    assert cfg["trainer"]["args"]["seed"] == 123 and cfg["max_edits"] == 10
    assert cfg["data"]["edit"]["ZSRE_edit"]["args"]["data_path"] == str(file)
    assert cfg["data"]["edit"]["ZSRE_edit"]["args"]["expected_num_samples"] == 1301
    assert (
        main(
            [
                "inject",
                "-e",
                "inject/wikidyk/lora",
                "-d",
                str(file),
                "-n",
                "2",
                "--preview",
            ]
        )
        == 0
    )
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert cfg["data"]["train"]["WikiDYK_train"]["args"]["data_path"] == str(file)
    assert cfg["max_train_samples"] == 2


def test_invalid_preflight_and_old_python_gate(model, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **k: pytest.fail("blocked configurations must not execute"),
    )
    args = dict(
        model=model,
        method="FT",
        prompt="Hello",
        target="World",
        evaluate=False,
        output=tmp_path / "blocked",
    )
    valid = edit(**args, preflight=True)["preflight"]
    assert valid["valid"]
    with pytest.raises(PreflightError, match="reviewed-config"):
        edit(**args)
    with pytest.raises(PreflightError, match="layer"):
        edit(**args, overrides=["trainer.method_args.layers=[99]"], auto_confirm=True)
    assert not (tmp_path / "blocked").exists()
    flags = [
        "edit",
        "-m",
        str(tmp_path / "absent"),
        "-M",
        "FT",
        "--prompt",
        "a",
        "--target",
        "b",
        "--preflight",
    ]
    with pytest.raises(SystemExit) as failure:
        main(flags)
    assert failure.value.code == 2
    failed = json.loads(capsys.readouterr().out)
    assert not failed["valid"] and any(
        i["code"] == "model_metadata_unavailable" for i in failed["errors"]
    )
    old = {
        "operation": "edit",
        "experiment": "edit/model_coverage/gpt2_ft_counterfact",
        "overrides": ["trainer.method_args.layers=[999]"],
        "output_dir": tmp_path / "old-blocked",
    }
    with pytest.raises(PreflightError):
        run_surgery(old, auto_confirm=True)
    assert not (tmp_path / "old-blocked").exists()


def test_python_api_and_legacy_preview(model, capsys):
    row = inject(model=model, method="FT", prompt="Hi", target="There", preview=True)
    source = row["resolved_config"]["data"]["train"]["Canonical_inject"]["args"][
        "hf_args"
    ]["data_files"]
    (case,) = json.loads(Path(source).read_text())
    assert case["instruction"] == "Hi" and case["output"] == "There"
    assert (
        edit(model="gPt2", method="ft", dataset="CounterFact", preview=True)[
            "resolved_config"
        ]["trainer"]["handler"]
        == "FTEditor"
    )
    assert (
        main(
            [
                "operation=edit",
                "experiment=edit/model_coverage/gpt2_ft_counterfact",
                "--cfg",
                "job",
            ]
        )
        is None
    )
    assert yaml.safe_load(capsys.readouterr().out)["trainer"]["handler"] == "FTEditor"
    assert main(["edit", "-m", "gpt2", "--prompt", "missing target", "--preview"]) == 2
    assert (
        main(
            [
                "edit",
                "-m",
                "gpt2",
                "--prompt",
                "a",
                "--target",
                "b",
                "--locality-target",
                "x",
                "--preview",
            ]
        )
        == 2
    )


def test_multimodal_and_standalone_evaluation(model, tmp_path, capsys, monkeypatch):
    assert (
        main(
            [
                "unlearn",
                "-e",
                "unlearn/multimodal/vkd_qwen25vl3b_mllmu",
                "-M",
                "MM-VKD",
                "-m",
                str(tmp_path / "vanilla"),
                "--forget",
                "forget5",
                "--retain",
                "retain95",
                "--offline",
                "-n",
                "2",
                "--preview",
            ]
        )
        == 0
    )
    mm = yaml.safe_load(capsys.readouterr().out)
    assert (
        mm["model"]["model_path"]
        == mm["model"]["processor_path"]
        == str(tmp_path / "vanilla")
    )
    assert mm["model"]["local_files_only"] and mm["data"]["max_samples"] == 2
    assert mm["trainer"]["handler"] == "MMVKD"
    assert main(["edit", "-m", "Qwen2.5-VL-3B", "-M", "MM-GRACE", "--preview"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["entrypoint"] == "mm_edit"
    seen = []
    for entry, experiment in (("eval", "eval/tofu/default"), ("mm_eval", "mllmu")):
        monkeypatch.setitem(sys.modules, entry, SimpleNamespace(main=seen.append))
        flags = ["eval", "-e", experiment, "-o", str(tmp_path / entry)]
        assert main(flags + ["--preview"]) == 0
        assert ("-m " + entry + " --config-path") in capsys.readouterr().out
        if entry == "mm_eval":
            flags.extend(["--", f"eval.data_dir={tmp_path}"])
        assert main(flags) == 0
        assert json.loads((tmp_path / entry / "configuration_review.json").read_text())[
            "valid"
        ]
    assert seen[0].paths.output_dir == str(tmp_path / "eval")
    assert seen[1].eval.output_dir == str(tmp_path / "mm_eval")


def test_service_and_help(capsys, monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(run=lambda app, **kwargs: calls.append((app, kwargs))),
    )
    assert main(["serve", "--reload"]) == 0
    assert calls == [
        ("webui.backend.app:app", {"host": "127.0.0.1", "port": 7860, "reload": True})
    ]
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert all(
        command in help_text
        for command in (
            "edit",
            "inject",
            "unlearn",
            "eval",
            "serve",
            "doctor",
            "list",
            "agent",
            "export-skills",
        )
    )


def test_registered_model_preserves_benchmark_checkpoint(tmp_path, monkeypatch, capsys):
    base = str(tmp_path / "wikidyk-base")
    monkeypatch.setenv("WIKIDYK_BASE_MODEL", base)
    assert (
        main(["inject", "-e", "inject/wikidyk/lora", "-m", "qwen2.5-1.5b", "--preview"])
        == 0
    )
    assert (
        yaml.safe_load(capsys.readouterr().out)["model"]["model_args"][
            "pretrained_model_name_or_path"
        ]
        == base
    )
    assert (
        main(
            [
                "unlearn",
                "-e",
                "unlearn/tofu/default",
                "-m",
                "Llama-3.2-1B-Instruct",
                "--preview",
            ]
        )
        == 0
    )
    assert (
        yaml.safe_load(capsys.readouterr().out)["model"]["model_args"][
            "pretrained_model_name_or_path"
        ]
        == "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    )
    chosen = tmp_path / "Llama-3.2-1B-Instruct"
    assert (
        main(["unlearn", "-e", "unlearn/tofu/default", "-m", str(chosen), "--preview"])
        == 0
    )
    assert yaml.safe_load(capsys.readouterr().out)["model"]["model_args"][
        "pretrained_model_name_or_path"
    ] == str(chosen)
    assert main(["eval", "-e", "mm_edit", "--preview"]) == 2
    assert "edit metrics run within the edit" in capsys.readouterr().err


def test_inline_replaces_stale_recipe_dataset(model):
    result = edit(
        experiment="edit/model_coverage/gpt2_ft_counterfact",
        model=model,
        prompt="A",
        target="B",
        preview=True,
    )
    assert list(result["resolved_config"]["data"]["edit"]) == ["Canonical_edit"]
    assert result["preflight"]["valid"]
