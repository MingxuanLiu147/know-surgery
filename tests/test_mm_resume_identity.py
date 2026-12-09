"""CPU-only regressions for content-bound independent multimodal resumes."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import logging
import sys
import tempfile
import time
import types
import unittest
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from PIL import Image

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from know_surgery.mm_resume_identity import (  # noqa: E402
    RESUME_IDENTITY_VERSION,
    build_mm_resume_identity,
    validate_mm_resume_identity,
)


def _load_resume_runtime():
    """Load real orchestration code without importing unrelated trainer stacks."""
    module = types.ModuleType("_mm_resume_test_runtime")
    sys.modules[module.__name__] = module
    module.__dict__.update(
        Path=Path,
        json=json,
        hashlib=hashlib,
        time=time,
        sys=sys,
        shlex=__import__("shlex"),
        Mapping=Mapping,
        dataclass=dataclass,
        fields=fields,
        is_dataclass=is_dataclass,
        OmegaConf=OmegaConf,
        logger=logging.getLogger(__name__),
        RESUME_IDENTITY_VERSION=RESUME_IDENTITY_VERSION,
        build_mm_resume_identity=build_mm_resume_identity,
        validate_mm_resume_identity=validate_mm_resume_identity,
    )
    files = {
        "trainer/edit/base.py": {"EditRequest"},
        "trainer/edit/pipeline.py": {"to_jsonable", "save_edit_artifacts"},
        "trainer/edit/utils/cache_identity.py": {"tokenizer_identity"},
        "mm_edit.py": {
            "_MM_CASE_METRICS",
            "_sha256_json",
            "_write_json_atomic",
            "_prepare_independent_root",
            "_run_mm_independent_edit_benchmark",
            "_run_mm_edit_evaluation",
            "_flatten_mm_case_metrics",
            "_aggregate_mm_case_metrics",
            "_requires_mm_locality_baseline",
        },
    }
    for filename, names in files.items():
        tree = ast.parse((SOURCE_ROOT / filename).read_text())
        selected = [
            node
            for node in tree.body
            if getattr(node, "name", None) in names
            or isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in names
                for target in node.targets
            )
        ]
        selected.insert(
            0,
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
        )
        source = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
        exec(compile(source, str(SOURCE_ROOT / filename), "exec"), module.__dict__)
    spec = importlib.util.spec_from_file_location(
        "_checkpoint_identity_under_test",
        SOURCE_ROOT / "trainer/edit/checkpoint_identity.py",
    )
    checkpoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checkpoint)
    module.build_base_model_identity = checkpoint.build_base_model_identity
    return module


mm_edit = _load_resume_runtime()
EditRequest = mm_edit.EditRequest


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = {"hidden_size": 2}
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))


class TinyTokenizer:
    special_tokens_map = {}
    padding_side = "right"
    truncation_side = "right"
    model_max_length = 32

    def get_vocab(self):
        return {"test": 0}


class TinyProcessor:
    tokenizer = TinyTokenizer()
    image_processor = None

    def to_dict(self):
        return {"processor_class": "TinyProcessor"}


class MemoryEditor:
    """A small test editor that must not execute when a case is resumed."""

    def __init__(self):
        self.edit_count = 0

    def capture_mm_independent_state(self):
        return None

    def restore_mm_independent_state(self, state):
        pass

    def edit(self, request):
        self.edit_count += 1
        return {"success": True}


class MMResumeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "run"
        self.checkpoint = self.root / "checkpoint.pt"
        self.image_path = self.root / "image.png"
        Image.new("RGB", (8, 8), "red").save(self.image_path)
        self.model = TinyModel()
        self.processor = TinyProcessor()
        self.config = OmegaConf.create(
            {
                "model": {"model_path": str(self.checkpoint)},
                "resume_independent": True,
            }
        )

    def request(self):
        with Image.open(self.image_path) as source:
            image = source.convert("RGB")
        image.filename = str(self.image_path)
        return EditRequest(
            prompt="Which color?", subject="color", target_new="red", image=image
        )

    def prepare(self, requests=None):
        return mm_edit._prepare_independent_root(
            self.config,
            requests or [self.request()],
            str(self.output),
            model=self.model,
            processor=self.processor,
        )

    def run_cases(self, identity, requests, editor):
        def evaluate(**kwargs):
            directory = Path(kwargs["output_dir"])
            for filename in ("mm_edit_inline_eval.json", "mm_edit_inline_SUMMARY.json"):
                (directory / filename).write_text("{}", encoding="utf-8")
            return {"reliability": {"mm_reliability": 1.0}}

        with patch.object(mm_edit, "_run_mm_edit_evaluation", side_effect=evaluate):
            return mm_edit._run_mm_independent_edit_benchmark(
                trainer=editor,
                model=self.model,
                processor=self.processor,
                edit_requests=requests,
                eval_cfgs={},
                output_dir=str(self.output),
                run_identity=identity,
                resume=True,
                progress_interval=1,
            )

    def test_unchanged_inputs_resume_without_editing_or_rehashing_per_case(self):
        requests = [self.request(), self.request()]
        editor = MemoryEditor()
        original_hash = mm_edit.build_base_model_identity
        with patch.object(
            mm_edit, "build_base_model_identity", wraps=original_hash
        ) as model_hash:
            identity = self.prepare(requests)
            first = self.run_cases(identity, requests, editor)
            self.assertEqual(model_hash.call_count, 1)
            self.assertEqual(editor.edit_count, 2)
            self.assertEqual(identity, self.prepare(requests))
            resumed = self.run_cases(identity, requests, editor)
            self.assertEqual(
                model_hash.call_count, 2
            )  # Once per invocation, not per case.
        self.assertEqual(editor.edit_count, 2)
        self.assertEqual(first["aggregate"], resumed["aggregate"])

    def test_same_path_image_replacement_rejects_resume_before_overwriting_metadata(
        self,
    ):
        self.prepare()
        manifest = self.output / "independent_identity.json"
        original = manifest.read_bytes()
        Image.new("RGB", (8, 8), "blue").save(self.image_path)
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.prepare()
        self.assertEqual(manifest.read_bytes(), original)

    def test_same_path_checkpoint_replacement_rejects_resume(self):
        torch.save(self.model.state_dict(), self.checkpoint)
        self.prepare()
        with torch.no_grad():
            self.model.weight.add_(1)
        torch.save(self.model.state_dict(), self.checkpoint)
        self.model = TinyModel()
        self.model.load_state_dict(torch.load(self.checkpoint, weights_only=True))
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.prepare()

    def test_image_paths_and_nested_probe_paths_bind_contents(self):
        for role in ("image", "image_rephrase", "multimodal_locality_inputs"):
            for path_type in (str, Path):
                with self.subTest(role=role, path_type=path_type.__name__):
                    self.output = self.root / f"{role}-{path_type.__name__}"
                    Image.new("RGB", (8, 8), "red").save(self.image_path)
                    request = self.request()
                    path = path_type(self.image_path)
                    setattr(
                        request,
                        role,
                        {"prompt": "Local?", "image": path}
                        if role == "multimodal_locality_inputs"
                        else path,
                    )
                    # This ordinary text field must never be opened as a file.
                    request.prompt = "missing-image.png"
                    self.prepare([request])
                    Image.new("RGB", (8, 8), "blue").save(self.image_path)
                    with self.assertRaisesRegex(RuntimeError, "inputs changed"):
                        self.prepare([request])

    def test_probe_image_contents_also_bind_resume(self):
        request = self.request()
        request.image_rephrase = Image.new("RGB", (8, 8), "green")
        request.multimodal_locality_inputs = {
            "prompt": "Local?",
            "image": Image.new("RGB", (8, 8), "white"),
        }
        self.prepare([request])
        request.multimodal_locality_inputs["image"] = Image.new("RGB", (8, 8), "black")
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.prepare([request])

    def test_legacy_cases_without_manifest_are_rejected_and_preserved(self):
        case_dir = self.output / "independent_cases" / "00000"
        case_dir.mkdir(parents=True)
        record = case_dir / "case_record.json"
        record.write_text(json.dumps({"case_identity": "legacy", "success": True}))
        original = record.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "lacks a supported content identity"):
            self.prepare()
        self.assertEqual(record.read_bytes(), original)
        self.assertFalse((self.output / "independent_identity.json").exists())

    def test_legacy_case_version_is_not_reused_even_with_current_root(self):
        requests = [self.request()]
        identity = self.prepare(requests)
        editor = MemoryEditor()
        self.run_cases(identity, requests, editor)
        record = self.output / "independent_cases" / "00000" / "case_record.json"
        payload = json.loads(record.read_text())
        payload.pop("resume_identity_version")
        record.write_text(json.dumps(payload))
        with self.assertRaisesRegex(RuntimeError, "mismatched resume identity"):
            self.run_cases(identity, requests, editor)
        self.assertEqual(editor.edit_count, 1)


if __name__ == "__main__":
    unittest.main()
