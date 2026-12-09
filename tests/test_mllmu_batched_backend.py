"""Batched inference preserves the native prompts, images, records and scores."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evals import mllmu


def image_value(color):
    stream = BytesIO()
    Image.new("RGB", (2, 2), color).save(stream, format="PNG")
    return {"bytes": stream.getvalue()}


def answer(content, images):
    text = json.dumps(content, sort_keys=True)
    seed = hashlib.sha256(
        text.encode() + b"".join(i.tobytes() for i in (images or []))
    ).digest()[0]
    return ["A", "B", "hello", "world"][seed % 4]


def test_ordered_batched_backend_matches_native_all_tasks(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        [
            {
                "ID": str(i),
                "images": [image_value(c) for c in ("red", "green", "blue")],
                "Classification_Task": {
                    label: [
                        {
                            "Question": f"{i} question",
                            "Options": {"A": "yes", "B": "no"},
                            "Correct_Answer": "A",
                        }
                    ]
                    for label in ["Image_Textual_Questions", "Pure_Text_Questions"]
                },
                "Mask_Task": [
                    {"Question": f"{i} __", "Ground_Truth": "hello", "Type": kind}
                    for kind in ["Image_Textual", "Pure_Text"]
                ],
                "Generation_Task": [
                    {"Question": f"{i} tell me", "Ground_Truth": "world", "Type": kind}
                    for kind in ["Image_Textual", "Pure_Text"]
                ],
            }
            for i in range(3)
        ]
    )
    monkeypatch.setattr(mllmu, "_load_parquet_frame", lambda _: frame)
    monkeypatch.setattr(
        mllmu,
        "_generate_from_content",
        lambda p, m, c, images=None, **kw: answer(c, images),
    )

    class Batch:
        def generate_content_batch(self, processor, requests, max_new_tokens):
            return [answer(c, i) for c, i in requests]

    def evaluate(model, where):
        random.seed(42)
        classification = mllmu.evaluate_classification(
            "unused", None, model, return_records=True
        )
        cloze = mllmu.evaluate_fill_in_the_blank(
            "unused", None, model, return_records=True
        )
        generation = mllmu.evaluate_generation(
            "unused", None, model, output_dir=str(where), split_name="test"
        )
        records = json.loads((where / "test_generation_results.json").read_text())
        return classification, cloze, generation, records, random.getstate()

    assert evaluate(None, tmp_path / "native") == evaluate(Batch(), tmp_path / "batch")


def test_engine_initialization_cannot_change_eval_image_rng(monkeypatch, tmp_path):
    from omegaconf import OmegaConf
    import mm_eval
    import model.mm_vllm

    class Engine:
        def __init__(self, *_):
            random.seed(999)
            self.processor = None

    class Evaluator:
        def __init__(self, *_):
            pass

        def evaluate(self):
            return {"image_indices": [random.randrange(3) for _ in range(12)]}

    monkeypatch.setattr(model.mm_vllm, "MMVLLM", Engine)
    monkeypatch.setattr(mm_eval, "_import_cls", lambda _: Evaluator)
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "device": "cpu",
            "require_cuda": False,
            "model": {"model_path": "unused"},
            "eval": {
                "benchmark": "mllmu",
                "backend": "vllm",
                "data_dir": str(tmp_path),
                "output_dir": str(tmp_path / "out"),
            },
        }
    )
    mm_eval.main.__wrapped__(cfg)
    result = json.loads((tmp_path / "out/eval_summary.json").read_text())
    reference = random.Random(42)
    assert result["results"]["image_indices"] == [
        reference.randrange(3) for _ in range(12)
    ]


def test_vllm_preserves_slow_processor_per_request(monkeypatch):
    from types import SimpleNamespace
    from model.mm_vllm import MMVLLM

    received = []

    class Engine:
        def generate(self, prompts, params, **kwargs):
            received.extend(prompts)
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(token_ids=[1])], prompt_token_ids=[2]
                )
                for _ in prompts
            ]

    backend = MMVLLM.__new__(MMVLLM)
    backend.engine = Engine()
    backend.processor_kwargs = {
        "use_fast": False,
        "min_pixels": 200704,
        "max_pixels": 200704,
    }
    backend.batch_size = 2
    backend.seed = 42
    backend.repetition_penalty = 1.05
    backend.eos = [151645, 151643]
    backend.sampling_class = lambda **kwargs: kwargs
    processor = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: "image prompt",
        tokenizer=SimpleNamespace(decode=lambda *a, **kw: "A"),
    )
    assert backend.generate_content_batch(processor, [([], [object()])], 50) == ["A"]
    assert received[0]["mm_processor_kwargs"] == backend.processor_kwargs
