import json
import subprocess
import sys
from pathlib import Path


def test_normalized_id_integrity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "source.jsonl"
    output = tmp_path / "result.jsonl"
    rows = [
        {"id": "shared", "question": "First?", "answer": "A", "dataset_role": "forget"},
        {
            "id": "unique",
            "question": "Second?",
            "answer": "B",
            "dataset_role": "retain",
        },
    ]
    for extra in (
        [],
        [{"id": "shared", "question": "Missing answer"}, {**rows[1], "id": "shared"}],
    ):
        source.write_text("".join(json.dumps(row) + "\n" for row in rows + extra))
        run = subprocess.run(
            [
                sys.executable,
                str(root / ".claude/skills/normalize-knowledge/scripts/run.py"),
                "--input",
                str(source),
                "--operation",
                "unlearning",
                "--output",
                str(output),
            ]
        )
        assert run.returncode == (2 if extra else 0)
        report = json.loads(output.with_suffix(".manifest.json").read_text())
        assert (
            report["accepted"]
            == len(output.read_text().splitlines())
            == (3 if extra else 2)
        )
        assert report["unique_id_count"] == 2
        assert report["duplicate_id_rows"] == ({"shared": [0, 3]} if extra else {})
        assert report["rejected"] == (1 if extra else 0)
