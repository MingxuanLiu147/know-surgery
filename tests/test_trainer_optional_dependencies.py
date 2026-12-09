import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf


SRC = Path(__file__).resolve().parents[1] / "src"


def test_registry_does_not_import_deepspeed_for_ordinary_routes():
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
from trainer import load_trainer
assert 'deepspeed' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe, str(SRC)], check=True)


@pytest.mark.parametrize("destinations", [[], ["tensorboard"]])
def test_reporting_destinations_remain_native_lists(
    destinations, monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(SRC))
    from trainer import load_trainer_args

    config = OmegaConf.create(
        {"output_dir": str(tmp_path), "report_to": destinations, "use_cpu": True}
    )
    args = load_trainer_args(config, None)
    assert type(args.report_to) is list
    assert args.report_to == destinations
    assert all(isinstance(item, str) for item in args.report_to)
