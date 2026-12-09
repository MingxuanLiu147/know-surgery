import shutil
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("parent", ["FT", "LoRA", "DoRA", "AdaLoRA", "LoReFT"])
def test_custom_trainer_inherits_parent_in_place(tmp_path, parent):
    configs = tmp_path / "configs"
    shutil.copytree(CONFIGS, configs)
    child = configs / "trainer/inject/ExampleChild.yaml"
    child.write_text(
        f"defaults:\n  - /trainer/inject/{parent}@_here_\n  - _self_\n"
        "args:\n  logging_steps: 37\n",
        encoding="utf-8",
    )
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        direct = compose(config_name="inject", overrides=[f"trainer=inject/{parent}"])
        nested = compose(
            config_name="inject", overrides=["trainer=inject/ExampleChild"]
        )
    expected = OmegaConf.to_container(direct.trainer)
    expected["args"]["logging_steps"] = 37
    assert OmegaConf.to_container(nested.trainer) == expected
