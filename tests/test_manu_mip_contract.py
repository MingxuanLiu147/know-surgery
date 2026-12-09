"""Compare MANU's MIP recipe to the released four-statistic score."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from surgery import _compose_config  # noqa: E402
from trainer.unlearn.mm_manu import MMMANU, _ActivationMoments  # noqa: E402


def test_mip_recipe_uses_full_qa_and_source_statistics():
    cfg, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/manu_mip_qwen25vl3b_mllmu",
            "model.model_path=local-vanilla",
        ]
    )
    assert cfg.trainer.handler == "MMMANU"
    assert cfg.trainer.method_args.denominator_mode == "source_signed_sum"
    assert cfg.trainer.method_args.variance_correction == 1
    assert cfg.data.training_source == "ft_data"
    assert cfg.data.max_samples is None
    assert cfg.data.paired_modalities
    assert not cfg.model.lora.enabled


def test_streaming_score_matches_mip_sample_variance_and_signed_mean():
    # Negative means expose the difference from the previous absolute denominator.
    text = torch.tensor([[-2.0, 0.2], [-3.0, 0.3], [-1.0, 0.8]], dtype=torch.float64)
    multi = torch.tensor([[-4.0, 0.5], [-1.0, 0.7], [-2.0, 0.1]], dtype=torch.float64)
    moments = {
        "text": {"layer": _ActivationMoments()},
        "multimodal": {"layer": _ActivationMoments()},
    }
    for key, values in (("text", text), ("multimodal", multi)):
        moments[key]["layer"].update(values[:1], 0.1)
        moments[key]["layer"].update(values[1:], 0.1)
    run = MMMANU(
        torch.nn.Linear(2, 2),
        None,
        [None],
        [None],
        materialize=False,
        denominator_mode="source_signed_sum",
        variance_correction=1,
    )
    scores, _ = run._importance_from_moments(moments)
    epsilon = 1e-6
    t, m = text.mean(0), multi.mean(0)
    tf, mf = (text > 0.1).sum(0), (multi > 0.1).sum(0)
    ts, ms = text.square().sum(0), multi.square().sum(0)
    expected = (
        (m - t).abs() / (m + t + epsilon)
        + (mf - tf).abs() / (mf + tf + epsilon)
        + (multi.var(0) + text.var(0)).sqrt()
        + ((ms - ts).abs() / (ms + ts + epsilon)).sqrt()
    )
    torch.testing.assert_close(scores["layer"], expected.float())


def test_source_variance_rejects_single_qa_without_nan():
    moments = _ActivationMoments()
    moments.update(torch.tensor([[1.0, 2.0]]), 0.1)
    with pytest.raises(ValueError, match="at least two"):
        moments.finalized(1)
    assert torch.equal(
        moments.finalized(0)["variance"], torch.zeros(2, dtype=torch.float64)
    )
