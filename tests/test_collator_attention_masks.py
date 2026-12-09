"""Padding must not hide genuine tokens when PAD and EOS share an ID."""

from types import SimpleNamespace

import pytest
import torch

from data.collators import DataCollatorForSupervisedDataset


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_shared_pad_eos_keeps_real_eos_visible(padding_side):
    collator = DataCollatorForSupervisedDataset(
        SimpleNamespace(pad_token_id=2), padding_side=padding_side
    )
    batch = collator(
        [
            {"input_ids": torch.tensor([4, 2]), "labels": torch.tensor([-100, 2])},
            {
                "input_ids": torch.tensor([5, 6, 2]),
                "labels": torch.tensor([-100, 6, 2]),
            },
        ]
    )
    expected = [False, True, True] if padding_side == "left" else [True, True, False]
    assert batch["attention_mask"][0].tolist() == expected
    assert batch["attention_mask"][1].tolist() == [True, True, True]
    assert batch["labels"][0][batch["labels"][0] != -100].tolist() == [2]


def test_explicit_mask_preserves_padding_from_dataset():
    collator = DataCollatorForSupervisedDataset(SimpleNamespace(pad_token_id=2))
    batch = collator(
        [
            {
                "input_ids": torch.tensor([4, 2, 2]),
                "attention_mask": torch.tensor([1, 1, 0]),
            },
            {
                "input_ids": torch.tensor([5, 6, 2]),
                "attention_mask": torch.tensor([1, 1, 1]),
            },
        ]
    )
    assert batch["attention_mask"].tolist() == [[True, True, False], [True, True, True]]


def test_invalid_mask_shape_fails_before_model_execution():
    collator = DataCollatorForSupervisedDataset(SimpleNamespace(pad_token_id=2))
    with pytest.raises(ValueError, match="attention_mask must match"):
        collator(
            [{"input_ids": torch.tensor([4, 2]), "attention_mask": torch.tensor([1])}]
        )
