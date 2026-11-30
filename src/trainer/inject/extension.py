"""Generic multi-source input and loss interface for text injection trainers."""

import math
from collections.abc import Mapping

import torch
from torch.utils.data import Dataset


class NamedSources(Dataset):
    """Index by the primary dataset, cycling shorter auxiliary datasets."""

    def __init__(self, sources):
        if (
            not isinstance(sources, Mapping)
            or "primary" not in sources
            or len(sources) < 2
        ):
            raise ValueError(
                "Configure data.train with a primary and at least one auxiliary source."
            )
        if any(len(dataset) == 0 for dataset in sources.values()):
            raise ValueError("Each named training source must contain examples.")
        self.sources = dict(sources)

    def __len__(self):
        return len(self.sources["primary"])

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {
            role: dataset[index % len(dataset)]
            for role, dataset in self.sources.items()
        }


class MultiSourceLossMixin:
    """Extend a parent's loss with named, independently padded project datasets.

    An overriding objective receives the primary loss and outputs, all collated
    batches, and each source's target-token count over the accumulation window.
    """

    prepare_train_dataset = staticmethod(NamedSources)

    def __init__(self, *args, strength=0.0, **kwargs):
        self.strength = float(strength)
        if not math.isfinite(self.strength):
            raise ValueError("strength must be finite.")
        dataset = kwargs.get("train_dataset")
        self.source_names = tuple(dataset.sources) if dataset is not None else ()
        super().__init__(*args, **kwargs)

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        # HF prunes each example before our project collator sees it.
        for name in self.source_names:
            if name not in self._signature_columns:
                self._signature_columns.append(name)

    def _get_num_items_in_batch(self, batch_samples, device):
        count = super()._get_num_items_in_batch
        if not batch_samples or "primary" not in batch_samples[0]:
            return count(batch_samples, device)
        return {
            role: count([sample[role] for sample in batch_samples], device)
            for role in self.source_names
        }

    def source_loss(self, model, batch, token_count=None, **kwargs):
        """Return this source's parent loss and model outputs."""
        return super().compute_loss(
            model, batch, return_outputs=True, num_items_in_batch=token_count, **kwargs
        )

    def objective(self, model, batches, counts, primary_loss, outputs):
        """Return the complete scalar objective for a nonzero strength."""
        raise NotImplementedError("Implement objective in the child trainer.")

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs
    ):
        if "primary" not in inputs:
            return super().compute_loss(
                model, inputs, return_outputs, num_items_in_batch, **kwargs
            )
        counts = num_items_in_batch or {}
        loss, outputs = self.source_loss(
            model, inputs["primary"], counts.get("primary"), **kwargs
        )
        if self.strength != 0:
            loss = self.objective(model, inputs, counts, loss, outputs)
            if not torch.is_tensor(loss) or loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError(
                    "The extension objective must return a finite scalar tensor."
                )
            if (
                torch.is_grad_enabled()
                and self.model.training
                and not loss.requires_grad
            ):
                raise ValueError("The training objective must retain its gradient.")
            outputs.loss = loss
        return (loss, outputs) if return_outputs else loss
