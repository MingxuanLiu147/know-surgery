"""Low precision model weights must round the sum, not the rank update first."""

import importlib

import pytest
import torch

import train
from test_matrix_edit_algorithms import make_editor
from trainer.edit.alphaedit import AlphaEditEditor
from trainer.edit.anyedit import AnyEditEditor
from trainer.edit.base import EditRequest
from trainer.edit.memit import MEMITEditor
from trainer.edit.rome import ROMEEditor


CASES = [
    (ROMEEditor, "native_adapted", None),
    (ROMEEditor, "official_reference", None),
    (MEMITEditor, "native_adapted", None),
    (MEMITEditor, "official_reference", None),
    (AlphaEditEditor, "official_reference", None),
    (AnyEditEditor, "official_reference", "memit"),
    (AnyEditEditor, "official_reference", "alphaedit"),
]


def precision_editor(tmp_path, monkeypatch, kind, variant, strategy):
    options = dict(layers=[0], implementation_variant=variant)
    if kind is not AlphaEditEditor:
        options["covariance_ridge"] = 0.0
    if kind is not AnyEditEditor:
        options.update(
            v_loss_mode="final_logits" if kind is ROMEEditor else "intermediate_logits",
            kl_direction="edited_to_base",
        )
    if kind in (MEMITEditor, AnyEditEditor):
        options["mom2_update_weight"] = 1.0
    if kind is MEMITEditor:
        options["edit_weight"] = 1.0
    if kind in (AlphaEditEditor, AnyEditEditor):
        options["l2"] = 1.0
    if kind is AnyEditEditor:
        options["strategy"] = strategy
    editor = make_editor(kind, tmp_path, **options)
    editor.model.to(dtype=torch.bfloat16)
    weight = editor.model.model.layers[0].mlp.down_proj.weight
    with torch.no_grad():
        weight.fill_(1)

    # Unit key and identity covariance/projection give a closed-form update:
    # ROME writes residual; the other systems divide residual by 1 + 1.
    keys = torch.zeros(24, 1)
    keys[0, 0] = 1
    residual = torch.full((1, 16), 0.00392 * (1 if kind is ROMEEditor else 2))
    module = importlib.import_module(
        f"trainer.edit.{kind.__name__.removesuffix('Editor').lower()}"
    )
    monkeypatch.setattr(module, "layer_stats", lambda *a, **k: {"mom2": torch.eye(24)})
    if kind is AnyEditEditor:
        monkeypatch.setattr(
            editor,
            "_compute_autoregressive_targets",
            lambda *a: ([1, 2], [1], residual.clone()),
        )
        monkeypatch.setattr(
            editor,
            "_collect_joint_activations",
            lambda *a: (keys, torch.zeros(24, 1), torch.zeros(1, 16)),
        )
    else:
        monkeypatch.setattr(module, "compute_z", lambda *a, **k: residual[0].clone())
        monkeypatch.setattr(
            module,
            "get_module_input_output_at_words",
            lambda *a, **k: (keys.T, torch.zeros(1, 16)),
        )
        monkeypatch.setattr(
            module, "get_layer_outputs_at_words", lambda *a, **k: torch.zeros(1, 16)
        )
    if kind in (AlphaEditEditor, AnyEditEditor):
        editor._projection_cache[0] = torch.eye(24)
    return editor, weight


@pytest.mark.parametrize("kind,variant,strategy", CASES)
@pytest.mark.parametrize("fail_after_write", [False, True])
def test_bfloat16_midpoint_update_and_restore(
    tmp_path, monkeypatch, kind, variant, strategy, fail_after_write
):
    editor, weight = precision_editor(tmp_path, monkeypatch, kind, variant, strategy)
    before = {
        name: value.detach().clone()
        for name, value in editor.model.state_dict().items()
    }
    update = torch.zeros_like(weight, dtype=torch.float32)
    update[:, 0] = 0.00392
    expected = (weight.detach().float() + update).to(torch.bfloat16)
    prematurely_rounded = weight.detach() + update.to(torch.bfloat16)
    assert torch.all(expected[:, 0] == 1.0078125)
    assert torch.all(prematurely_rounded[:, 0] == 1)

    solve = torch.linalg.solve
    solve_dtypes = []

    def record_solve(system, rhs, **kwargs):
        solve_dtypes.append(system.dtype)
        return solve(system, rhs, **kwargs)

    monkeypatch.setattr(torch.linalg, "solve", record_solve)
    if fail_after_write:
        method = {
            ROMEEditor: "_apply_rome_edit",
            MEMITEditor: "_apply_memit_edit",
            AlphaEditEditor: "_apply_alphaedit",
            AnyEditEditor: "_apply_joint_requests",
        }[kind]
        apply = getattr(editor, method)

        def fail(*args, **kwargs):
            apply(*args, **kwargs)
            torch.testing.assert_close(weight, expected, rtol=0, atol=0)
            raise RuntimeError("failure after correctly rounded write")

        monkeypatch.setattr(editor, method, fail)
    result = editor.edit(EditRequest("Alice lives in", "Alice", "Paris"))
    assert result["success"] is not fail_after_write, result
    if kind is not ROMEEditor:
        expected_dtype = (
            torch.float64
            if kind is AlphaEditEditor
            or (kind is MEMITEditor and variant == "official_reference")
            else torch.float32
        )
        assert solve_dtypes and set(solve_dtypes) == {expected_dtype}
    if fail_after_write:
        assert "failure after correctly rounded write" in result["error"]
        assert result["edited_count"] == 0
    else:
        torch.testing.assert_close(weight, expected, rtol=0, atol=0)
        # Exercise the same independent-case restore used by the public runner.
        train._restore_independent_model(editor, editor.model, before)
    for name, value in editor.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        assert value.dtype == before[name].dtype
