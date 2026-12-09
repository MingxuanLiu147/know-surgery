"""Compatibility imports for the result store and artifact readers."""
# ruff: noqa: F401 -- These names are the historical results module interface.

from ..catalog import ROOT
from .context import (
    METRIC_CONTEXT_FIELDS,
    _metric_identity,
    _metric_context,
    _unlearning_metric_context,
)
from .definitions import (
    METRICS,
    CURATED_DEMOS,
    COMPARISON_BASIS,
)
from .discovery import (
    _read_json,
    _read_yaml,
    _relative,
    _result_id,
    _operation,
    _INTERNAL_RESULT_ROOTS,
    _AUXILIARY_RESULT_PATH,
    _model_display,
    _modality,
    _quality_tier,
    _independent_cases,
    _candidate_dirs,
    _history_link,
    _checkpoint_eval_dir,
    _summary_paths,
    _run_eval_dirs,
)
from .evidence import (
    _run_status,
    run_evidence,
    _timeline,
)
from .fairness import (
    _known,
)
from .metadata import (
    _resolved_metadata,
    _fingerprint,
    _configured_files,
    _data_identity,
    _evaluation_settings,
    _recorded_sha256,
    _unlearning_settings,
    _comparison_metadata,
)
from .metrics import (
    _scalar_metrics,
    _has_evaluation,
)
from .store import (
    ResultStore,
)
