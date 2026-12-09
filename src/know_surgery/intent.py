"""Read the sample count in a bilingual workbench request."""

import re


_SAMPLE_COUNT = re.compile(
    r"(?<![\d,])(\d{1,3}(?:,\d{3})+|\d+)\s*"
    r"(?:(?:independent|sequential|batch(?:ed)?|(?:zsre|counterfact)(?:_edit)?)\s+)*"
    r"(?:(?:edits?|cases?|samples?|records?|facts?)\b|条|个\s*(?:样本|记录|事实))",
    re.IGNORECASE,
)


def requested_sample_count(intent: str) -> int | None:
    """Return a stated number of examples separately from training steps."""
    match = _SAMPLE_COUNT.search(intent)
    return int(match.group(1).replace(",", "")) if match else None
