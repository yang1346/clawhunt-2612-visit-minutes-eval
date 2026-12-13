"""Text extractors evaluated by the harness.

``visit_minutes`` ships a rule-based baseline. It is intentionally simple: the
deliverable is the *evaluation harness*, and the baseline exists so the metrics
have a real subject. Every weakness it has is documented in
``deliverable/ERROR_ANALYSIS.md`` with a measured error sample.
"""

from __future__ import annotations

__all__ = ["amount_guard", "visit_minutes", "EXTRACTORS", "get_extractor"]

from app.modules.sai.extractors import amount_guard, visit_minutes

#: Task name -> module exposing ``extract(doc)`` and ``extract_chunked(doc)``.
EXTRACTORS = {
    "visit_minutes": visit_minutes,
}


def get_extractor(task: str):
    """Return the extractor module registered for ``task``.

    Raises:
        KeyError: when no extractor is registered (never silently substitutes one).
    """
    if task not in EXTRACTORS:
        raise KeyError(f"task {task!r} 没有注册抽取器（已注册：{sorted(EXTRACTORS)}）")
    return EXTRACTORS[task]
