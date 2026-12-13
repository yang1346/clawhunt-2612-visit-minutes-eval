"""招商 AI (``sai``) module: the pieces this ticket ships.

``visit_minutes`` is the only task wired up here. ``pricing_inquiry`` is mentioned
in the CRM contract but has no extractor in this ticket; the evaluation CLI
reports it as *not registered* instead of pretending it scores.
"""

from __future__ import annotations

__all__ = ["eval", "extractors", "models", "REGISTERED_TASKS"]

#: Task names the local runner can actually evaluate.
REGISTERED_TASKS: tuple[str, ...] = ("visit_minutes",)
