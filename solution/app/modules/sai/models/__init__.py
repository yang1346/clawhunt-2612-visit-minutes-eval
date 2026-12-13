"""Structured-output schemas and the stub HTTP surface for ``sai``.

``app.main:app`` is a stub FastAPI-compatible surface. FastAPI is *not* a
dependency of this delivery (the evaluation harness is a pure-Python offline
tool), so :func:`build_stub_app` raises a clear error when it is called; the
evaluation CLI never calls it. The contract that a later ticket wires to is
:func:`GET /api/v1/sai/eval/summary` -> :class:`app.modules.sai.models.EvalReport`.
"""

from __future__ import annotations

__all__ = ["build_stub_app", "EVAL_SUMMARY_PATH"]

#: Route a future ticket mounts on the real FastAPI app.
EVAL_SUMMARY_PATH = "/api/v1/sai/eval/summary"


def build_stub_app() -> object:
    """Return the module-level ``app`` object.

    Raises:
        RuntimeError: always, because this ticket ships no ASGI app. The offline
            evaluation command (``python -m app.modules.sai.eval``) does not need
            one, and shipping an app we never started would be a false claim.
    """
    raise RuntimeError(
        "本单不提供 ASGI 应用；评测走离线命令 python -m app.modules.sai.eval run --task visit_minutes。"
        f"待接入时把 app.modules.sai.models.EvalReport 挂到 {EVAL_SUMMARY_PATH}。"
    )
