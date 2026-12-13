"""``app.modules.sai.eval`` -- offline evaluation harness for the ``sai`` tasks.

Public surface:

* :mod:`.schema`   -- pydantic v2 models for the JSONL evaluation set and the
  extractor output;
* :mod:`.loader`   -- strict JSONL loader + evaluation-set layout report;
* :mod:`.metrics`  -- the twelve contracted metrics;
* :mod:`.chunking` -- the splitter used by the chunked path;
* :mod:`.gate`     -- the three thresholds and the non-zero exit code;
* :mod:`.evaluate` -- one run: load -> extract both paths -> score -> gate;
* :mod:`.report`   -- Markdown + JSON rendering.

Run it with ``python -m app.modules.sai.eval run --task visit_minutes``.
"""

from __future__ import annotations

__all__ = ["chunking", "evaluate", "gate", "loader", "metrics", "pii", "report", "schema"]
