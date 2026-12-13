"""验收标准 #3：门槛未达标时命令返回非零退出码（测试）。

Three levels, because "the command exits non-zero" is easy to fake:

1. the pure gate (:func:`evaluate_thresholds`) fails on a missed every bound;
2. :func:`app.modules.sai.eval.__main__.main` returns a non-zero **process** code
   when the run it performs misses a threshold -- proved by really launching it in
   a subprocess with a deliberately degraded extractor;
3. the shipped command on the shipped set returns 0 *and* its three thresholds
   pass (so #3 is not satisfied by "always exits non-zero" either).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.modules.sai.eval import __main__ as cli
from app.modules.sai.eval.evaluate import evaluate
from app.modules.sai.eval.gate import (
    EXIT_HARNESS_ERROR,
    EXIT_THRESHOLD_MISSED,
    THRESHOLDS,
    evaluate_thresholds,
)
from app.modules.sai.extractors import visit_minutes


def test_c03_gate_fails_when_any_threshold_is_missed() -> None:
    """Each bound, missed on its own, makes the gate fail."""
    good = {"schema_pass_rate": 0.99, "needs_recall": 0.90, "hallucination_rate": 0.01}
    assert evaluate_thresholds(good).passed is True
    assert evaluate_thresholds(good).exit_code() == 0

    for key, value in (
        ("schema_pass_rate", 0.97),
        ("needs_recall", 0.84),
        ("hallucination_rate", 0.06),
    ):
        broken = dict(good)
        broken[key] = value
        verdict = evaluate_thresholds(broken)
        assert verdict.passed is False, key
        assert verdict.exit_code() == EXIT_THRESHOLD_MISSED, key
        assert [r.name for r in verdict.failed] == [key]

    # A metric that was not measured (None) is a failure, never a pass.
    assert evaluate_thresholds({"schema_pass_rate": None, "needs_recall": 1.0,
                                "hallucination_rate": 0.0}).passed is False


def _solution_root() -> Path:
    """The directory that holds ``app/`` (project layout or delivery layout)."""
    from conftest import SOLUTION  # noqa: PLC0415

    return SOLUTION


def _degraded_extractor(doc):
    """A deliberately broken extractor: every need is mis-typed and fabricated."""
    from app.modules.sai.eval.schema import ExtractOut, OutNeed

    broken = ExtractOut(
        doc_id=doc.doc_id,
        category=doc.category,
        needs=[
            OutNeed(need_type="其他", summary="臆造的条目", evidence_seqs=[1]),
            OutNeed(need_type="其他", summary="又一条臆造", evidence_seqs=[2]),
        ],
        decision_makers=[],
        next_steps=[],
        amounts=[],
        evidence_seqs=[1, 2],
        path="unchunked",
    )
    return broken


def test_c03_degraded_run_misses_the_gate(shipped_run_placeholder=None, eval_set_path: Path | None = None) -> None:
    """A run with a broken extractor really misses thresholds (no fabrication)."""
    from conftest import EVAL_SET  # noqa: PLC0415 - the suite-level fixture module

    run = evaluate(
        EVAL_SET,
        task="visit_minutes",
        extractor=_degraded_extractor,
        extractor_chunked=_degraded_extractor,
    )
    assert run.gate is not None
    assert run.gate.passed is False
    missed = {result.name for result in run.gate.failed}
    assert "needs_recall" in missed
    assert "hallucination_rate" in missed
    assert run.gate.exit_code() == EXIT_THRESHOLD_MISSED


def test_c03_cli_exits_non_zero_on_a_degraded_run(tmp_path: Path) -> None:
    """The real CLI process returns 2 when the run it performs misses a threshold."""
    # Drive the shipped CLI with a run-time injected degraded extractor, through a
    # helper script so the real argument parsing + exit-code path is exercised.
    helper = tmp_path / "degraded_run.py"
    helper.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(_solution_root())!r})",
                "from app.modules.sai.eval import __main__ as cli",
                "from app.modules.sai.extractors import EXTRACTORS, visit_minutes",
                "",
                "def broken(doc):",
                "    from app.modules.sai.eval.schema import ExtractOut",
                "    return ExtractOut(doc_id=doc.doc_id, category=doc.category, needs=[],",
                "                      decision_makers=[], next_steps=[], amounts=[],",
                "                      evidence_seqs=[], path='unchunked')",
                "",
                "EXTRACTORS['visit_minutes'].extract = broken",
                "EXTRACTORS['visit_minutes'].extract_chunked = broken",
                f"raise SystemExit(cli.main(['run', '--task', 'visit_minutes', '--quiet', '--out-dir', {str(tmp_path / 'out')!r}]))",
            ]
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(helper)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode != 0, proc.stdout[-2000:]
    assert proc.returncode == EXIT_THRESHOLD_MISSED, proc.returncode
    assert "门槛未达标" in proc.stderr, proc.stderr[-2000:]


def test_c03_cli_exits_non_zero_on_an_unusable_eval_set(tmp_path: Path) -> None:
    """A harness problem is also a non-zero exit, with its own distinct code."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"kind": "document", "doc_id": "VM-999"}\n', encoding="utf-8")
    code = cli.main(["run", "--task", "visit_minutes", "--quiet", "--eval-set", str(bad),
                     "--out-dir", str(tmp_path / "out")])
    assert code == EXIT_HARNESS_ERROR


def test_c03_unknown_task_is_rejected(tmp_path: Path) -> None:
    """An unregistered task never silently scores something else."""
    code = cli.main(["run", "--task", "pricing_inquiry", "--quiet", "--out-dir", str(tmp_path / "out")])
    assert code == EXIT_HARNESS_ERROR


def test_c03_shipped_command_passes_and_exits_zero(shipped_run, tmp_path: Path) -> None:
    """On the shipped set the command returns 0 and all three bounds hold."""
    assert shipped_run.gate is not None and shipped_run.gate.passed is True
    assert shipped_run.gate.exit_code() == 0
    assert len(shipped_run.gate.results) == len(THRESHOLDS) == 3
    out = tmp_path / "reports"
    code = cli.main(["run", "--task", "visit_minutes", "--quiet", "--out-dir", str(out)])
    assert code == 0
    assert (out / "report.json").is_file()
    # The JSON records the same verdict the exit code expressed.
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert payload["thresholds"]["passed"] is True
    assert payload["thresholds"]["exit_code"] == 0
