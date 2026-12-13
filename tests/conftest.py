"""Shared pytest fixtures for the ``visit_minutes`` evaluation harness.

The suite runs against the **on-disk** evaluation set (``solution/fixtures/eval_set/
visit_minutes.jsonl``) and the shipped package (``solution/app``), exactly as the
buyer would: ``solution/`` goes on ``sys.path`` so ``app.modules.sai.eval`` imports
the way it does under ``python -m app.modules.sai.eval``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pytest

PROJECT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent


def _find_solution_root() -> Path:
    """Locate the shipped ``solution/`` package root for both layouts.

    * project layout: ``Projects/2612/solution`` (tests at ``Projects/2612/tests``);
    * delivery layout: the directory holding ``tests/`` *is* the package root,
      because ``deliverable/solution/`` mirrors the sources and the delivered
      ``tests/`` sit next to ``fixtures/``.

    The quality gate runs this suite from the delivery tree, so both must work.
    """
    project_solution = PROJECT / "solution"
    if (project_solution / "app" / "modules" / "sai").is_dir():
        return project_solution
    parent = TESTS_DIR.parent
    if (parent / "app" / "modules" / "sai").is_dir():
        return parent
    raise RuntimeError(f"找不到评测框架所在的目录（已查 {project_solution} 与 {parent}）")


SOLUTION = _find_solution_root()
if str(SOLUTION) not in sys.path:
    sys.path.insert(0, str(SOLUTION))

from app.modules.sai.eval.evaluate import EvalRun, evaluate  # noqa: E402
from app.modules.sai.eval.loader import load_eval_set  # noqa: E402
from app.modules.sai.eval.schema import SchemaExpectation, VisitDocument  # noqa: E402
from app.modules.sai.extractors import visit_minutes  # noqa: E402


def _find_eval_set() -> Path:
    """The shipped JSONL evaluation set, in either layout."""
    candidates = [
        SOLUTION / "fixtures" / "eval_set" / "visit_minutes.jsonl",
        TESTS_DIR.parent / "fixtures" / "eval_set" / "visit_minutes.jsonl",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(f"找不到评测集（已查 {[str(c) for c in candidates]}）")


EVAL_SET = _find_eval_set()


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path of the project root (``Projects/2612``)."""
    return PROJECT


@pytest.fixture(scope="session")
def solution_root() -> Path:
    """Absolute path of the deliverable ``solution/`` directory."""
    return SOLUTION


@pytest.fixture(scope="session")
def eval_set_path() -> Path:
    """The shipped JSONL evaluation set."""
    return EVAL_SET


@pytest.fixture(scope="session")
def loaded() -> tuple[List[VisitDocument], List[SchemaExpectation]]:
    """Every document and planted schema sample, validated by the loader."""
    return load_eval_set(EVAL_SET)


@pytest.fixture(scope="session")
def docs(loaded) -> List[VisitDocument]:
    """The 30 documents."""
    return loaded[0]


@pytest.fixture(scope="session")
def schema_expectations(loaded) -> List[SchemaExpectation]:
    """The 10 planted schema-expectation samples."""
    return loaded[1]


@pytest.fixture(scope="session")
def shipped_run() -> EvalRun:
    """One real evaluation over the shipped set (both paths scored)."""
    return evaluate(
        EVAL_SET,
        task="visit_minutes",
        extractor=visit_minutes.extract,
        extractor_chunked=visit_minutes.extract_chunked,
    )


@pytest.fixture(scope="session")
def report_json(shipped_run: EvalRun) -> dict:
    """The JSON form of the shipped run (what ``report.json`` contains)."""
    return json.loads(json.dumps(shipped_run.as_dict(), ensure_ascii=False))
