"""The evaluation run: load -> extract on two paths -> score -> gate -> report.

The four steps are kept separate on purpose so the tests can drive any of them
with a synthetic input (a degraded extractor, a doctored eval set) without
touching the shipped fixtures.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from pydantic import ValidationError

from app.modules.sai.eval import metrics
from app.modules.sai.eval.gate import GateVerdict, evaluate_thresholds
from app.modules.sai.eval.loader import LayoutReport, check_layout, load_eval_set
from app.modules.sai.eval.schema import (
    ExtractOut,
    SchemaExpectation,
    VisitDocument,
    UNSURE,
)

PATHS: tuple[str, str] = ("unchunked", "chunked")

#: ``extractor(doc) -> ExtractOut``
ExtractFn = Callable[[VisitDocument], ExtractOut]

#: Characters that must never appear in the gold set (checked in the loader test too).
PII_PATTERNS: Dict[str, str] = {
    "cn_mobile": r"(?<!\d)(?:\+?86[\s\-]?)?1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)",
    "email": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "landline": r"(?<!\d)0\d{2,3}-\d{7,8}(?!\d)",
}


@dataclass
class DocRun:
    """Everything measured for one document on one extraction path."""

    doc_id: str
    path: str
    schema_valid: bool
    schema_error: str = ""
    pred: Optional[ExtractOut] = None


@dataclass
class PathMetrics:
    """The full metric bundle for one extraction path."""

    path: str
    schema_pass_rate: Optional[float] = None
    needs: Optional[metrics.NeedScore] = None
    roles: Optional[metrics.RoleScore] = None
    steps: Optional[metrics.StepScore] = None
    evidence: Optional[metrics.EvidenceScore] = None
    hallucination: Optional[metrics.HallucinationScore] = None
    amounts: Optional[metrics.AmountScore] = None
    schema_valid: int = 0
    schema_total: int = 0

    def key_numbers(self) -> Dict[str, Optional[float]]:
        """The numbers the gate and the comparison table use."""
        return {
            "schema_pass_rate": self.schema_pass_rate,
            "needs_recall": self.needs.micro_recall if self.needs else None,
            "needs_precision": self.needs.micro_precision if self.needs else None,
            "needs_f1": self.needs.micro_f1 if self.needs else None,
            "role_accuracy": self.roles.accuracy if self.roles else None,
            "next_steps_recall": self.steps.recall if self.steps else None,
            "next_steps_precision": self.steps.precision if self.steps else None,
            "owner_side_accuracy": self.steps.owner_accuracy if self.steps else None,
            "evidence_valid_rate": self.evidence.rate if self.evidence else None,
            "hallucination_rate": self.hallucination.rate if self.hallucination else None,
            "amount_intercepted": self.amounts.intercepted if self.amounts else 0,
            "amount_mentions": self.amounts.mentions if self.amounts else 0,
            "amount_caught": self.amounts.caught if self.amounts else 0,
            "amount_false_intercepts": self.amounts.false_intercepts if self.amounts else 0,
        }

    def as_dict(self) -> Dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "path": self.path,
            "schema_pass_rate": self.schema_pass_rate,
            "schema_valid": self.schema_valid,
            "schema_total": self.schema_total,
            "needs": self.needs.as_dict() if self.needs else None,
            "roles": self.roles.as_dict() if self.roles else None,
            "next_steps": self.steps.as_dict() if self.steps else None,
            "evidence": self.evidence.as_dict() if self.evidence else None,
            "hallucination": self.hallucination.as_dict() if self.hallucination else None,
            "amounts": self.amounts.as_dict() if self.amounts else None,
            "key_numbers": self.key_numbers(),
        }


@dataclass
class EvalRun:
    """The complete result of one ``run`` invocation."""

    task: str
    eval_set: str
    layout: LayoutReport
    paths: Dict[str, PathMetrics] = field(default_factory=dict)
    gate: Optional[GateVerdict] = None
    runs: List[DocRun] = field(default_factory=list)
    generated_at: str = ""
    python: str = ""
    platform: str = ""
    #: How many documents the chunked path actually split, and the chunk counts.
    chunked_docs: List[dict] = field(default_factory=list)

    @property
    def chunked_doc_count(self) -> int:
        """Number of records the chunked path really split into >1 chunk."""
        return len(self.chunked_docs)

    @property
    def primary(self) -> PathMetrics:
        """The path whose metrics the thresholds are applied to (unchunked)."""
        return self.paths["unchunked"]

    def comparison_rows(self) -> List[Dict[str, Any]]:
        """Rows of the chunked-vs-unchunked comparison table."""
        rows = []
        for label, key in (
            ("Schema 通过率", "schema_pass_rate"),
            ("needs 精确率（micro）", "needs_precision"),
            ("needs 召回率（micro）", "needs_recall"),
            ("needs F1（micro）", "needs_f1"),
            ("决策人 role 准确率", "role_accuracy"),
            ("next_steps 召回率", "next_steps_recall"),
            ("next_steps 精确率", "next_steps_precision"),
            ("owner_side 准确率", "owner_side_accuracy"),
            ("evidence_seqs 有效率", "evidence_valid_rate"),
            ("臆造率", "hallucination_rate"),
            ("金额拦截次数", "amount_intercepted"),
        ):
            plain = self.paths["unchunked"].key_numbers().get(key)
            chunked = self.paths["chunked"].key_numbers().get(key)
            delta = None
            if isinstance(plain, (int, float)) and isinstance(chunked, (int, float)):
                delta = round(float(chunked) - float(plain), 4)
            rows.append({"metric": label, "key": key, "unchunked": plain, "chunked": chunked, "delta": delta})
        return rows

    def as_dict(self) -> Dict[str, Any]:
        """Serialise for ``report.json``."""
        return {
            "schema_version": 1,
            "task": self.task,
            "eval_set": self.eval_set,
            "generated_at": self.generated_at,
            "environment": {"python": self.python, "platform": self.platform},
            "layout": self.layout.as_dict(),
            "paths": {name: pm.as_dict() for name, pm in self.paths.items()},
            "comparison": self.comparison_rows(),
            "chunked_docs": list(self.chunked_docs),
            "chunked_doc_count": self.chunked_doc_count,
            "thresholds": self.gate.as_dict() if self.gate else None,
            "doc_runs": [
                {"doc_id": run.doc_id, "path": run.path, "schema_valid": run.schema_valid, "error": run.schema_error}
                for run in self.runs
            ],
        }


# --------------------------------------------------------------------------- #
# One path
# --------------------------------------------------------------------------- #
def run_one_path(
    docs: Sequence[VisitDocument],
    expects: Sequence[SchemaExpectation],
    extractor: ExtractFn,
    *,
    path: str,
) -> tuple[PathMetrics, List[DocRun]]:
    """Extract and score every document on one path.

    Returns ``(aggregate, per-doc runs)``; ``per-doc runs`` keeps the *raw* output
    so the error analysis can quote what the extractor really said.
    """
    runs: List[DocRun] = []
    pairs_needs: List[tuple] = []
    pairs_roles: List[tuple] = []
    pairs_steps: List[tuple] = []
    pairs_evidence: List[tuple] = []
    pairs_hallucination: List[tuple] = []
    pairs_amounts: List[tuple] = []
    validity: List[bool] = []
    for doc in docs:
        try:
            raw = extractor(doc)
            pred: Optional[ExtractOut] = ExtractOut.model_validate(raw.model_dump())
            valid = True
            error = ""
        except (ValidationError, ValueError, TypeError) as exc:
            pred = None
            valid = False
            error = f"{type(exc).__name__}: {exc}"[:300]
        runs.append(DocRun(doc_id=doc.doc_id, path=path, schema_valid=valid, schema_error=error, pred=pred))
        validity.append(valid)
        valid_seqs: Set[int] = set(doc.segment_map)
        segments = {seq: seg.text for seq, seg in doc.segment_map.items()}
        gold = doc.labels
        pairs_needs.append((gold, pred, valid_seqs))
        pairs_roles.append((gold, pred))
        pairs_steps.append((gold, pred, valid_seqs, segments))
        pairs_evidence.append((gold, pred, valid_seqs))
        pairs_hallucination.append((gold, pred, segments))
        pairs_amounts.append((doc, pred, _violation_seqs(doc)))
    # The planted schema-expectation samples are part of the schema denominator.
    for sample in expects:
        try:
            _validate_payload(sample.payload)
            got_valid = True
            error = ""
        except (ValidationError, ValueError, TypeError) as exc:
            got_valid = False
            error = f"{type(exc).__name__}: {exc}"[:300]
        hits = got_valid == sample.expect_valid
        validity.append(hits)
        runs.append(
            DocRun(
                doc_id=f"{sample.doc_id}:{sample.defect or 'valid'}",
                path=path,
                schema_valid=hits,
                schema_error=error if not hits else "",
            )
        )
    metrics_out = PathMetrics(
        path=path,
        schema_valid=sum(1 for ok in validity if ok),
        schema_total=len(validity),
        schema_pass_rate=metrics.schema_rate(validity),
        needs=metrics.score_needs(pairs_needs),
        roles=metrics.score_roles(pairs_roles),
        steps=metrics.score_steps(pairs_steps),
        evidence=metrics.score_evidence(pairs_evidence),
        hallucination=metrics.score_hallucination(pairs_hallucination),
        amounts=metrics.score_amounts(pairs_amounts),
    )
    return metrics_out, runs


def _validate_payload(payload: Dict[str, Any]) -> None:
    """Validate a planted raw payload against :class:`ExtractOut`."""
    ExtractOut.model_validate(payload)


def _violation_seqs(doc: VisitDocument) -> Set[str]:
    """``{"<seq>", ...}`` of the amount mentions the gold marks as violations.

    The marker lives in the authored ``notes`` field as ``amount_violation=<seq>[,<seq>]``.
    """
    out: Set[str] = set()
    for token in doc.notes.split():
        if token.startswith("amount_violation="):
            out.update(part for part in token.split("=", 1)[1].split(",") if part)
    return out


# --------------------------------------------------------------------------- #
# Whole run
# --------------------------------------------------------------------------- #
def evaluate(
    eval_set: Path | str,
    *,
    task: str = "visit_minutes",
    extractor: ExtractFn,
    extractor_chunked: ExtractFn,
    thresholds=None,
) -> EvalRun:
    """Run the full evaluation over ``eval_set``.

    Args:
        eval_set: path of the JSONL evaluation set.
        task: task name (recorded in the report).
        extractor: unchunked extraction function.
        extractor_chunked: chunked extraction function.
        thresholds: override the contracted bounds (tests use this to prove the
            gate fails; the shipped CLI always passes the contracted ones).

    Returns:
        :class:`EvalRun` with both paths scored and the gate verdict.
    """
    docs, expects = load_eval_set(eval_set)
    layout = check_layout(docs, expects)
    run = EvalRun(
        task=task,
        eval_set=str(eval_set),
        layout=layout,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        python=f"{sys.version.split()[0]} ({platform.python_implementation()})",
        platform=platform.platform(),
    )
    plain, plain_runs = run_one_path(docs, expects, extractor, path="unchunked")
    chunked, chunked_runs = run_one_path(docs, expects, extractor_chunked, path="chunked")
    run.paths = {"unchunked": plain, "chunked": chunked}
    run.runs = plain_runs + chunked_runs
    run.chunked_docs = _chunk_report(docs)
    measured = dict(plain.key_numbers())
    run.gate = evaluate_thresholds(measured, thresholds) if thresholds is not None else evaluate_thresholds(measured)
    return run


def _chunk_report(docs: Sequence[VisitDocument]) -> List[dict]:
    """Which records the chunked path really splits, and into how many chunks."""
    from app.modules.sai.eval.chunking import chunk_bounds, chunk_segments

    out: List[dict] = []
    for doc in docs:
        chunks = chunk_segments(doc.segments, rendered_chars=doc.transcript_chars)
        if len(chunks) > 1:
            out.append(
                {
                    "doc_id": doc.doc_id,
                    "transcript_chars": doc.transcript_chars,
                    "chunks": len(chunks),
                    "bounds": chunk_bounds(chunks),
                }
            )
    return out


__all__ = [
    "DocRun",
    "EvalRun",
    "ExtractFn",
    "PATHS",
    "PII_PATTERNS",
    "PathMetrics",
    "evaluate",
    "run_one_path",
    "UNSURE",
]
