"""JSONL loader + layout report for the ``visit_minutes`` evaluation set.

The loader is deliberately strict: a single bad line fails the whole load with a
message naming the line number, because a silently truncated evaluation set would
report metrics over a smaller set than the one the buyer contracted for.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

from pydantic import ValidationError

from app.modules.sai.eval.schema import (
    CATEGORIES,
    CATEGORY_QUOTA,
    CHUNK_THRESHOLD_CHARS,
    MAX_TRANSCRIPT_CHARS,
    MIN_TRANSCRIPT_CHARS,
    EvalSchemaError,
    SchemaExpectation,
    VisitDocument,
)

DocItem = Union[VisitDocument, SchemaExpectation]


def _coerce(line: str, lineno: int) -> DocItem:
    """Turn one JSONL line into a typed item; raise with the line number."""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise EvalSchemaError(f"第 {lineno} 行不是合法 JSON：{exc}") from exc
    if not isinstance(raw, dict) or "kind" not in raw:
        raise EvalSchemaError(f"第 {lineno} 行缺少 kind 字段")
    kind = raw.pop("kind")
    try:
        if kind == "document":
            return VisitDocument(**raw)
        if kind == "schema_expectation":
            return SchemaExpectation(**raw)
    except ValidationError as exc:
        raise EvalSchemaError(f"第 {lineno} 行（{raw.get('doc_id', '?')}）不符合 schema：{exc}") from exc
    except EvalSchemaError as exc:
        raise EvalSchemaError(f"第 {lineno} 行（{raw.get('doc_id', '?')}）：{exc}") from exc
    raise EvalSchemaError(f"第 {lineno} 行 kind={kind!r} 未知")


def load_items(path: Union[str, Path]) -> List[DocItem]:
    """Load every item of a JSONL file, validating each line."""
    text = Path(path).read_text(encoding="utf-8")
    items: List[DocItem] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        items.append(_coerce(line, lineno))
    if not items:
        raise EvalSchemaError(f"{path} 为空：评测集至少要有 1 行")
    return items


def split_items(items: Iterable[DocItem]) -> Tuple[List[VisitDocument], List[SchemaExpectation]]:
    """Partition a loaded file into documents and schema expectations (order kept)."""
    docs: List[VisitDocument] = []
    expects: List[SchemaExpectation] = []
    for item in items:
        if isinstance(item, VisitDocument):
            docs.append(item)
        else:
            expects.append(item)
    return docs, expects


def load_eval_set(path: Union[str, Path]) -> Tuple[List[VisitDocument], List[SchemaExpectation]]:
    """Convenience wrapper: load a path and split it."""
    return split_items(load_items(path))


# --------------------------------------------------------------------------- #
# Layout: the distribution the task description mandates
# --------------------------------------------------------------------------- #
@dataclass
class LayoutReport:
    """Measured composition of an evaluation set (every number is counted, not assumed)."""

    total_docs: int = 0
    by_category: Dict[str, int] = field(default_factory=dict)
    handwritten: int = 0
    over_threshold: int = 0
    min_chars: int = 0
    max_chars: int = 0
    schema_expectations: int = 0
    expected_invalid: int = 0
    duplicates: int = 0
    problems: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every contracted layout rule holds."""
        return not self.problems

    def as_dict(self) -> Dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "total_docs": self.total_docs,
            "by_category": dict(sorted(self.by_category.items())),
            "handwritten": self.handwritten,
            "over_chunk_threshold": self.over_threshold,
            "chunk_threshold_chars": CHUNK_THRESHOLD_CHARS,
            "min_transcript_chars": self.min_chars,
            "max_transcript_chars": self.max_chars,
            "schema_expectations": self.schema_expectations,
            "expected_invalid": self.expected_invalid,
            "duplicate_segment_texts": self.duplicates,
            "problems": list(self.problems),
            "files": list(self.files),
            "ok": self.ok,
        }


def check_layout(docs: List[VisitDocument], expects: List[SchemaExpectation]) -> LayoutReport:
    """Count the composition and list every rule the task description fixes."""
    report = LayoutReport(schema_expectations=len(expects))
    report.total_docs = len(docs)
    for cat in CATEGORIES:
        report.by_category[cat] = sum(1 for doc in docs if doc.category == cat)
    report.handwritten = sum(1 for doc in docs if doc.style == "handwritten_notes")
    report.over_threshold = sum(1 for doc in docs if doc.transcript_chars > CHUNK_THRESHOLD_CHARS)
    report.expected_invalid = sum(1 for exp in expects if not exp.expect_valid)
    lengths = [doc.transcript_chars for doc in docs]
    report.min_chars = min(lengths) if lengths else 0
    report.max_chars = max(lengths) if lengths else 0
    ids = [doc.doc_id for doc in docs]
    if len(set(ids)) != len(ids):
        report.problems.append("doc_id 重复")
    if report.total_docs != 30:
        report.problems.append(f"文档数 {report.total_docs} != 30")
    for cat, want in CATEGORY_QUOTA.items():
        got = report.by_category.get(cat, 0)
        if got != want:
            report.problems.append(f"{cat} 数量 {got} != {want}")
    if report.handwritten != 5:
        report.problems.append(f"手写要点文档 {report.handwritten} != 5")
    if report.over_threshold < 5:
        report.problems.append(
            f"超过切块阈值（{CHUNK_THRESHOLD_CHARS} 字）的文档 {report.over_threshold} < 5"
        )
    if report.min_chars < MIN_TRANSCRIPT_CHARS or report.max_chars > MAX_TRANSCRIPT_CHARS:
        report.problems.append(
            f"转写长度 [{report.min_chars}, {report.max_chars}] 超出 [{MIN_TRANSCRIPT_CHARS}, {MAX_TRANSCRIPT_CHARS}]"
        )
    thin_people = [doc.doc_id for doc in docs if len(doc.labels.decision_makers) < 2]
    if thin_people:
        report.problems.append(f"这些文档标注的决策人少于 2 位：{thin_people[:5]}")
    # A duplicated segment text would let a naive evidence check pass by luck.
    for doc in docs:
        texts = [seg.text for seg in doc.segments]
        report.duplicates += len(texts) - len(set(texts))
    if report.duplicates:
        report.problems.append(f"同一文档内出现 {report.duplicates} 段完全相同的分段文本（会让证据校验失真）")
    return report


__all__ = [
    "DocItem",
    "LayoutReport",
    "check_layout",
    "load_eval_set",
    "load_items",
    "split_items",
]
