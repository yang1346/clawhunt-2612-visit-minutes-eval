"""Loader, schema and chunking tests (the harness's foundations).

Everything the metrics assume lives here: the JSONL contract, the label/evidence
consistency rules, and the chunker's coverage guarantee. A bug in this file would
silently move every number in the report, so the invariants are asserted directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.modules.sai.eval.chunking import chunk_bounds, chunk_segments, needs_chunking
from app.modules.sai.eval.evaluate import run_one_path
from app.modules.sai.eval.loader import check_layout, load_eval_set, load_items, split_items
from app.modules.sai.eval.schema import (
    CHUNK_THRESHOLD_CHARS,
    EvalSchemaError,
    ExtractOut,
    GoldLabels,
    GoldNeed,
    SchemaExpectation,
    VisitDocument,
)
from app.modules.sai.extractors import visit_minutes


# --------------------------------------------------------------------------- #
# loader
# --------------------------------------------------------------------------- #
def test_loader_rejects_a_broken_line_with_its_line_number(tmp_path: Path) -> None:
    """A line that fails the schema is reported with its own line number."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"kind": "document", "doc_id": "VM-001"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalSchemaError) as excinfo:
        load_items(bad)
    assert "第 1 行" in str(excinfo.value)


def test_loader_reports_the_broken_json_line_number(tmp_path: Path, docs) -> None:
    """A line that is not JSON reports that exact line, after a valid prefix."""
    good_line = json.dumps({"kind": "document", **docs[0].model_dump()}, ensure_ascii=False)
    bad = tmp_path / "mixed.jsonl"
    bad.write_text(good_line + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(EvalSchemaError) as excinfo:
        load_items(bad)
    assert "第 2 行" in str(excinfo.value)
    assert "合法 JSON" in str(excinfo.value)


def test_document_requires_two_decision_makers(tmp_path: Path, docs) -> None:
    """A record naming only one person is rejected (document-level rule)."""
    payload = json.loads(json.dumps(docs[0].model_dump(), ensure_ascii=False))
    payload["kind"] = "document"
    payload["labels"]["decision_makers"] = payload["labels"]["decision_makers"][:1]
    bad = tmp_path / "thin.jsonl"
    bad.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(EvalSchemaError) as excinfo:
        load_items(bad)
    assert "决策人" in str(excinfo.value)


def test_loader_rejects_a_short_transcript(tmp_path: Path, docs) -> None:
    """A record below the 1500-character floor is rejected, not scored."""
    payload = json.loads(json.dumps(docs[0].model_dump(), ensure_ascii=False))
    payload["raw_text"] = payload["raw_text"][:200]
    payload["kind"] = "document"
    bad = tmp_path / "short.jsonl"
    bad.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(EvalSchemaError) as excinfo:
        load_items(bad)
    assert "1500" in str(excinfo.value)


def test_loader_rejects_unknown_segment_references(tmp_path: Path, docs) -> None:
    """A label citing a segment that does not exist is a hard error."""
    payload = json.loads(json.dumps(docs[0].model_dump(), ensure_ascii=False))
    payload["kind"] = "document"
    payload["labels"]["needs"][0]["evidence_seqs"] = [999]
    bad = tmp_path / "dangling.jsonl"
    bad.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(EvalSchemaError):
        load_items(bad)


def test_split_items_keeps_both_kinds(loaded) -> None:
    """Both document kinds survive loading, in order."""
    docs, expectations = loaded
    assert len(docs) == 30
    assert len(expectations) == 10
    assert all(isinstance(item, VisitDocument) for item in docs)
    assert all(isinstance(item, SchemaExpectation) for item in expectations)


def test_layout_detects_a_wrong_distribution(docs, schema_expectations) -> None:
    """Dropping one category breaks the layout check (so #1 cannot drift silently)."""
    trimmed = [doc for doc in docs if doc.category != "带看与复访"]
    report = check_layout(trimmed, schema_expectations)
    assert report.ok is False
    assert any("带看与复访" in problem for problem in report.problems)
    assert any("30" in problem for problem in report.problems)


def test_layout_of_the_shipped_set_is_clean(docs, schema_expectations) -> None:
    """The shipped set satisfies every layout rule the task description fixes."""
    report = check_layout(docs, schema_expectations)
    assert report.ok is True, report.problems
    assert report.handwritten == 5
    assert report.over_threshold >= 5


# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
def test_extract_out_rejects_unknown_need_type() -> None:
    """The need_type enum is closed."""
    with pytest.raises(Exception):
        ExtractOut(
            doc_id="VM-001", category="首次拜访", needs=[{"need_type": "资质", "summary": "x", "evidence_seqs": [1]}],
            decision_makers=[], next_steps=[], amounts=[], evidence_seqs=[1], path="unchunked",
        )


def test_extract_out_rejects_extra_fields() -> None:
    """No silent extra keys: an unconsumed ``confidence`` is a contract violation."""
    with pytest.raises(Exception):
        ExtractOut(
            doc_id="VM-001", category="首次拜访", needs=[], decision_makers=[],
            next_steps=[], amounts=[], evidence_seqs=[], path="unchunked", confidence=0.9,
        )


def test_gold_labels_require_evidence() -> None:
    """A gold need without an evidence segment is not a label."""
    with pytest.raises(Exception):
        GoldNeed(need_type="价格", summary="预算", evidence_seqs=[])


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def test_short_record_is_one_chunk(docs) -> None:
    """A record at or below the threshold is not split."""
    short = next(doc for doc in docs if doc.transcript_chars <= CHUNK_THRESHOLD_CHARS)
    chunks = chunk_segments(short.segments, rendered_chars=short.transcript_chars)
    assert len(chunks) == 1
    assert chunks[0] == list(short.segments)


def test_long_record_is_split_and_fully_covered(docs) -> None:
    """Every segment appears exactly once, in order, across the chunks."""
    for doc in docs:
        chunks = chunk_segments(doc.segments, rendered_chars=doc.transcript_chars)
        flattened = [seg for chunk in chunks for seg in chunk]
        assert [seg.seq for seg in flattened] == [seg.seq for seg in doc.segments], doc.doc_id
        if doc.transcript_chars > CHUNK_THRESHOLD_CHARS:
            assert len(chunks) > 1, doc.doc_id
            # Chunks are contiguous bands, not interleaved.
            for left, right in zip(chunks, chunks[1:]):
                assert left[-1].seq < right[0].seq, doc.doc_id


def test_chunk_bounds_reports_ranges() -> None:
    """``chunk_bounds`` describes each chunk by its seq span."""
    from app.modules.sai.eval.schema import Segment

    segs = [Segment(seq=i, speaker="手写要点", text="x" * 10) for i in range(1, 11)]
    chunks = chunk_segments(segs, rendered_chars=10_000)
    bounds = chunk_bounds(chunks)
    assert bounds[0]["first_seq"] == 1
    assert bounds[-1]["last_seq"] == 10
    assert sum(b["chars"] for b in bounds) == 100


def test_needs_chunking_uses_the_threshold() -> None:
    """The predicate is strictly greater-than, matching the report's wording."""
    assert needs_chunking("x" * CHUNK_THRESHOLD_CHARS) is False
    assert needs_chunking("x" * (CHUNK_THRESHOLD_CHARS + 1)) is True


# --------------------------------------------------------------------------- #
# run_one_path
# --------------------------------------------------------------------------- #
def test_run_one_path_penalises_a_broken_extractor(docs, schema_expectations) -> None:
    """A schema-invalid output is counted as invalid, not skipped."""
    def invalid_extractor(doc):
        # A payload whose need_type is outside the closed enum: constructing the
        # real output type raises, which is exactly what the harness must catch.
        return ExtractOut(
            doc_id=doc.doc_id,
            category=doc.category,
            needs=[{"need_type": "资质", "summary": "x", "evidence_seqs": [1]}],  # type: ignore[list-item]
            decision_makers=[],
            next_steps=[],
            amounts=[],
            evidence_seqs=[1],
            path="unchunked",
        )

    metrics_, runs = run_one_path(docs, schema_expectations, invalid_extractor, path="unchunked")
    invalid_docs = [run for run in runs if run.doc_id.startswith("VM-") and not run.schema_valid]
    assert len(invalid_docs) == len(docs)
    assert metrics_.schema_pass_rate < 1.0
    # Every document is still in the denominator.
    assert metrics_.schema_total == len(docs) + len(schema_expectations)


def test_shipped_extractor_is_schema_valid_on_every_document(docs) -> None:
    """The baseline's output type-checks on the whole set."""
    for doc in docs:
        output = visit_minutes.extract(doc)
        assert output.doc_id == doc.doc_id
        assert output.category == doc.category
        assert set(output.evidence_seqs) <= set(doc.segment_map), doc.doc_id


def test_chunked_output_cites_only_real_segments(docs) -> None:
    """Whatever the merge does, it cannot invent a seq."""
    for doc in docs:
        output = visit_minutes.extract_chunked(doc)
        assert set(output.evidence_seqs) <= set(doc.segment_map), doc.doc_id
