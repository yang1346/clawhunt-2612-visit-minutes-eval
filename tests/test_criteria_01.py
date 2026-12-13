"""验收标准 #1：评测集 30 份且分布符合要求，经正则扫描不含手机号、邮箱。

The criterion is checked the way the buyer will check it: count the real
documents on disk, measure the distribution from the loaded records (not from a
manifest that could disagree with them), and sweep the **raw JSONL bytes** with
the phone / e-mail patterns.

It also proves the scan is not vacuous: a string with a phone number and one with
an e-mail address are injected and must be caught, otherwise "0 hits" would not
mean anything.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.modules.sai.eval.pii import PII_PATTERNS, pii_is_clean, scan_eval_set, scan_text
from app.modules.sai.eval.schema import CHUNK_THRESHOLD_CHARS, MAX_TRANSCRIPT_CHARS, MIN_TRANSCRIPT_CHARS


def test_c01_eval_set_30_docs_with_required_distribution(
    eval_set_path: Path, docs, schema_expectations
) -> None:
    """30 documents, 10/10/10 by category, 5 handwritten, >=5 over the chunk threshold."""
    assert len(docs) == 30, f"评测集必须 30 份，实测 {len(docs)}"

    counts = {}
    for doc in docs:
        counts[doc.category] = counts.get(doc.category, 0) + 1
    assert counts == {"首次拜访": 10, "需求沟通": 10, "带看与复访": 10}, counts

    handwritten = [doc for doc in docs if doc.style == "handwritten_notes"]
    assert len(handwritten) == 5, f"手写要点样式必须 5 份，实测 {len(handwritten)}"
    # A handwritten record really has no speaker turns.
    for doc in handwritten:
        assert {seg.speaker for seg in doc.segments} == {"手写要点"}, doc.doc_id

    long_docs = [doc for doc in docs if doc.transcript_chars > CHUNK_THRESHOLD_CHARS]
    assert len(long_docs) >= 5, (
        f"转写超过切块阈值（{CHUNK_THRESHOLD_CHARS} 字）的文档必须 >= 5，实测 {len(long_docs)}"
    )

    lengths = [doc.transcript_chars for doc in docs]
    assert min(lengths) >= MIN_TRANSCRIPT_CHARS, min(lengths)
    assert max(lengths) <= MAX_TRANSCRIPT_CHARS, max(lengths)

    # Every document carries the four label groups the task lists.
    for doc in docs:
        assert doc.labels.needs, doc.doc_id
        assert len(doc.labels.decision_makers) >= 2, doc.doc_id
        assert doc.labels.next_steps, doc.doc_id
        assert doc.labels.evidence_seqs, doc.doc_id
        for need in doc.labels.needs:
            assert need.need_type in {"场地", "价格", "服务", "资源对接", "其他"}
            assert need.evidence_seqs
        for dm in doc.labels.decision_makers:
            assert dm.role in {"决策人", "影响人", "使用人", "对接人", "待确认"}
        for step in doc.labels.next_steps:
            assert step.owner_side in {"客户方", "我方"}

    # The planted schema samples are part of the set (they give the schema rate a
    # real denominator) and are labelled, never silently skipped.
    assert len(schema_expectations) == 10
    assert sum(1 for exp in schema_expectations if not exp.expect_valid) == 7


def test_c01_eval_set_has_no_phone_or_email(eval_set_path: Path) -> None:
    """The raw JSONL sweep finds zero phone numbers and zero e-mail addresses."""
    assert set(PII_PATTERNS) == {"cn_mobile", "email", "landline"}
    hits = scan_eval_set(eval_set_path)
    assert pii_is_clean(hits), f"评测集正则扫描不应命中，实测：{hits[:5]}"


def test_c01_pii_scan_is_not_vacuous() -> None:
    """The scanner really catches a phone number and an e-mail address."""
    phone = scan_text("客户电话 13900001111 请联系")
    assert any(hit["kind"] == "cn_mobile" for hit in phone), phone
    email = scan_text("联系方式 zhang.demo@corp-mail.test")
    assert any(hit["kind"] == "email" for hit in email), email
    landline = scan_text("座机 021-88889999")
    assert any(hit["kind"] == "landline" for hit in landline), landline
    assert pii_is_clean(scan_text("预算 8.5万元，第 12 层，2026 年"))

    # And a poisoned copy of the real file is rejected as a whole.
    poisoned = json.dumps({"x": "13900001111"}, ensure_ascii=False)
    assert scan_text(poisoned)


def test_c01_every_document_is_valid_jsonl(eval_set_path: Path) -> None:
    """Each line parses on its own (a truncated line fails the whole load)."""
    lines = [line for line in eval_set_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 40, f"30 份文档 + 10 条植入样本 = 40 行，实测 {len(lines)}"
    for index, line in enumerate(lines, 1):
        payload = json.loads(line)
        assert payload["kind"] in {"document", "schema_expectation"}, (index, payload.get("kind"))
        assert "doc_id" in payload
