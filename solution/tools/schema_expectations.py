"""Planted schema-expectation samples for the evaluation set.

The reported "Schema 通过率" is only meaningful if some outputs are *expected* to be
invalid. These samples are raw JSON objects (as a model or an older extractor
might emit them) plus the label "should this pass validation?". They are written
by hand here and scored as part of the denominator, so a harness that always says
"valid" cannot reach 100%.

Each sample names the document it pretends to come from and the defect in words,
which is what the buyer reads; the payload is deliberately broken in the way the
defect says.
"""

from __future__ import annotations

from typing import Any, Dict, List

from app.modules.sai.eval.schema import SchemaExpectation

#: (doc_id, expect_valid, defect, payload)
SAMPLES: List[Dict[str, Any]] = [
    {
        "doc_id": "VM-001",
        "expect_valid": True,
        "defect": "",
        "payload": {
            "doc_id": "VM-001",
            "category": "首次拜访",
            "needs": [
                {"need_type": "场地", "summary": "需要独立办公面积", "evidence_seqs": [3]},
                {"need_type": "价格", "summary": "预算 8.5 万元", "evidence_seqs": [6]},
            ],
            "decision_makers": [
                {"name": "客户·张总", "role": "决策人", "evidence_seqs": [4]},
                {"name": "客户·李工", "role": "影响人", "evidence_seqs": [5]},
            ],
            "next_steps": [
                {"action": "发报价", "owner_side": "我方", "evidence_seqs": [8]},
                {"action": "提供人员名单", "owner_side": "客户方", "evidence_seqs": [9]},
            ],
            "amounts": [],
            "evidence_seqs": [3, 4, 5, 6, 8, 9],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-002",
        "expect_valid": True,
        "defect": "",
        "payload": {
            "doc_id": "VM-002",
            "category": "需求沟通",
            "needs": [{"need_type": "服务", "summary": "合规与财税", "evidence_seqs": [2]}],
            "decision_makers": [
                {"name": "客户·王经理", "role": "对接人", "evidence_seqs": [2]},
                {"name": "客户·陈总", "role": "决策人", "evidence_seqs": [4]},
            ],
            "next_steps": [{"action": "确认时间", "owner_side": "客户方", "evidence_seqs": [7]}],
            "amounts": [],
            "evidence_seqs": [2, 4, 7],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-007",
        "expect_valid": False,
        "defect": "need_type 用了不在枚举里的值（「资质」），下游按枚举建索引会直接 KeyError",
        "payload": {
            "doc_id": "VM-007",
            "category": "首次拜访",
            "needs": [{"need_type": "资质", "summary": "医疗器械经营资质", "evidence_seqs": [2]}],
            "decision_makers": [{"name": "客户·曹总", "role": "决策人", "evidence_seqs": [3]}],
            "next_steps": [{"action": "准备方案", "owner_side": "我方", "evidence_seqs": [6]}],
            "amounts": [],
            "evidence_seqs": [2, 3, 6],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-009",
        "expect_valid": False,
        "defect": "evidence_seqs 是空的：条目没有出处，任何下游引用都无从复核",
        "payload": {
            "doc_id": "VM-009",
            "category": "首次拜访",
            "needs": [{"need_type": "场地", "summary": "整层面积", "evidence_seqs": []}],
            "decision_makers": [{"name": "客户·沈总", "role": "决策人", "evidence_seqs": [2]}],
            "next_steps": [{"action": "安排时间", "owner_side": "我方", "evidence_seqs": [5]}],
            "amounts": [],
            "evidence_seqs": [],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-012",
        "expect_valid": False,
        "defect": "owner_side 写成「对方」：枚举只允许 客户方 / 我方",
        "payload": {
            "doc_id": "VM-012",
            "category": "需求沟通",
            "needs": [{"need_type": "场地", "summary": "路演厅", "evidence_seqs": [2]}],
            "decision_makers": [{"name": "客户·傅总", "role": "决策人", "evidence_seqs": [3]}],
            "next_steps": [{"action": "确认场地档期", "owner_side": "对方", "evidence_seqs": [6]}],
            "amounts": [],
            "evidence_seqs": [2, 3, 6],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-015",
        "expect_valid": False,
        "defect": "金额以元为单位存了浮点数（125000.5），而约定是「分」的整数",
        "payload": {
            "doc_id": "VM-015",
            "category": "需求沟通",
            "needs": [{"need_type": "价格", "summary": "年度费用", "evidence_seqs": [4]}],
            "decision_makers": [{"name": "客户·魏总", "role": "决策人", "evidence_seqs": [2]}],
            "next_steps": [{"action": "发资料包", "owner_side": "我方", "evidence_seqs": [7]}],
            "amounts": [
                {
                    "raw": "125.0万元",
                    "amount_cents": 125000.5,
                    "unit": "万元",
                    "redacted": "约 125.0 万元",
                    "intercepted": False,
                    "hard_bound_violation": False,
                    "evidence_seqs": [4],
                }
            ],
            "evidence_seqs": [2, 4, 7],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-018",
        "expect_valid": False,
        "defect": "多余字段 confidence 未在契约里定义（额外的 0.82 是「看起来合理但没人消费」的字段）",
        "payload": {
            "doc_id": "VM-018",
            "category": "需求沟通",
            "needs": [{"need_type": "服务", "summary": "属地服务", "evidence_seqs": [2], "confidence": 0.82}],
            "decision_makers": [{"name": "客户·秦总", "role": "决策人", "evidence_seqs": [3]}],
            "next_steps": [{"action": "安排时间", "owner_side": "我方", "evidence_seqs": [5]}],
            "amounts": [],
            "evidence_seqs": [2, 3, 5],
            "path": "unchunked",
        },
    },
    {
        "doc_id": "VM-021",
        "expect_valid": False,
        "defect": "决策人 role 用了「老板」这种口语说法，与平台 taxonomy 不一致",
        "payload": {
            "doc_id": "VM-021",
            "category": "带看与复访",
            "needs": [{"need_type": "场地", "summary": "整层面积", "evidence_seqs": [3]}],
            "decision_makers": [{"name": "客户·傅总", "role": "老板", "evidence_seqs": [3]}],
            "next_steps": [{"action": "发报价", "owner_side": "我方", "evidence_seqs": [9]}],
            "amounts": [],
            "evidence_seqs": [3, 9],
            "path": "chunked",
        },
    },
    {
        "doc_id": "VM-024",
        "expect_valid": True,
        "defect": "",
        "payload": {
            "doc_id": "VM-024",
            "category": "带看与复访",
            "needs": [
                {"need_type": "场地", "summary": "会议室", "evidence_seqs": [3]},
                {"need_type": "服务", "summary": "属地工商", "evidence_seqs": [6]},
            ],
            "decision_makers": [
                {"name": "客户·程总", "role": "决策人", "evidence_seqs": [3]},
                {"name": "客户·萧经理", "role": "对接人", "evidence_seqs": [6]},
                {"name": "客户·吕工程师", "role": "使用人", "evidence_seqs": [4]},
            ],
            "next_steps": [
                {"action": "发空间资料包", "owner_side": "我方", "evidence_seqs": [7]},
                {"action": "确认内部时间", "owner_side": "客户方", "evidence_seqs": [9]},
            ],
            "amounts": [],
            "evidence_seqs": [3, 4, 6, 7, 9],
            "path": "chunked",
        },
    },
    {
        "doc_id": "VM-027",
        "expect_valid": False,
        "defect": "金额处以万元记的 string 写进了整型字段（amount_cents=15000.0 万），单位换算完全错位",
        "payload": {
            "doc_id": "VM-027",
            "category": "带看与复访",
            "needs": [{"need_type": "价格", "summary": "年度预算", "evidence_seqs": [2]}],
            "decision_makers": [{"name": "客户·何总", "role": "决策人", "evidence_seqs": [2]}],
            "next_steps": [{"action": "发资料包", "owner_side": "我方", "evidence_seqs": [8]}],
            "amounts": [
                {
                    "raw": "1500.0万元",
                    "amount_cents": 15000.0,
                    "unit": "万元",
                    "redacted": "约 1500.0 万元",
                    "intercepted": True,
                    "hard_bound_violation": True,
                    "evidence_seqs": [5],
                }
            ],
            "evidence_seqs": [2, 5, 8],
            "path": "chunked",
        },
    },
]


def build_expectations() -> List[SchemaExpectation]:
    """Validate the hand-written samples into typed expectations."""
    out: List[SchemaExpectation] = []
    for sample in SAMPLES:
        out.append(
            SchemaExpectation(
                doc_id=sample["doc_id"],
                expect_valid=bool(sample["expect_valid"]),
                defect=sample["defect"] or None,
                payload=sample["payload"],
            )
        )
    return out


__all__ = ["SAMPLES", "build_expectations"]
