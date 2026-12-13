"""Metric implementations: every formula checked against hand-computed cases.

The harness is the product, so its arithmetic is tested directly: each metric gets
a tiny synthetic input where the expected value can be worked out by hand, plus at
least one case where the *subtle* part of the definition (one-to-one matching,
type equality, owner-side conditioning, unspecified denominators) decides the
answer.
"""

from __future__ import annotations

from app.modules.sai.eval import metrics
from app.modules.sai.eval.gate import (
    EXIT_THRESHOLD_MISSED,
    THRESHOLDS,
    Threshold,
    evaluate_thresholds,
)
from app.modules.sai.eval.schema import (
    ExtractOut,
    GoldDecisionMaker,
    GoldLabels,
    GoldNeed,
    GoldNextStep,
    OutAmount,
    OutDecisionMaker,
    OutNeed,
    OutNextStep,
)


def _gold(needs=(), dms=(), steps=(), evidence=(1, 2, 3)) -> GoldLabels:
    """Build a minimal valid :class:`GoldLabels` (the schema requires >= 2 named people)."""
    return GoldLabels(
        needs=list(needs) or [GoldNeed(need_type="其他", summary="占位", evidence_seqs=[3])],
        decision_makers=list(dms)
        or [
            GoldDecisionMaker(name="甲", role="对接人", evidence_seqs=[1]),
            GoldDecisionMaker(name="乙", role="对接人", evidence_seqs=[2]),
        ],
        next_steps=list(steps) or [GoldNextStep(action="发资料", owner_side="我方", evidence_seqs=[2])],
        evidence_seqs=list(evidence),
    )


def _pred(needs=(), dms=(), steps=(), amounts=(), evidence=(1, 2, 3), doc_id="VM-001") -> ExtractOut:
    return ExtractOut(
        doc_id=doc_id,
        category="首次拜访",
        needs=list(needs),
        decision_makers=list(dms),
        next_steps=list(steps),
        amounts=list(amounts),
        evidence_seqs=list(evidence),
        path="unchunked",
    )


# --------------------------------------------------------------------------- #
# schema rate
# --------------------------------------------------------------------------- #
def test_schema_rate_basic_and_empty() -> None:
    """The rate is the mean of the validity flags; nothing measured is None."""
    assert metrics.schema_rate([True, True, False, True]) == 0.75
    assert metrics.schema_rate([True]) == 1.0
    assert metrics.schema_rate([]) is None


# --------------------------------------------------------------------------- #
# needs precision / recall
# --------------------------------------------------------------------------- #
def test_needs_perfect_match() -> None:
    """One predicted need citing the gold segment is a hit on both sides."""
    gold = _gold(needs=[GoldNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.micro_precision == 1.0
    assert score.micro_recall == 1.0
    assert score.micro_f1 == 1.0


def test_needs_type_mismatch_is_not_a_hit() -> None:
    """Same evidence, wrong need_type -> neither precision nor recall."""
    gold = _gold(needs=[GoldNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="服务", summary="预算", evidence_seqs=[1])])
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.micro_precision == 0.0
    assert score.micro_recall == 0.0


def test_needs_evidence_mismatch_is_not_a_hit() -> None:
    """Right type, wrong evidence -> neither precision nor recall."""
    gold = _gold(needs=[GoldNeed(need_type="场地", summary="工位", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="场地", summary="工位", evidence_seqs=[2])])
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.micro_precision == 0.0
    assert score.micro_recall == 0.0


def test_needs_duplicates_are_penalised_one_to_one() -> None:
    """Two predictions of one gold need -> precision 1/2, recall 1/1."""
    gold = _gold(needs=[GoldNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    pred = _pred(
        needs=[
            OutNeed(need_type="价格", summary="a", evidence_seqs=[1]),
            OutNeed(need_type="价格", summary="b", evidence_seqs=[1]),
        ]
    )
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.micro_precision == 0.5
    assert score.micro_recall == 1.0
    assert score.per_type["价格"]["matched"] == 1


def test_needs_invalid_evidence_is_dropped_from_precision() -> None:
    """A prediction citing a non-existent seq cannot count as a true positive."""
    gold = _gold(needs=[GoldNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="价格", summary="x", evidence_seqs=[99])])
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.pred_count == 0
    assert score.micro_recall == 0.0


def test_needs_macro_average_skips_undefined_types() -> None:
    """``其他`` has no gold and no prediction, so it must not enter the macro mean."""
    gold = _gold(needs=[GoldNeed(need_type="价格", summary="预算", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="价格", summary="x", evidence_seqs=[1])])
    score = metrics.score_needs([(gold, pred, {1, 2, 3})])
    assert score.per_type["其他"]["precision"] is None
    assert score.macro_precision == 1.0
    assert score.macro_recall == 1.0


# --------------------------------------------------------------------------- #
# role accuracy
# --------------------------------------------------------------------------- #
def test_role_accuracy_counts_only_named_people() -> None:
    """A decision maker the extractor never named is a miss, not an error."""
    gold = _gold(dms=[
        GoldDecisionMaker(name="甲", role="决策人", evidence_seqs=[1]),
        GoldDecisionMaker(name="乙", role="影响人", evidence_seqs=[2]),
        GoldDecisionMaker(name="丙", role="对接人", evidence_seqs=[3]),
    ])
    pred = _pred(dms=[
        OutDecisionMaker(name="甲", role="决策人", evidence_seqs=[1]),
        OutDecisionMaker(name="乙", role="使用人", evidence_seqs=[2]),
    ])
    score = metrics.score_roles([(gold, pred)])
    assert score.gold_names == 3
    assert score.named == 2
    assert score.correct == 1
    assert score.accuracy == 0.5
    assert score.missing_names == ["丙"]


def test_role_accuracy_is_none_when_nobody_was_named() -> None:
    """No identified names -> undefined accuracy, never a fabricated 0 or 1."""
    gold = _gold(dms=[GoldDecisionMaker(name="甲", role="决策人", evidence_seqs=[1])])
    score = metrics.score_roles([(gold, _pred(dms=[]))])
    assert score.named == 0
    assert score.accuracy is None


def test_role_unsure_is_scored_like_any_other_value() -> None:
    """``待确认`` is a value, not a wildcard: predicting 决策人 is wrong."""
    gold = _gold(dms=[GoldDecisionMaker(name="甲", role="待确认", evidence_seqs=[1])])
    right = metrics.score_roles([(gold, _pred(dms=[OutDecisionMaker(name="甲", role="待确认", evidence_seqs=[1])]))])
    wrong = metrics.score_roles([(gold, _pred(dms=[OutDecisionMaker(name="甲", role="决策人", evidence_seqs=[1])]))])
    assert right.accuracy == 1.0
    assert wrong.accuracy == 0.0


# --------------------------------------------------------------------------- #
# next steps: recall + owner side
# --------------------------------------------------------------------------- #
def test_step_recall_and_owner_accuracy_are_separate() -> None:
    """A step found with the wrong owner side counts for recall, not for owner."""
    gold = _gold(steps=[
        GoldNextStep(action="发报价", owner_side="我方", evidence_seqs=[1]),
        GoldNextStep(action="提供名单", owner_side="客户方", evidence_seqs=[2]),
    ])
    pred = _pred(steps=[
        OutNextStep(action="发报价", owner_side="我方", evidence_seqs=[1]),
        OutNextStep(action="提供名单", owner_side="我方", evidence_seqs=[2]),
    ])
    score = metrics.score_steps([(gold, pred, {1, 2, 3}, {1: "那我这边报价", 2: "我们先提供名单", 3: "x"})])
    assert score.matched == 2
    assert score.recall == 1.0
    assert score.owner_checked == 2
    assert score.owner_correct == 1
    assert score.owner_accuracy == 0.5


def test_step_matched_once_only() -> None:
    """One gold step cannot be covered by three predictions three times."""
    gold = _gold(steps=[GoldNextStep(action="发报价", owner_side="我方", evidence_seqs=[1])])
    pred = _pred(steps=[
        OutNextStep(action="a", owner_side="我方", evidence_seqs=[1]),
        OutNextStep(action="b", owner_side="我方", evidence_seqs=[1]),
        OutNextStep(action="c", owner_side="我方", evidence_seqs=[1]),
    ])
    score = metrics.score_steps([(gold, pred, {1, 2, 3}, {1: "x", 2: "x", 3: "x"})])
    assert score.matched == 1
    assert score.precision == round(1 / 3, 4)


def test_step_invalid_evidence_is_counted_not_scored() -> None:
    """Predictions citing a seq outside the document never reach the score."""
    gold = _gold(steps=[GoldNextStep(action="发报价", owner_side="我方", evidence_seqs=[1])])
    pred = _pred(steps=[OutNextStep(action="发报价", owner_side="我方", evidence_seqs=[77])])
    score = metrics.score_steps([(gold, pred, {1, 2, 3}, {1: "x", 2: "x", 3: "x"})])
    assert score.invalid_evidence == 1
    assert score.pred == 0
    assert score.recall == 0.0


# --------------------------------------------------------------------------- #
# evidence validity
# --------------------------------------------------------------------------- #
def test_evidence_rate_counts_out_of_range_citations() -> None:
    """Two of four cited seqs are outside 1..3 -> rate 0.5."""
    gold = _gold()
    pred = _pred(evidence=[1, 2, 9, 10])
    score = metrics.score_evidence([(gold, pred, {1, 2, 3})])
    assert score.cited == 4
    assert score.valid == 2
    assert score.rate == 0.5


def test_evidence_rate_none_when_nothing_cited() -> None:
    """No citations -> undefined, not 100%."""
    score = metrics.score_evidence([(_gold(), _pred(evidence=[]), {1, 2, 3})])
    assert score.cited == 0
    assert score.rate is None


def test_evidence_rate_ignores_missing_prediction() -> None:
    """A schema-rejected document contributes nothing to the evidence denominator."""
    score = metrics.score_evidence([(_gold(), None, {1, 2, 3})])
    assert score.cited == 0


# --------------------------------------------------------------------------- #
# hallucination
# --------------------------------------------------------------------------- #
def test_hallucination_matched_item_is_supported() -> None:
    """A need matching the gold is supported even with a very short segment."""
    gold = _gold(needs=[GoldNeed(need_type="场地", summary="工位", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="场地", summary="x", evidence_seqs=[1])])
    score = metrics.score_hallucination([(gold, pred, {1: "嗯", 2: "好", 3: "行"})])
    assert score.unsupported == 0
    assert score.rate == 0.0


def test_hallucination_unsupported_item_counts() -> None:
    """A need with no gold match and no keyword in its segment is unsupported."""
    gold = _gold(needs=[GoldNeed(need_type="场地", summary="工位", evidence_seqs=[1])])
    pred = _pred(
        needs=[
            OutNeed(need_type="场地", summary="x", evidence_seqs=[1]),
            OutNeed(need_type="价格", summary="y", evidence_seqs=[2]),
        ]
    )
    score = metrics.score_hallucination([(gold, pred, {1: "工位", 2: "今天天气不错", 3: "x"})])
    assert score.unsupported == 1
    assert score.predicted == 2
    assert score.rate == 0.5


def test_hallucination_lexical_support_saves_an_item() -> None:
    """A need the gold does not match is still supported when its segment has the keyword."""
    gold = _gold(needs=[GoldNeed(need_type="场地", summary="工位", evidence_seqs=[1])])
    pred = _pred(needs=[OutNeed(need_type="价格", summary="y", evidence_seqs=[2])])
    score = metrics.score_hallucination([(gold, pred, {1: "工位", 2: "预算大概八万五", 3: "x"})])
    assert score.unsupported == 0


def test_hallucination_uses_actual_names_for_decision_makers() -> None:
    """An invented person whose name is nowhere in the cited segment is unsupported."""
    gold = _gold(dms=[GoldDecisionMaker(name="甲", role="决策人", evidence_seqs=[1])])
    real = _pred(dms=[OutDecisionMaker(name="甲", role="决策人", evidence_seqs=[1])])
    fake = _pred(dms=[OutDecisionMaker(name="乙", role="决策人", evidence_seqs=[1])])
    segments = {1: "甲：这块我来拍板", 2: "x", 3: "y"}
    assert metrics.score_hallucination([(gold, real, segments)]).unsupported == 0
    assert metrics.score_hallucination([(gold, fake, segments)]).unsupported == 1


# --------------------------------------------------------------------------- #
# gate
# --------------------------------------------------------------------------- #
def test_threshold_ops_respect_direction() -> None:
    """``>=`` and ``<=`` are not interchangeable."""
    ge = Threshold("a", "a", ">=", 0.9, "a")
    le = Threshold("b", "b", "<=", 0.05, "b")
    verdict = evaluate_thresholds({"a": 0.9, "b": 0.05}, (ge, le))
    assert verdict.passed is True, "边界值必须算通过（>= / <= 取等号）"
    verdict = evaluate_thresholds({"a": 0.8999, "b": 0.0501}, (ge, le))
    assert verdict.passed is False
    assert verdict.exit_code() == EXIT_THRESHOLD_MISSED


def test_contracted_thresholds_are_the_task_numbers() -> None:
    """The bound values are exactly the ones the task description fixes."""
    values = {t.name: (t.op, t.bound) for t in THRESHOLDS}
    assert values["schema_pass_rate"] == (">=", 0.98)
    assert values["needs_recall"] == (">=", 0.85)
    assert values["hallucination_rate"] == ("<=", 0.05)


# --------------------------------------------------------------------------- #
# amount guard
# --------------------------------------------------------------------------- #
def test_amount_guard_normalises_wan_and_yuan() -> None:
    """万元 and 元 are distinguished, and everything is stored as integer 分."""
    from app.modules.sai.extractors.amount_guard import DEFAULT_HARD_BOUND_CENTS, extract_amounts
    from app.modules.sai.eval.schema import Segment

    hits = extract_amounts([Segment(seq=1, speaker="客户", text="预算 8.5万元，押金 3000 元")])
    assert [(h.raw, h.amount_cents) for h in hits] == [("8.5万元", 8_500_000), ("3000 元", 300_000)]
    assert all(isinstance(h.amount_cents, int) for h in hits)
    # A bare "万元" with no number is not a mention.
    assert extract_amounts([Segment(seq=1, speaker="客户", text="按万元计")]) == []
    assert DEFAULT_HARD_BOUND_CENTS > 0


def test_amount_guard_intercepts_above_the_bound() -> None:
    """A mention above the hard bound is flagged; a normal one is not."""
    from app.modules.sai.extractors.amount_guard import extract_amounts
    from app.modules.sai.eval.schema import Segment

    normal = extract_amounts([Segment(seq=1, speaker="客户", text="预算 41万元")])
    huge = extract_amounts([Segment(seq=2, speaker="客户", text="说的是一千五百万 1500.0万元")])
    assert normal[0].intercepted is False
    assert huge[0].intercepted is True
    assert huge[0].hard_bound_violation is True


def test_amount_schema_rejects_float_cents() -> None:
    """``amount_cents`` is a strict int: a float (a 万元 value) is a schema error."""
    import pytest as _pytest
    from pydantic import ValidationError

    with _pytest.raises(ValidationError):
        OutAmount(
            raw="1500.0万元",
            amount_cents=15000.0,  # type: ignore[arg-type]
            unit="万元",
            redacted="约 1500.0 万元",
            intercepted=True,
            hard_bound_violation=True,
            evidence_seqs=[1],
        )
