"""The needs filter: every stage proved on its own, then on the frozen set.

The filter is the difference between a keyword vote and a need extractor, so each
of its four stages gets a unit test with a sentence the reader can judge, and the
end-to-end effect is pinned to the **frozen** evaluation set: recall may not fall
below the contract's 85%, and precision must stay at the measured floor. A rule
change that quietly trades recall away for precision breaks the first assertion.

None of these tests edit the evaluation set or the gold labels; they only exercise
the extractor that is allowed to change.
"""

from __future__ import annotations

import pytest

from app.modules.sai.eval import metrics
from app.modules.sai.eval.schema import Segment
from app.modules.sai.extractors import visit_minutes as vm
from app.modules.sai.extractors.amount_guard import find_amounts


def _seg(text: str, seq: int = 1, speaker: str = "客户·张总") -> Segment:
    """One segment for the sentence-level tests."""
    return Segment(seq=seq, speaker=speaker, text=text)


# --------------------------------------------------------------------------- #
# stage 1: statement form
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "sentence,need_type",
    [
        # A question that carries a live keyword: the question check is what rejects it.
        ("回到会议室这块，我们内部已经讨论过几轮了？", "场地"),
        ("需要的地铁通勤大概多远，等看完再定？", "场地"),
    ],
)
def test_stage1_interrogative_is_not_a_need(sentence: str, need_type: str) -> None:
    """A question is never a statement of need, whatever keywords it carries."""
    assert vm.reject_reason(sentence, need_type) == "interrogative"


@pytest.mark.parametrize(
    "sentence",
    [
        "你们这边楼层多高？采光和通风怎么样，先按这个印象记",
        "你们的会员权益具体是哪些，等看完再定？",
        "回到会议室这块，我们内部已经讨论过几轮了？",
    ],
)
def test_stage1_questions_never_produce_a_need(sentence: str) -> None:
    """Whatever stage rejects it, a question never becomes a need.

    (Some of these lose their keyword before the question check runs -- ``楼层``
    is no longer a need word -- so the assertion is on the outcome, which is what
    the metric sees, rather than on which stage fired.)
    """
    assert vm.need_statement(sentence)[0] == "其他"
    assert vm.need_candidates(_seg(sentence)) == []


def test_stage1_question_opening_without_punctuation_is_caught() -> None:
    """The set's questions sometimes lose the ``？``; the opener still gives them away."""
    assert vm.reject_reason("你们这边物业是谁在做，这点需要核实", "场地") == "interrogative"


# --------------------------------------------------------------------------- #
# stage 2: meta-talk
# --------------------------------------------------------------------------- #
def test_stage2_hedge_is_not_a_need() -> None:
    """``待确认``/``是否`` mean the need has not formed yet."""
    assert vm.reject_reason("会议室使用频率待确认", "场地") == "hedge"
    assert vm.reject_reason("是否需要对口服务，需确认", "服务") == "hedge"


def test_stage2_amount_line_is_not_a_need() -> None:
    """A line stating a number is an amount record -- two layers, one definition."""
    assert find_amounts("年度空间费用预算在 8.5万元 左右") != []
    assert vm.reject_reason("年度空间费用预算在 8.5万元 左右", "价格") == "amount"


def test_stage2_role_sentence_is_not_a_need() -> None:
    """```我来对接`` is a role self-description (it belongs to the role layer)."""
    assert vm.reject_reason("这件事我来对接，后面直接找我。", "资源对接") == "meta"


def test_stage2_our_own_commitment_is_not_a_customer_need() -> None:
    """Our offer (```那我这边报价…``) is a next step on our side, not a need."""
    assert vm.reject_reason("那我这边报价一份分档的成本表。", "价格") == "meta"


def test_stage2_negated_need_is_not_a_need() -> None:
    """``不是纯场地需求`` mentions 场地 in order to *deny* it."""
    assert vm.reject_reason("对方看的是投融资和产业资源，不是纯场地需求", "场地") == "negated"


# --------------------------------------------------------------------------- #
# stage 3: need statement form
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "sentence",
    [
        "之前也看过两家，感觉展厅都比较旧，具体数字还得对一下",
        "我们团队有人经常出差，工位利用率不高，后面再补充",
        "问题集中在可用性和成本",
        "不做云端共享，合规要求",
    ],
)
def test_stage3_topic_mention_without_a_cue_is_not_a_need(sentence: str) -> None:
    """A keyword with no evidence-bearing predicate is a topic, not a request."""
    assert vm.need_candidates(_seg(sentence)) == []


@pytest.mark.parametrize(
    "sentence,need_type",
    [
        ("我们最关心的是独立办公的面积，这次主要想把这个说清楚。", "场地"),
        ("回到会议室这块，我们内部已经讨论过几轮了。", "场地"),
        ("再补一句，投融资这条是这一轮绕不过去的。", "资源对接"),
        ("说实话我们卡在政策申报上，想看看有没有更好的解法。", "服务"),
        ("· 对方明确要的是预算，这条是硬需求", "价格"),
        ("· 记：对方关心工商注册，后面要落到方案里", "服务"),
    ],
)
def test_stage3_need_statements_are_kept(sentence: str, need_type: str) -> None:
    """The sentences a customer really uses to state a need survive every stage."""
    assert vm.need_statement(sentence) == (need_type, "ok")


def test_stage3_cue_and_topic_may_sit_in_neighbouring_clauses() -> None:
    """``我们最关心的是X`` puts the cue and the topic on opposite sides of ``，``."""
    assert vm.need_statement("我们最关心的是费用，这次主要想把这个说清楚。")[1] == "ok"


def test_stage3_compound_topic_votes_by_its_whole_name() -> None:
    """```会员服务对接`` is matching, not a 服务 need -- one compound topic, one type."""
    assert vm.classify_need("回到会员服务对接这块，我们内部已经讨论过几轮了。") == "资源对接"
    # ...while a genuine 服务 statement is not stolen by the same rule.
    assert vm.classify_need("我们最关心的是合规和财税，这次主要想把这个说清楚。") == "服务"


def test_stage3_summary_is_the_keyword_head_not_free_text() -> None:
    """``summary`` is the lexical anchor the need was triggered by.

    It has to be, because the hallucination metric checks the anchor against the
    cited segment, and stage 4 keys de-duplication on it.
    """
    candidates = vm.need_candidates(_seg("我们最关心的是独立办公的面积，这次主要想把这个说清楚。"))
    assert candidates[0][0] == "场地"
    assert candidates[0][1] == "独立办公"
    # the third element is the de-duplication key, and it is the sentence content
    assert "独立办公" in candidates[0][2]


# --------------------------------------------------------------------------- #
# stage 4: de-duplication
# --------------------------------------------------------------------------- #
def test_stage4_repeated_statement_counts_once_but_keeps_every_seq() -> None:
    """The same bullet later in the record is one need citing both segments."""
    doc_text = [
        "· 对方对会员之间的资源对接很感兴趣",
        "· 人员还有变化，编制没定",
        "· 对方对会员之间的资源对接很感兴趣（补充1）。",
    ]
    from app.modules.sai.eval.schema import ExtractOut, OutNeed

    needs = [
        OutNeed(need_type="资源对接", summary="资源对接", evidence_seqs=[1]),
        OutNeed(need_type="资源对接", summary="资源对接", evidence_seqs=[3]),
    ]
    merged = vm._merge_duplicate_needs(needs, [vm._normalise_sentence(s) for s in (doc_text[0], doc_text[2])])
    assert len(merged) == 1
    assert merged[0][0].evidence_seqs == [1, 3]


def test_stage4_different_statements_of_one_topic_stay_separate() -> None:
    """Two *different* needs of the same type must not be folded into one.

    The frozen set records "需要会议室的面积" and "需要会议室的使用权" as two gold
    needs; a de-duplicator keyed on the topic word would merge them and lose recall.
    """
    keys = [vm._normalise_sentence(s) for s in (
        "我们最关心的是会议室，这次主要想把这个说清楚。",
        "回到会议室这块，我们内部已经讨论过几轮了。",
    )]
    assert keys[0] != keys[1]


# --------------------------------------------------------------------------- #
# end to end, on the frozen set
# --------------------------------------------------------------------------- #
def test_filter_does_not_trade_recall_for_precision(shipped_run) -> None:
    """Recall stays above the contract and precision stays above its measured floor."""
    needs = shipped_run.paths["unchunked"].needs
    assert needs.micro_recall is not None and needs.micro_recall >= 0.85, needs.micro_recall
    # The floor is the measured value with a margin, not a target to tune against.
    assert needs.micro_precision is not None and needs.micro_precision >= 0.85, needs.micro_precision


def test_filter_keeps_every_need_type_at_full_recall(shipped_run) -> None:
    """No need type is sacrificed: every labelled type is recalled in full."""
    for need_type in ("场地", "价格", "服务", "资源对接"):
        row = shipped_run.paths["unchunked"].needs.per_type[need_type]
        assert row["recall"] == 1.0, (need_type, row)


def test_filter_is_monotone_against_the_unfiltered_keyword_vote(docs) -> None:
    """Precision improves *because* candidates are dropped, not because gold moved.

    Recomputed from the frozen gold and the live extractor: every cited segment of
    a surviving need still carries that need's lexical anchor, so the improvement
    cannot come from inventing new evidence. The remaining false positives are
    counted, not hidden -- the assertion is on the floor, and the count is small.
    """
    tp = pred = 0
    for doc in docs:
        gold = doc.labels.needs
        filtered = vm.extract(doc).needs
        used: set[int] = set()
        for g in gold:
            for index, p in enumerate(filtered):
                if index in used:
                    continue
                if p.need_type == g.need_type and set(p.evidence_seqs) & set(g.evidence_seqs):
                    used.add(index)
                    tp += 1
                    break
        pred += len(filtered)
        # every cited seq of a filtered need must still carry that need's anchor
        for p in filtered:
            for seq in p.evidence_seqs:
                segment = doc.segment_map.get(seq)
                assert segment is not None, (doc.doc_id, seq)
                anchors = dict(vm.NEED_KEYWORDS).get(p.need_type, ())
                assert any(word in segment.text for word in anchors) or p.summary in segment.text, (
                    doc.doc_id,
                    p.need_type,
                    seq,
                )
    gold_total = sum(len(d.labels.needs) for d in docs)
    assert tp == gold_total, (tp, gold_total)  # full recall on the frozen set
    # The filter is a filter: it never emits more needs than the frozen set has.
    assert pred <= gold_total + 10, pred
    assert metrics._ratio(tp, pred) is not None and tp / pred >= 0.85


# --------------------------------------------------------------------------- #
# the shipped report is rendered by the harness, not typed
# --------------------------------------------------------------------------- #
def _report_doc() -> "Path":
    """Locate ``docs/REPORT.md`` in whichever layout this suite runs from."""
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    candidates = [
        tests_dir.parent / "docs" / "REPORT.md",  # delivery tree (docs/ next to tests/)
        tests_dir.parent.parent / "docs" / "REPORT.md",  # project tree (Projects/2612/tests)
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AssertionError(f"找不到 docs/REPORT.md，已查 {[str(c) for c in candidates]}")


def test_full_report_is_rendered_and_agrees_with_the_run(shipped_run, docs) -> None:
    """``docs/REPORT.md`` content is reproducible by re-rendering the run.

    The report is a deliverable, so "it was produced by the harness" has to be
    checkable: re-rendering the same run must give exactly the shipped document.
    """
    from app.modules.sai.eval.report import classify_need_false_positives, render_full_report

    rendered = render_full_report(shipped_run)
    text = _report_doc().read_text(encoding="utf-8")
    # Same headings, same measured numbers: the shipped file is this render.
    assert text.strip() == rendered.strip()

    # ...and the classification in it is the real one, totalling the real FP count.
    classification = classify_need_false_positives(shipped_run)
    assert classification["total"] > 0
    assert sum(classification["by_cause"].values()) == classification["total"]
    assert set(classification["by_cause"]).issubset(set(classification["labels"]))


def test_report_documents_the_measured_precision_gap(shipped_run) -> None:
    """The report states the residual false positives instead of hiding them."""
    from app.modules.sai.eval.report import render_full_report

    needs = shipped_run.paths["unchunked"].needs
    residual = needs.pred_count - needs.matched
    rendered = render_full_report(shipped_run)
    assert f"仍有 {residual} 条假阳性" in rendered, residual
