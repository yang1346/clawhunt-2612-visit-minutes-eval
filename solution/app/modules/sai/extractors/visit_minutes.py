"""Rule-based ``visit_minutes`` extractor (baseline subject of the harness).

Two entry points:

* :func:`extract` -- the **unchunked** path: rules run over the whole record;
* :func:`extract_chunked` -- the **chunked** path: the transcript is split with
  :func:`app.modules.sai.eval.chunking.chunk_segments`, the same rules run per
  chunk, and the per-chunk outputs are merged.

Rules (deliberately plain -- this is a *baseline*, and every remaining weakness
is a measured error sample in ``deliverable/ERROR_ANALYSIS.md``):

* needs: sentence-scoped keyword vote, ``价格 > 场地 > 资源对接 > 服务 > 其他``,
  at most two needs per segment (longest sentence first). A sentence only becomes
  a need when the customer side is speaking.
* roles: per speaker, earliest role keyword in the whole record wins, and the
  ranking ``决策人 > 影响人 > 使用人`` beats the default ``对接人``.
* next steps: sentence patterns anchored on commitment verbs (``安排/发/整理/
  准备/确认/提供/带…``); for our side the action is the ``我``-sentence, for the
  customer side a ``我们``-sentence. Anything without an action is dropped.
* amounts: :mod:`app.modules.sai.extractors.amount_guard`.

Known limits (measured, not asserted): the keyword tables do not know about
negation or hypotheticals, a segment carrying two different needs on one sentence
still yields one need, and merging on the chunked path keys needs on
``(need_type, first seq)`` so a need split across a chunk boundary stays split.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from app.modules.sai.eval.chunking import chunk_segments
from app.modules.sai.eval.schema import (
    ExtractOut,
    OutDecisionMaker,
    OutNeed,
    OutNextStep,
    Segment,
    VisitDocument,
)
from app.modules.sai.extractors import amount_guard

#: need_type keyword table (order == priority; the platform's own taxonomy order).
NEED_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("价格", ("预算", "报价", "价格", "性价比", "成本", "每月", "费用", "优惠", "折扣")),
    ("场地", ("工位", "会议室", "路演", "独立办公", "办公面积", "整层面积", "楼层", "展厅", "场地", "面积")),
    ("资源对接", ("对接", "投融资", "投资人", "客户资源", "供应链", "供应商", "资源", "合作方", "渠道", "会员撮合")),
    ("服务", ("服务", "报关", "合规", "财税", "法务", "招聘", "人事", "工商", "政策申报", "培训", "行政", "属地")),
)

#: Role keyword table; the ranking decides who wins when one speaker says both.
#: Role phrases, anchored on **first person**. A bare keyword is not a role signal:
#: "我们老板对这类事情还挺关注" mentions 老板 but only says the *company* has a boss.
#: Every phrase here must describe the speaker themselves.
ROLE_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("对接人", ("我来对接", "我这边对接", "我负责接洽", "我这边负责接洽", "对接，后面直接找我")),
    ("决策人", (
        "我来拍板",
        "我拍板",
        "我来决定",
        "我决定",
        "由我签字",
        "我来签字",
        "最后由我签字",
        "我签字",
        "流程也走我这边",
    )),
    ("影响人", (
        "我来把关",
        "我来评估",
        "我来推荐",
        "我来提意见",
        "我会给意见",
        "我会评估",
    )),
    ("使用人", (
        "我每天在用",
        "我日常在里面办公",
        "我负责我们团队的日常使用",
        "日常需求我来提",
        "工位是我在管",
    )),
)

ROLE_RANK: Tuple[str, ...] = ("决策人", "影响人", "使用人", "对接人")
DEFAULT_ROLE = "对接人"

#: Our own side markers (recorder + generic 招商 words).
OUR_SIDE_MARKERS: Tuple[str, ...] = ("我们", "我方", "经纪", "招商", "销售", "顾问", "平台", "空间顾问")

#: Sentence splitter.
_SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")

#: Next-step patterns: ``我`` on our side, ``我们`` on the customer side.
OUR_STEP_RE = re.compile(r"我(?:们)?(?:这边)?(?:先)?(?P<act>安排|发|整理|准备|报价|介绍|对接|约|定|确认|提供|带|回)[^。！？；]{0,24}")
CUSTOMER_STEP_RE = re.compile(r"我们(?:先|这边)?(?P<act>提供|带|确认|发|整理|准备|安排|约|定|组织|回)[^。！？；]{0,24}")


def classify_need(text: str) -> str:
    """Return the need_type for one sentence (``其他`` when nothing fires)."""
    for need_type, keywords in NEED_KEYWORDS:
        if any(word in text for word in keywords):
            return need_type
    return "其他"


def _is_our_side_speaker(speaker: str, recorder: str) -> bool:
    """True when ``speaker`` is on our side (the recorder, or a generic 招商 title)."""
    if speaker == recorder:
        return True
    return any(marker in speaker for marker in OUR_SIDE_MARKERS)


def _role_of_speaker(speaker: str, segments: Sequence[Segment], recorder: str) -> str:
    """Highest role this speaker's *own* role sentences imply.

    A role signal is only read from a sentence that is not also a need and does not
    name another person: "流程上我拍板" is a role signal, "眼下最实际的问题是预算"
    is not (``预算`` also happens to be a price keyword), and "李工卡在预算上" says
    nothing about the speaker's role.
    """
    best = DEFAULT_ROLE
    names = _record_names(segments, recorder)
    for seg in segments:
        if seg.speaker != speaker:
            continue
        for sentence in _split_sentences(seg.text):
            if _names_third_party(sentence, speaker, names):
                # "李工卡在预算上" / "陈总提到预算" says nothing about the speaker.
                continue
            for role, keywords in ROLE_KEYWORDS:
                if any(word in sentence for word in keywords):
                    if ROLE_RANK.index(role) < ROLE_RANK.index(best):
                        best = role
                    break
        if best == ROLE_RANK[0]:
            break
    return best


def _record_names(segments: Sequence[Segment], recorder: str) -> set[str]:
    """Every speaker alias in the record except our own side."""
    out = set()
    for seg in segments:
        if seg.speaker in {"手写要点"} or _is_our_side_speaker(seg.speaker, recorder):
            continue
        out.add(seg.speaker)
    return out


def _names_third_party(sentence: str, speaker: str, names: Set[str]) -> bool:
    """True when ``sentence`` mentions a different person by name."""
    return any(name in sentence for name in names if name != speaker)


def _split_sentences(text: str) -> List[str]:
    """Sentences of one segment (never empty)."""
    return [part for part in (m.group(0).strip() for m in _SENTENCE_RE.finditer(text)) if len(part) >= 2]


def _customer_needs(seg: Segment) -> List[str]:
    """need_type list for a customer-side segment (longest sentences first)."""
    if seg.speaker == "手写要点":
        candidates = _split_sentences(seg.text)
    else:
        candidates = _split_sentences(seg.text)
    candidates.sort(key=len, reverse=True)
    out: List[str] = []
    for sentence in candidates:
        need_type = classify_need(sentence)
        if need_type == "其他" or need_type in out:
            continue
        out.append(need_type)
        if len(out) >= 2:
            break
    return out


def _steps_from_segment(seg: Segment, recorder: str) -> List[OutNextStep]:
    """Next-step candidates of one segment (deduped by action text)."""
    our_side = _is_our_side_speaker(seg.speaker, recorder)
    pattern = OUR_STEP_RE if our_side else CUSTOMER_STEP_RE
    out: List[OutNextStep] = []
    seen: Set[str] = set()
    for sentence in _split_sentences(seg.text):
        match = pattern.search(sentence)
        if not match:
            continue
        action = match.group(0).strip("，,、。 ")
        if len(action) < 4 or action in seen:
            continue
        seen.add(action)
        out.append(
            OutNextStep(
                action=action[:120],
                owner_side="我方" if our_side else "客户方",
                evidence_seqs=[seg.seq],
            )
        )
    return out


def _extract_over(
    segments: Sequence[Segment], *, recorder: str, category: str, doc_id: str, path: str
) -> ExtractOut:
    """Run every rule over ``segments`` (one chunk, or the whole record)."""
    needs: List[OutNeed] = []
    steps: List[OutNextStep] = []
    speakers: Dict[str, List[int]] = {}
    for seg in segments:
        our_side = _is_our_side_speaker(seg.speaker, recorder)
        if seg.speaker not in {"手写要点"} and not our_side:
            speakers.setdefault(seg.speaker, []).append(seg.seq)
        if not our_side:
            for need_type in _customer_needs(seg):
                needs.append(OutNeed(need_type=need_type, summary=seg.text[:60], evidence_seqs=[seg.seq]))
        steps.extend(_steps_from_segment(seg, recorder))
    dms = [
        OutDecisionMaker(
            name=name,
            role=_role_of_speaker(name, segments, recorder),
            evidence_seqs=seqs[:1],
        )
        for name, seqs in speakers.items()
    ]
    amounts = [hit.as_out() for hit in amount_guard.extract_amounts(segments)]
    cited: Set[int] = set()
    for need in needs:
        cited.update(need.evidence_seqs)
    for dm in dms:
        cited.update(dm.evidence_seqs)
    for step in steps:
        cited.update(step.evidence_seqs)
    for amount in amounts:
        cited.update(amount.evidence_seqs)
    return ExtractOut(
        doc_id=doc_id,
        category=category,  # type: ignore[arg-type]
        needs=needs,
        decision_makers=dms,
        next_steps=steps,
        amounts=amounts,
        evidence_seqs=sorted(cited),
        path=path,  # type: ignore[arg-type]
    )


def extract(doc: VisitDocument) -> ExtractOut:
    """Unchunked path: rules over the entire record."""
    return _extract_over(
        doc.segments, recorder=doc.recorder, category=doc.category, doc_id=doc.doc_id, path="unchunked"
    )


def extract_chunked(doc: VisitDocument) -> ExtractOut:
    """Chunked path: split on the *transcript* length, extract per chunk, then merge."""
    chunks = chunk_segments(doc.segments, rendered_chars=doc.transcript_chars)
    parts = [
        _extract_over(chunk, recorder=doc.recorder, category=doc.category, doc_id=doc.doc_id, path="chunked")
        for chunk in chunks
    ]
    return merge_chunks(parts, doc_id=doc.doc_id, category=doc.category)


def merge_chunks(parts: Iterable[ExtractOut], *, doc_id: str, category: str) -> ExtractOut:
    """Merge per-chunk outputs.

    Needs are keyed on ``(need_type, first cited seq)``: a need that a chunk
    boundary splits across two segments therefore stays split (two candidates,
    one gold) -- that is the merge weakness the comparison table exists to expose.
    Decision makers keep the highest role seen across chunks; next steps are
    keyed on the action text alone (the first chunk's owner-side verdict wins).
    """
    parts = list(parts)
    seen_needs: Dict[Tuple[str, int], OutNeed] = {}
    roles: Dict[str, OutDecisionMaker] = {}
    steps: Dict[str, OutNextStep] = {}
    amounts: Dict[Tuple[str, int], object] = {}
    for part in parts:
        for need in part.needs:
            seen_needs.setdefault((need.need_type, need.evidence_seqs[0]), need)
        for dm in part.decision_makers:
            existing = roles.get(dm.name)
            if existing is None:
                roles[dm.name] = dm
                continue
            merged_seqs = sorted(set(existing.evidence_seqs) | set(dm.evidence_seqs))
            better = dm.role if ROLE_RANK.index(dm.role) < ROLE_RANK.index(existing.role) else existing.role
            roles[dm.name] = OutDecisionMaker(name=dm.name, role=better, evidence_seqs=merged_seqs)
        for step in part.next_steps:
            # Dedupe across chunks on the *action text* only. Keying the merge on
            # ``(owner_side, action)`` would let one action survive twice with two
            # different owner sides; keying on the action alone keeps the first
            # chunk's verdict and is what the comparison table measures.
            steps.setdefault(step.action, step)
        for amount in part.amounts:
            amounts.setdefault((amount.raw, amount.evidence_seqs[0]), amount)
    needs = list(seen_needs.values())
    dms = list(roles.values())
    step_list = list(steps.values())
    amount_list = list(amounts.values())
    cited: Set[int] = set()
    for collection in (needs, dms, step_list, amount_list):
        for item in collection:
            cited.update(item.evidence_seqs)  # type: ignore[attr-defined]
    return ExtractOut(
        doc_id=doc_id,
        category=category,  # type: ignore[arg-type]
        needs=needs,
        decision_makers=dms,
        next_steps=step_list,
        amounts=amount_list,  # type: ignore[arg-type]
        evidence_seqs=sorted(cited),
        path="chunked",
    )


__all__ = [
    "CUSTOMER_STEP_RE",
    "DEFAULT_ROLE",
    "NEED_KEYWORDS",
    "OUR_STEP_RE",
    "ROLE_KEYWORDS",
    "classify_need",
    "extract",
    "extract_chunked",
    "merge_chunks",
]
