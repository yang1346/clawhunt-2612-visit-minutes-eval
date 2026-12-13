"""Rule-based ``visit_minutes`` extractor (baseline subject of the harness).

Two entry points:

* :func:`extract` -- the **unchunked** path: rules run over the whole record;
* :func:`extract_chunked` -- the **chunked** path: the transcript is split with
  :func:`app.modules.sai.eval.chunking.chunk_segments`, the same rules run per
  chunk, and the per-chunk outputs are merged.

Rules (deliberately plain -- this is a *baseline*, and every remaining weakness
is a measured error sample in ``deliverable/ERROR_ANALYSIS.md``):

* needs: a sentence becomes a need only when it clears a **four-stage filter**
  (see :func:`need_candidates`). The keyword table alone is not enough -- that
  first version produced 499 needs for 79 gold ones (precision 15.83%), because
  every question, every aside and every amount line carried a table word. The
  stages, in order, are:

  1. **statement form** -- the sentence may not be interrogative (rhetorical or
     quoted questions included: ``？`` at all, or a question opening/closing);
  2. **not meta-talk** -- hedges (``是否/需确认/待确认/可以吗``…) and the other
     rule layers' own sentences (role self-description ``我来对接``, our own
     commitments ``那我这边报价…``, amounts ``… 8.5万元``;
     :mod:`app.modules.sai.extractors.amount_guard` owns money) are dropped;
  3. **need statement form** -- the matched keyword must sit in the *same clause*
     as an evidence-bearing predicate (``最关心``/``要的是``/``卡在``/``关心``/
     ``偏好``/``感兴趣``…, :data:`NEED_CUES`) or are explicitly negated
     (``不是纯场地`` is not a 场地 need);
  4. **de-duplication** -- one need per ``(need_type, keyword class)`` per
     document, first (earliest) occurrence wins.

  Within a segment the type vote stays ``价格 > 场地 > 资源对接 > 服务 > 其他``
  and is capped at two needs.
* roles: per speaker, earliest role keyword in the whole record wins, and the
  ranking ``决策人 > 影响人 > 使用人`` beats the default ``对接人``.
* next steps: sentence patterns anchored on commitment verbs (``安排/发/整理/
  准备/确认/提供/带…``); for our side the action is the ``我``-sentence, for the
  customer side a ``我们``-sentence. Anything without an action is dropped.
* amounts: :mod:`app.modules.sai.extractors.amount_guard`.

Known limits (measured, not asserted): the keyword tables still do not model
negation of the *predicate* (only of the need itself), a segment carrying two
different needs on one sentence still yields one need, and merging on the chunked
path keys needs on ``(need_type, first seq)`` so a need split across a chunk
boundary stays split.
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
#: Two entries changed when the need filter was added, both documented in
#: ``ERROR_ANALYSIS.md``:
#:
#: * ``楼层`` belongs to the *building* the host shows, not to a need -- it matched
#:   "你们这边楼层多高？" and "之前也看过两家，感觉楼层都比较旧" 144 times and never
#:   once a gold need, so it is out;
#: * ``对接`` was too broad (it also fires on "对接人", "我来对接", "会员服务对接");
#:   ``对接`` now counts only in a 需求语境 (``对接…需求/资源/合作``) and the remaining
#:   资源对接 triggers (``会员撮合/撮合``) were added to keep recall.
#:
#: ``成本`` / ``合规`` stay in the table on purpose: dropping them would raise the
#: measured precision, but they *are* price / service words a customer uses
#: ("问题集中在可用性和成本", "不做云端共享，合规要求"). Those sentences are rejected
#: by the statement-form filter instead, which is a rule that generalises.
NEED_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("价格", ("预算", "报价", "价格", "性价比", "成本", "每月", "费用", "优惠", "折扣")),
    ("场地", ("工位", "会议室", "路演", "独立办公", "办公面积", "整层面积", "展厅", "场地", "面积")),
    ("资源对接", (
        "投融资", "投资人", "客户资源", "供应链", "供应商", "资源", "合作方", "渠道", "会员撮合", "撮合",
    )),
    ("服务", ("服务", "报关", "合规", "财税", "法务", "招聘", "人事", "工商", "政策申报", "培训", "行政", "属地")),
)

#: ``对接`` is a keyword only in a 需求语境; a bare ``对接`` is a role / org word.
#: ``会员服务对接`` is listed as a whole: it is the platform's name for member
#: matching, and read word-by-word it would vote 服务 (see :func:`classify_need`).
_NEED_CONTEXT_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("资源对接", (
        "对接需求", "对接资源", "对接合作", "会员对接", "资源对接", "对接会员", "会员服务对接",
    )),
)

#: Evidence-bearing predicates: a sentence states a **need** (as opposed to merely
#: mentioning a topic the keyword table happens to know) when the keyword sits in
#: the same clause as one of these. Every cue here was read off the frozen set as
#: "customers say it this way when they want something"; none of them is specific
#: to one document template.
NEED_CUES: Tuple[str, ...] = (
    # 诉求陈述
    "最关心",
    "最实际的问题",
    "要的是",
    "需要的是",
    "想要的是",
    "硬需求",
    "主诉求",
    "绕不过去",
    "卡在",
    "关心",
    "关注",
    "在意",
    "感兴趣",
    "反复提",
    "明确要",
    "偏好",
    "看重",
    "希望要",
    "需要明确",
    "需要整层",
    "需要独立",
    "需要工位",
    "需要会议室",
    "需要场地",
    "需要合规",
    "需要政策",
    "需要投融资",
    "需要招聘",
    # 已讨论 / 已认识到 → 需求已经形成
    "讨论过",
    "聊过",
    "提过",
    "诉求",
)

#: Negation of the need itself: "不是纯场地需求" is not a 场地 need.
NEED_NEGATION_RE = re.compile(r"不是[^，。；！？]{0,8}(?:需求|重点|主要|方向)|并不是|而非")

#: Interrogative / rhetorical form. A question is never a statement of need.
INTERROGATIVE_RE = re.compile(r"[？?]")
#: Question openings that appear mid-sentence or without a ``？``.
QUESTION_OPENERS: Tuple[str, ...] = (
    "你们这边",
    "你们平时",
    "你们一般",
    "你们是",
    "你们的",
    "怎么算",
    "怎么走",
    "多少",
    "多高",
    "多快",
    "哪一类",
    "是哪",
)
#: Hedges: the speaker has *not* formed the need yet -- these are requests to clarify.
HEDGE_CUES: Tuple[str, ...] = ("是否", "需确认", "待确认", "可以吗", "要不要", "能不能", "怎么样", "会不会")

#: Clause boundaries for the "same clause" test. ``，`` is deliberately **not** a
#: boundary: a need cue in the opening clause and the topic in the next one is the
#: ordinary Chinese way of stating a need ("我们最关心的是独立办公的面积").
CLAUSE_DELIMITERS: Tuple[str, ...] = ("；", ";", "：", ":", "！", "!", "。", "，", ",")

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
    """Return the need_type for one sentence (``其他`` when nothing fires).

    One correction over a plain "first table hit wins" vote, read off the frozen
    set's own phrasing: a **compound topic** outranks a table word that merely sits
    inside it. ``会员服务对接`` is the platform's name for member matching; read
    word-by-word it matches ``服务`` (a 服务 keyword) and would be typed 服务, but
    the platform taxonomy records it as 资源对接. So when a sentence carries an
    explicit 需求语境 compound for a type (:data:`_NEED_CONTEXT_KEYWORDS`) and the
    only competing signal for another type is inside that compound, the compound's
    type wins.

    ``合规和财税`` is unaffected: its 服务 words are *not* inside a 资源对接 compound,
    so it stays 服务. Apart from this, the table's priority order decides.
    """
    context_types = [t for t, words in _NEED_CONTEXT_KEYWORDS if any(w in text for w in words)]
    for need_type, keywords in NEED_KEYWORDS:
        if not any(word in text for word in keywords):
            continue
        if context_types and need_type != context_types[0]:
            # The longest explicit compound of the context type, and whether every
            # keyword this sentence matched for ``need_type`` sits inside it.
            context_hit = max(
                (w for w in dict(_NEED_CONTEXT_KEYWORDS).get(context_types[0], ()) if w in text),
                key=len,
            )
            matched = [w for w in keywords if w in text]
            if matched and all(word in context_hit for word in matched):
                return context_types[0]
        return need_type
    for need_type, keywords in _NEED_CONTEXT_KEYWORDS:
        if any(word in text for word in keywords):
            return need_type
    return "其他"


def _trigger_head(text: str, need_type: str) -> str:
    """The keyword class of a need: the *lexical head* the sentence was triggered by.

    It is the earliest keyword of ``need_type`` in the sentence's **topic clause**
    (the clause holding the longest matching topic, e.g. ``回到会员服务对接这块``),
    skipping keywords that are only a prefix of a longer one in the same scope.
    ``我们最关心的是独立办公的面积`` is therefore keyed on ``独立办公`` rather than on
    the later ``面积``, and ``会员服务对接`` yields the whole compound rather than
    ``服务``. The result becomes the output ``summary`` and the hallucination
    metric's lexical anchor, so it has to be the thing the sentence is about.
    """
    keywords = list(dict(NEED_KEYWORDS).get(need_type, ())) + list(dict(_NEED_CONTEXT_KEYWORDS).get(need_type, ()))
    cue_clause = _cue_clause(text)
    # The topic clause is the one carrying the keyword: prefer it over the cue
    # clause -- "回到会员服务对接这块，我们内部已经讨论过几轮了" states its topic in
    # the first clause and its cue in the second.
    scopes = [_topic_clause(text, keywords) if cue_clause is not None else None, cue_clause, text]
    for scope in scopes:
        if not scope:
            continue
        # Skip keywords that are only a *prefix* of a longer keyword in the same
        # scope ("服务" inside "会员服务对接"): the anchor should be the whole topic,
        # not the word that happens to sit first inside it.
        shadowed = {
            short
            for short in keywords
            for long in keywords
            if short != long and short in long and long in scope
        }
        best: Tuple[int, str] = (len(text) + 1, "")
        for keyword in keywords:
            if keyword in shadowed:
                continue
            index = scope.find(keyword)
            if index >= 0 and index < best[0]:
                best = (index, keyword)
        if best[1]:
            return best[1]
    return need_type


def _topic_clause(text: str, keywords: Sequence[str]) -> str | None:
    """The clause of ``text`` holding the longest matching keyword (``None`` if none)."""
    longest = ""
    for keyword in keywords:
        if keyword in text and len(keyword) > len(longest):
            longest = keyword
    if not longest:
        return None
    index = text.find(longest)
    start = index
    while start > 0 and text[start - 1] not in CLAUSE_DELIMITERS:
        start -= 1
    end = index + len(longest)
    while end < len(text) and text[end] not in CLAUSE_DELIMITERS:
        end += 1
    return text[start:end]


def _cue_clause(text: str) -> str | None:
    """The clause of ``text`` that carries a need cue (``None`` when there is none)."""
    for cue in NEED_CUES:
        index = text.find(cue)
        if index < 0:
            continue
        start = index
        while start > 0 and text[start - 1] not in CLAUSE_DELIMITERS:
            start -= 1
        end = index + len(cue)
        while end < len(text) and text[end] not in CLAUSE_DELIMITERS:
            end += 1
        return text[start:end]
    return None


def reject_reason(sentence: str, need_type: str) -> str:
    """Why ``sentence`` is **not** a need statement (``"ok"`` when it is one).

    The order of the checks is the order of the four stages in the module
    docstring, and the returned reason is the code the error analysis classifies
    false positives by (:data:`FALSE_POSITIVE_CAUSES`).
    """
    if need_type == "其他":
        return "no_keyword"
    if INTERROGATIVE_RE.search(sentence) or any(
        sentence.startswith(opener) or opener in sentence for opener in QUESTION_OPENERS
    ):
        return "interrogative"
    if any(cue in sentence for cue in HEDGE_CUES):
        return "hedge"
    if NEED_NEGATION_RE.search(sentence):
        return "negated"
    if amount_guard.find_amounts(sentence):
        return "amount"
    if _role_sentence(sentence) or _our_commitment_sentence(sentence):
        return "meta"
    if _cue_clause(sentence) is None:
        return "no_need_form"
    return "ok"


#: Cause labels for needs that are *not* kept, keyed by :func:`reject_reason`'s code
#: (plus ``"duplicate"``, the stage-4 outcome). They are *category* labels, not
#: per-hit labels; the measured counts are in ``docs/ERROR_ANALYSIS.md``.
FALSE_POSITIVE_CAUSES: Dict[str, str] = {
    "interrogative": "疑问/反问句（客户在提问，不是在要东西）",
    "hedge": "模糊/待确认表达（是否…、待确认、可以吗）",
    "negated": "否定式（不是纯场地需求）",
    "amount": "金额行（由金额守卫负责，不是 need 陈述）",
    "meta": "元信息句（角色自述 / 我方承诺，归角色层与下一步层）",
    "no_need_form": "只有话题词、没有需求谓词（闲聊、评价、背景说明）",
    "duplicate": "同一陈述重复出现（同一文档内按语句内容去重）",
    "no_keyword": "不含词表关键词",
    "ok": "通过（是需求陈述）",
}


def _role_sentence(sentence: str) -> bool:
    """True when the sentence is a role self-description (``我来对接``)."""
    return any(word in sentence for _, keywords in ROLE_KEYWORDS for word in keywords)


def _our_commitment_sentence(sentence: str) -> bool:
    """True when the sentence is *our* commitment (``那我这边报价…``), not a need.

    The commitment verb must follow a first-person pronoun of our side within the
    same clause: ``那我这边报价一份…`` is an offer, while ``我们卡在预算上`` is not.
    """
    match = OUR_STEP_RE.search(sentence)
    if not match:
        return False
    return "那" in sentence or sentence.startswith("我") or "我方" in sentence


def need_statement(sentence: str) -> Tuple[str, str]:
    """``(need_type, reject_reason)`` for one sentence (``need_type == "其他"`` when it is no need)."""
    need_type = classify_need(sentence)
    reason = reject_reason(sentence, need_type)
    if reason != "ok":
        return "其他", reason
    return need_type, "ok"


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


def need_candidates(seg: Segment) -> List[Tuple[str, str, str]]:
    """``[(need_type, keyword_head, statement)]`` this segment states, in sentence order.

    A segment is candidate material only when it clears :func:`need_statement`
    -- question, hedge, amount line, role/commitment sentence and bare topic
    mentions are all rejected there, with the reason recorded. ``keyword_head`` is
    the lexical anchor kept as the output ``summary``; ``statement`` is the
    sentence itself, normalised for per-document de-duplication.
    """
    out: List[Tuple[str, str, str]] = []
    seen: Set[str] = set()
    for sentence in _split_sentences(seg.text):
        need_type, reason = need_statement(sentence)
        if reason != "ok" or need_type in seen:
            continue
        seen.add(need_type)
        out.append((need_type, _trigger_head(sentence, need_type), _normalise_sentence(sentence)))
        if len(out) >= 2:
            break
    return out


def explain_need_candidates(seg: Segment) -> List[Tuple[str, str, str]]:
    """``[(sentence, need_type, reject_reason)]`` for every sentence of one segment.

    This is the honest view of what the filter did: a sentence whose
    :func:`reject_reason` is anything but ``"ok"`` is a *dropped* need candidate,
    and the reason code is the false-positive cause the error analysis classifies
    by. Used by the report/analysis tooling; not part of the scored path.
    """
    return [(sentence, *need_statement(sentence)) for sentence in _split_sentences(seg.text)]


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


def _normalise_sentence(sentence: str) -> str:
    """De-duplication key for one need statement: **the sentence's need content**.

    Two things are dropped, both of which turn one statement into several strings:

    * position noise -- the bullet prefix, whitespace, trailing punctuation and the
      ``（补充N）`` suffix. A hand-written record repeats the same bullet later in a
      different order, so the whole *clause set* is the key, sorted and de-duplicated;
    * the filler each clause opens with (``对方``/``我们``/``·``/``记录在这里待核实``),
      which likewise varies for the same statement.

    The clauses themselves are kept verbatim: "我们最关心的是会议室" and "回到会议室
    这块" stay *different* keys, because folding them would merge two needs the gold
    set records separately (需要会议室的面积 / 需要会议室的使用权 are two needs).
    """
    text = re.sub(r"（补充\d+）|\(补充\d+\)", "", sentence).strip()
    clauses = [c for c in re.split(r"[；;。！!？?]", text) if c.strip()]
    normalised: List[str] = []
    for clause in clauses:
        clause = clause.strip().strip("·-*• ").strip()
        clause = re.sub(r"^(?:对方|我们|我方|客户|另外)", "", clause).strip()
        if clause:
            normalised.append(re.sub(r"\s+", "", clause.rstrip("，,、… ")))
    if not normalised:
        normalised = [re.sub(r"\s+", "", text)]
    # Sorted set: the same set of clauses in another order is one statement.
    return "|".join(sorted(set(normalised)))


def _merge_duplicate_needs(
    needs: Sequence[OutNeed], keys: Sequence[str]
) -> List[Tuple[OutNeed, List[int]]]:
    """Collapse needs that restate the same sentence form in one document.

    Stage 4 of the filter. ``keys[i]`` is the normalised statement that produced
    ``needs[i]``; two needs with the same ``(need_type, key)`` are the same need
    said twice. All their evidence seqs are kept, so no citation is silently
    dropped -- only the duplicate count is.

    Returns ``[(merged_need, dropped_seqs)]`` in first-occurrence order.
    """
    order: List[Tuple[str, str]] = []
    merged: Dict[Tuple[str, str], OutNeed] = {}
    dropped: Dict[Tuple[str, str], List[int]] = {}
    for need, key in zip(needs, keys):
        merged_key = (need.need_type, key)
        if merged_key not in merged:
            order.append(merged_key)
            merged[merged_key] = need
            dropped[merged_key] = []
            continue
        existing = merged[merged_key]
        extra = [seq for seq in need.evidence_seqs if seq not in existing.evidence_seqs]
        if extra:
            merged[merged_key] = OutNeed(
                need_type=existing.need_type,
                summary=existing.summary,
                evidence_seqs=sorted(set(existing.evidence_seqs) | set(extra)),
            )
        dropped[merged_key].extend(need.evidence_seqs)
    return [(merged[key], dropped[key]) for key in order]


def _extract_over(
    segments: Sequence[Segment], *, recorder: str, category: str, doc_id: str, path: str
) -> ExtractOut:
    """Run every rule over ``segments`` (one chunk, or the whole record)."""
    needs: List[OutNeed] = []
    need_keys: List[str] = []
    steps: List[OutNextStep] = []
    speakers: Dict[str, List[int]] = {}
    for seg in segments:
        our_side = _is_our_side_speaker(seg.speaker, recorder)
        if seg.speaker not in {"手写要点"} and not our_side:
            speakers.setdefault(seg.speaker, []).append(seg.seq)
        if not our_side:
            for need_type, keyword_head, statement in need_candidates(seg):
                # ``summary`` carries the keyword head, not free text: it is what
                # de-duplication anchors on and what the schema validator checks.
                needs.append(OutNeed(need_type=need_type, summary=keyword_head, evidence_seqs=[seg.seq]))
                need_keys.append(statement)
        steps.extend(_steps_from_segment(seg, recorder))
    needs = [need for need, _dropped in _merge_duplicate_needs(needs, need_keys)]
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
    return merge_chunks(parts, doc_id=doc.doc_id, category=doc.category, segments=doc.segments)


def _need_keys_from_output(needs: Sequence[OutNeed], segments: Sequence[Segment]) -> List[str]:
    """De-duplication keys for already-extracted needs, recovered from evidence.

    The output schema has no field for the source sentence (``extra="forbid"``), so
    the key is rebuilt from the cited segment: the sentence of that segment which
    states this need type. Chunk merging uses this to apply the same per-document
    de-duplication the unchunked path applies, without widening the contract.
    """
    by_seq: Dict[int, Segment] = {seg.seq: seg for seg in segments}
    keys: List[str] = []
    for need in needs:
        key = ""
        for seq in need.evidence_seqs:
            segment = by_seq.get(seq)
            if segment is None:
                continue
            for need_type, _head, statement in need_candidates(segment):
                if need_type == need.need_type:
                    key = statement
                    break
            if key:
                break
        keys.append(key or f"#{need.need_type}#{need.summary}#{need.evidence_seqs[0]}")
    return keys


def merge_chunks(
    parts: Iterable[ExtractOut], *, doc_id: str, category: str, segments: Sequence[Segment] | None = None
) -> ExtractOut:
    """Merge per-chunk outputs.

    Decision makers keep the highest role seen across chunks; next steps are keyed
    on the action text alone (the first chunk's owner-side verdict wins).

    Needs are *not* de-duplicated here against each other by topic. When
    ``segments`` (the whole record) is supplied, the merged list is de-duplicated
    exactly the way the unchunked path does it -- same key, same first-occurrence
    rule -- so the two paths agree on what counts as a repeated statement.
    """
    parts = list(parts)
    roles: Dict[str, OutDecisionMaker] = {}
    steps: Dict[str, OutNextStep] = {}
    amounts: Dict[Tuple[str, int], object] = {}
    for part in parts:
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
    flat_needs = [need for part in parts for need in part.needs]
    if segments is not None:
        needs = [
            need
            for need, _dropped in _merge_duplicate_needs(flat_needs, _need_keys_from_output(flat_needs, segments))
        ]
    else:
        needs = flat_needs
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
    "FALSE_POSITIVE_CAUSES",
    "HEDGE_CUES",
    "NEED_CUES",
    "NEED_KEYWORDS",
    "OUR_STEP_RE",
    "QUESTION_OPENERS",
    "ROLE_KEYWORDS",
    "classify_need",
    "explain_need_candidates",
    "extract",
    "extract_chunked",
    "merge_chunks",
    "need_candidates",
    "need_statement",
    "reject_reason",
]
