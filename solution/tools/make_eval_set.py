"""Generate the fictional ``visit_minutes`` evaluation set (seeded, reproducible).

    python tools/make_eval_set.py [--out solution/fixtures/eval_set/visit_minutes.jsonl]

What this script does *and does not* do
---------------------------------------
* It **invents the text**: every visit record is assembled from the narrative
  plan written out below (per-document subject, people, topics, commitments).
  Nothing is scraped, templated from real meetings, or taken from a real person or
  company -- every name is a Chinese-style label with no real referent.
* It **authors the labels from that plan**, using a lexical realisation table that
  is written by hand here and is *independent of the code under test*: the gold
  ``need_type`` / ``role`` / ``owner_side`` come from the narrative's intent, and
  the realisation phrases are only checked to appear in the emitted segment. The
  extractor in ``app/modules/sai/extractors`` is a different, much blunter
  keyword table; the two are not the same table and neither imports the other.
* It **freezes the result**: once the JSONL is written it is the source of truth.
  Re-running the script reproduces it byte for byte (seeded ``random.Random``).

Reading the plan
----------------
``_SEGMENTS[(doc_id, topic)]`` is a list of ``(speaker, kind, payload)`` triples:

* ``kind == "filler"``  -- small talk; carries no label.
* ``kind == "need"``    -- a customer-side requirement; ``payload`` selects one of
  :data:`NEED_REALISATIONS` and therefore fixes the gold ``need_type``.
* ``kind == "role"``    -- a line that reveals a person's role; payload is one of
  :data:`ROLE_REALISATIONS`.
* ``kind == "step"``    -- a commitment / next step; payload is one of
  :data:`STEP_REALISATIONS` and fixes the gold ``owner_side``.
* ``kind == "amount"``  -- a money mention with an explicit unit.
* ``kind == "violation"`` -- a money mention that the guard must intercept.

Filler lines are expanded until the document reaches its target length; the
expansion only ever repeats small talk, never a labelled line, so the label set
stays exactly what the plan says it is.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve()
SOLUTION_ROOT = HERE.parents[1]
sys.path.insert(0, str(SOLUTION_ROOT))

from app.modules.sai.eval.schema import (  # noqa: E402
    CHUNK_THRESHOLD_CHARS,
    GoldDecisionMaker,
    GoldLabels,
    GoldNeed,
    GoldNextStep,
    Segment,
    VisitDocument,
)

# --------------------------------------------------------------------------- #
# Lexical realisation tables (authored here, independent of the extractor)
# --------------------------------------------------------------------------- #
#: need topic -> (need_type, surface phrases that the emitted segment must contain)
NEED_REALISATIONS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "area": ("场地", ("独立办公的面积", "工位和会议室", "场地面积")),
    "showroom": ("场地", ("路演厅", "展厅", "路演场地")),
    "workshop": ("场地", ("独立工位", "工位数量", "工位")),
    "meeting": ("场地", ("会议室", "会议场地")),
    "floor": ("场地", ("整层面积", "办公面积", "楼层")),
    "budget": ("价格", ("预算", "报价", "费用")),
    "support": ("服务", ("合规和财税", "财税和法务", "政策申报", "招聘支持")),
    "affiliation": ("服务", ("工商注册", "落地服务", "属地服务")),
    "capital": ("资源对接", ("投融资", "投资人")),
    "channel": ("资源对接", ("客户资源", "渠道对接")),
    "supply": ("资源对接", ("供应链", "供应商资源")),
    "service": ("资源对接", ("会员服务对接", "服务对接")),
    "hr": ("服务", ("招聘支持", "人事服务")),
    "hc": ("资源对接", ("行业合作", "合作方")),
}

#: role topic -> (role, full first-person sentence the emitted segment must contain)
#: Each phrase is a *complete natural statement about the speaker*, which is the
#: only shape that can carry a role: "流程上我拍板" says something about me,
#: "我们老板很关注" does not. The extractor's keyword table is independent.
ROLE_REALISATIONS: Dict[str, Tuple[str, str]] = {
    "dm_boss": ("决策人", "这块最后我来拍板，其他人只是配合"),
    "dm_owner": ("决策人", "流程上我来决定，其他人不再过问"),
    "dm_final": ("决策人", "合同最后由我签字，流程也走我这边"),
    "infl_tech": ("影响人", "技术上我来把关，方案我会给意见"),
    "infl_fin": ("影响人", "预算这块我会评估，最后我来推荐"),
    "infl_pm": ("影响人", "我建议先看两处，节奏我来提意见"),
    "use_ops": ("使用人", "空间我每天在用，日常需求我来提"),
    "use_team": ("使用人", "我负责我们团队的日常使用，工位是我在管"),
    "use_eng": ("使用人", "我日常在里面办公，使用上的问题找我就行"),
    "liaison": ("对接人", "这件事我来对接，后面直接找我"),
    "liaison2": ("对接人", "我这边负责接洽，中间的事我来同步"),
}

#: step topic -> (owner_side, surface phrases that the emitted segment must contain)
STEP_REALISATIONS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "pick": ("我方", ("安排",)),
    "quote": ("我方", ("报价", "发")),
    "send": ("我方", ("整理", "发")),
    "prep": ("我方", ("准备",)),
    "intro": ("我方", ("对接", "介绍")),
    "list": ("客户方", ("提供",)),
    "show": ("客户方", ("带", "参观")),
    "visit": ("客户方", ("带团队", "来看")),
    "confirm": ("客户方", ("确认",)),
    "email": ("客户方", ("发", "资料")),
}

#: Small talk: (speaker_role, text). ``{rec}`` is the recorder, ``{org}`` the organiser.
FILLERS: Sequence[Tuple[str, str]] = (
    ("客户", "今天路上有点堵，来晚了十分钟，不好意思。"),
    ("我方", "没事，我们先把今天要聊的过一遍，时间大概四十分钟。"),
    ("客户", "我们现在这边的办公区是租的，合同明年到期。"),
    ("我方", "明白，我先介绍一下我们空间现在的情况，您有想法随时打断。"),
    ("客户", "你们这边楼层多高？采光和通风怎么样？"),
    ("我方", "塔楼总共二十三层，会员主要用十二到十八层，采光是南向的。"),
    ("客户", "平时工作日进出需要登记吗？"),
    ("我方", "刷脸进出，访客提前在系统里预约就好。"),
    ("客户", "你们这边的会员企业主要是哪一类？"),
    ("我方", "以制造、贸易和软件服务为主，上下游其实挺互补的。"),
    ("客户", "上次那个活动我看过海报，人不少。"),
    ("我方", "那次来了七十多家会员企业，对接环节安排了十桌。"),
    ("客户", "我们开会挺频繁的，有时候一开就是一整天。"),
    ("我方", "全天会议可以订会议室，我们把茶歇和设备都配好。"),
    ("客户", "员工中午吃饭方便吗？"),
    ("我方", "楼下有两个员工餐厅，会员有折扣。"),
    ("客户", "地铁过来大概多远？"),
    ("我方", "步行五分钟，出站有个连廊，下雨不用打伞。"),
    ("客户", "你们的合同一般签几年？"),
    ("我方", "常见是一年，也有三年一签的，看你们节奏。"),
    ("客户", "我们老板对这类事情还是挺关注的，让多看看。"),
    ("我方", "理解，多看看是对的，我们先把信息给您备齐。"),
    ("客户", "之前也看过两家，感觉楼层都比较旧。"),
    ("我方", "我们的装修是前年整体翻新的，标准层都在一个水平上。"),
    ("客户", "你们这边的物业是谁在做？"),
    ("我方", "物业是我们自己团队，会员有问题直接找空间经理。"),
    ("客户", "空气净化这块做得怎么样？"),
    ("我方", "新风是整层做的，每季度会出一次检测报告。"),
    ("客户", "我们团队有人经常出差，工位利用率不高。"),
    ("我方", "这种情况可以用灵活工位，按天结算就行。"),
    ("客户", "停车位怎么算？"),
    ("我方", "地下三层，会员按月租，前三个月有优惠。"),
    ("客户", "你们的会员权益具体是哪些？"),
    ("我方", "主要是三类：空间、服务、资源对接，后面我逐条讲。"),
    ("客户", "嗯，我先听听，回去还要和团队对一下。"),
    ("我方", "没问题，今天先把情况摸清楚，后面按您方便的时候排。"),
    ("客户", "我们这边事情多，节奏比较快。"),
    ("我方", "那我们把能线上确认的先线上确认，减少来回。"),
)

#: Tail clauses appended to filler small talk (keeps every filler distinct).
FILLER_TAILS: Sequence[str] = (
    "这个话题先记一笔",
    "回头再细看",
    "我们之前没深入聊",
    "具体数字还得对一下",
    "先按这个印象记",
    "后面再补充",
    "这点需要核实",
    "暂时不下结论",
    "内部还要再讨论",
    "先放在这里",
    "等看完再定",
    "先按这个方向走",
    "留到下次说",
    "手头资料不够",
    "需要再问一下",
    "这次先记下来",
    "时间未必来得及",
    "看情况再调",
    "先把清单列出来",
    "细节后面补",
)

#: Handwritten-note small talk (bullet style, no speaker turns).
NOTE_FILLERS: Sequence[str] = (
    "对方在本区域做了七年",
    "办公点分散，搬迁频率高",
    "对方关注通勤和员工稳定性",
    "两个办公点都在园区附近",
    "现场记录：对方对接人说话直接",
    "问题集中在可用性和成本",
    "对方提到上季度刚做过一轮组织调整",
    "人员还有变化，编制没定",
    "对方问过物业响应时间",
    "记录在这里待核实",
    "对方希望先看空间再做后续动作",
    "节奏偏稳，不着急推进",
    "对方对会员之间的资源对接很感兴趣",
    "但没表态，需要再看",
    "对方有异地办公点",
    "跨区域协同是个隐患",
    "对方强调数据留本地",
    "不做云端共享，合规要求",
    "对方财务审批链条较长",
    "时间上要留余量",
    "对方提到年内还有一次组织调整",
    "对接人可能会换",
    "对方关心员工关怀和福利",
    "会议室使用频率待确认",
    "对方对楼层和朝向有偏好",
    "对装修标准要求不低",
    "对方在意工期和交付节奏",
    "对迁入时间有硬约束",
)

#: Titles / formal openings per category (kept short: they are part of raw_text).
CATEGORY_HEADERS = {
    "首次拜访": "首次拜访纪要",
    "需求沟通": "需求沟通纪要",
    "带看与复访": "带看与复访纪要",
}


# --------------------------------------------------------------------------- #
# Plan data structure
# --------------------------------------------------------------------------- #
@dataclass
class PlannedSegment:
    """One planned segment: speaker + what it is (kind) + which realisation."""

    speaker: str
    kind: str
    payload: str = ""
    text: str = ""


@dataclass
class DocumentPlan:
    """The narrative plan of one fictional visit record."""

    doc_id: str
    category: str
    style: str
    title: str
    org_alias: str
    visit_round: int
    cast: Dict[str, str]  # alias -> role
    notes: str
    beats: List[Tuple[str, List[PlannedSegment]]]  # (topic, segments)
    target_chars: int
    violation_topics: Set[str] = field(default_factory=set)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def _need(speaker: str, topic: str) -> PlannedSegment:
    return PlannedSegment(speaker, "need", topic)


def _role(speaker: str, topic: str) -> PlannedSegment:
    return PlannedSegment(speaker, "role", topic)


def _step(speaker: str, topic: str) -> PlannedSegment:
    return PlannedSegment(speaker, "step", topic)


def _amount(speaker: str, value_tenths: int, unit: str = "万元") -> PlannedSegment:
    """``value_tenths`` = value in 0.1 万 units (so ``85`` -> ``8.5万元``)."""
    text = f"{value_tenths / 10:.1f}万元" if unit == "万元" else f"{value_tenths}元"
    return PlannedSegment(speaker, "amount", text)


def _violation(speaker: str, value_tenths: int) -> PlannedSegment:
    return PlannedSegment(speaker, "violation", f"{value_tenths / 10:.1f}万元")


def _filler(speaker: str, idx: int) -> PlannedSegment:
    return PlannedSegment(speaker, "filler", str(idx))


#: Surface sentence used for each amount / violation payload.
AMOUNT_SENTENCES: Sequence[str] = (
    "{who}这边的{what}大概是 {amount}，需要走一轮内部审批。",
    "{who}提到{what}预算在 {amount} 左右，还得再核一次。",
    "{who}说{what}的数字先按 {amount} 估，后面按实际情况调。",
)
VIOLATION_SENTENCES: Sequence[str] = (
    "{who}随口说这块如果全部拿下大概是 {amount}，明显是把单位说混了。",
    "{who}提到一个远超常识的数字 {amount}，金额守卫应该拦下来。",
)


def _render_segment(seg: PlannedSegment, org: str, recorder: str) -> str:
    """Materialise a planned segment into its final text."""
    if seg.kind == "need":
        _need_type, phrases = NEED_REALISATIONS[seg.payload]
        phrase = phrases[0]
        return f"我们最关心的是{phrase}，这次主要想把这个说清楚。"
    if seg.kind == "role":
        _role_type, phrases = ROLE_REALISATIONS[seg.payload]
        phrase = phrases[0]
        templates = (
            f"这件事最后是我{phrase}，其他人只是配合。",
            f"流程上我这边{phrase}，其他人给意见。",
            f"我负责{phrase}这一环，后面直接找我。",
        )
        return templates[len(seg.payload) % len(templates)]
    if seg.kind == "step":
        owner, phrases = STEP_REALISATIONS[seg.payload]
        phrase = phrases[0]
        if owner == "我方":
            return f"那我这边{phrase}一下，{ _STEP_DETAILS[seg.payload] }。"
        return f"那我们先{phrase}{_STEP_DETAILS[seg.payload]}，回头给到你们。"
    if seg.kind == "amount":
        return AMOUNT_SENTENCES[0].format(who=seg.speaker, what="年度空间费用", amount=seg.payload)
    if seg.kind == "violation":
        return VIOLATION_SENTENCES[1].format(who=seg.speaker, amount=seg.payload)
    if seg.kind == "handwritten":
        return seg.payload
    idx = int(seg.payload)
    speaker_role, text = FILLERS[idx % len(FILLERS)]
    text = text.replace("{rec}", recorder).replace("{org}", org)
    if speaker_role == "我方" and seg.speaker != recorder:
        return text.replace("我们", "我们").replace("我", "我们", 1)
    if speaker_role == "客户" and seg.speaker == recorder:
        return text
    return text


#: trailing clause for each step realisation (keeps owner_side unambiguous).
_STEP_DETAILS = {
    "pick": "三个候选时间给您",
    "quote": "一份分档的成本表",
    "send": "完整的空间资料包",
    "prep": "后续排期的方案",
    "intro": "两家会员企业的联系人",
    "list": "整理一下人员名单",
    "show": "团队下周二过来",
    "visit": "两个点的动线",
    "confirm": "下周内部定个时间",
    "email": "员工的座位需求",
}


# --------------------------------------------------------------------------- #
# The 30 narrative plans
# --------------------------------------------------------------------------- #
#: Cast aliases (fictional people). ``我方`` careers: the recorder is always the
#: first one; the second is a colleague who joins for site visits.
RECORDERS: Dict[str, str] = {
    "VM-001": "我方·经纪人甲",
    "VM-002": "我方·经纪人乙",
    "VM-003": "我方·经纪人丙",
    "VM-004": "我方·经纪人甲",
    "VM-005": "我方·经纪人丁",
    "VM-006": "我方·经纪人乙",
    "VM-007": "我方·经纪人丙",
    "VM-008": "我方·经纪人戊",
    "VM-009": "我方·经纪人丁",
    "VM-010": "我方·经纪人甲",
    "VM-011": "我方·经纪人戊",
    "VM-012": "我方·经纪人乙",
    "VM-013": "我方·经纪人丙",
    "VM-014": "我方·经纪人甲",
    "VM-015": "我方·经纪人丁",
    "VM-016": "我方·经纪人戊",
    "VM-017": "我方·经纪人乙",
    "VM-018": "我方·经纪人丙",
    "VM-019": "我方·经纪人甲",
    "VM-020": "我方·经纪人戊",
    "VM-021": "我方·经纪人乙",
    "VM-022": "我方·经纪人丙",
    "VM-023": "我方·经纪人甲",
    "VM-024": "我方·经纪人丁",
    "VM-025": "我方·经纪人戊",
    "VM-026": "我方·经纪人乙",
    "VM-027": "我方·经纪人丙",
    "VM-028": "我方·经纪人丁",
    "VM-029": "我方·经纪人甲",
    "VM-030": "我方·经纪人戊",
}

#: The second 我方 speaker on tour visits (always present so merging is exercised).
COLLEAGUE = "我方·空间顾问乙"


def _plan(
    doc_id: str,
    category: str,
    title: str,
    org: str,
    round_no: int,
    cast: Dict[str, str],
    beats: List[Tuple[str, List[PlannedSegment]]],
    target_chars: int,
    style: str = "transcript",
    notes: str = "",
) -> DocumentPlan:
    """Assemble one plan (cast = customer aliases only; our side is added here)."""
    return DocumentPlan(
        doc_id=doc_id,
        category=category,
        style=style,
        title=title,
        org_alias=org,
        visit_round=round_no,
        cast=cast,
        notes=notes,
        beats=beats,
        target_chars=target_chars,
    )


def _plans() -> List[DocumentPlan]:
    """The hand-written narrative plan of all 30 records (10 per category)."""
    plans: List[DocumentPlan] = []

    # ---- 首次拜访 (VM-001 .. VM-010), 2 of them handwritten notes --------- #
    plans.append(_plan(
        "VM-001", "首次拜访", "首次拜访：华东区智能制造团队", "会员企业·甲", 1,
        {"客户·张总": "决策人", "客户·李工": "影响人"},
        [
            ("开场", [_filler("客户·张总", 0), _filler("我方·经纪人甲", 1)]),
            ("业务", [_need("客户·张总", "area"), _role("客户·张总", "dm_boss")]),
            ("团队", [_need("客户·李工", "meeting"), _role("客户·李工", "infl_tech")]),
            ("预算", [_amount("客户·张总", 85), _need("客户·张总", "budget")]),
            ("收尾", [_step("我方·经纪人甲", "send"), _step("客户·张总", "list")]),
        ], 1800,
    ))
    plans.append(_plan(
        "VM-002", "首次拜访", "首次拜访：跨境贸易服务商", "会员企业·乙", 1,
        {"客户·王经理": "对接人", "客户·陈总": "决策人"},
        [
            ("开场", [_filler("客户·王经理", 2), _filler("我方·经纪人乙", 3)]),
            ("诉求", [_need("客户·王经理", "support"), _role("客户·王经理", "liaison")]),
            ("决策", [_role("客户·陈总", "dm_owner"), _need("客户·陈总", "budget")]),
            ("金额", [_amount("客户·陈总", 120), _step("我方·经纪人乙", "quote")]),
            ("收尾", [_step("客户·王经理", "confirm"), _filler("客户·陈总", 20)]),
        ], 2100,
    ))
    plans.append(_plan(
        "VM-003", "首次拜访", "首次拜访：产业投资机构（要点）", "会员企业·丙", 1,
        {"客户·赵合伙人": "决策人", "客户·周经理": "影响人"},
        [
            ("背景", [PlannedSegment("手写要点", "handwritten", "对方看的是投融资和产业资源，不是纯场地需求"),
                     _need("手写要点", "capital")]),
            ("角色", [PlannedSegment("手写要点", "handwritten", "赵合伙人是拍板的人，周经理负责评估"),
                     _role("手写要点", "dm_final"), _role("手写要点", "infl_fin")]),
            ("金额", [_amount("手写要点", 150), _need("手写要点", "budget")]),
            ("后续", [_step("手写要点", "intro"), _step("手写要点", "show")]),
        ], 1600, style="handwritten_notes",
    ))
    plans.append(_plan(
        "VM-004", "首次拜访", "首次拜访：软件外包团队", "会员企业·丁", 1,
        {"客户·刘主管": "使用人", "客户·孙总": "决策人", "客户·吴": "对接人"},
        [
            ("开场", [_filler("客户·刘主管", 4), _filler("我方·经纪人甲", 5)]),
            ("工位", [_need("客户·刘主管", "workshop"), _role("客户·刘主管", "use_ops")]),
            ("价格", [_role("客户·孙总", "dm_boss"), _need("客户·孙总", "budget"), _amount("客户·孙总", 65)]),
            ("服务", [_need("客户·吴", "affiliation"), _role("客户·吴", "liaison2")]),
            ("收尾", [_step("我方·经纪人甲", "pick"), _step("客户·吴", "email")]),
        ], 1900,
    ))
    plans.append(_plan(
        "VM-005", "首次拜访", "首次拜访：新消费品牌方（要点）", "会员企业·戊", 1,
        {"客户·何总监": "影响人", "客户·马总": "决策人"},
        [
            ("背景", [PlannedSegment("手写要点", "handwritten", "对方是新消费品牌，团队二十多人，办公点在商场楼上"),
                     _need("手写要点", "floor")]),
            ("角色", [PlannedSegment("手写要点", "handwritten", "何总监建议先看两处，马总是最终签字的人"),
                     _role("手写要点", "infl_pm"), _role("手写要点", "dm_final")]),
            ("诉求", [PlannedSegment("手写要点", "handwritten", "对会员之间的渠道资源很感兴趣"),
                     _need("手写要点", "channel")]),
            ("后续", [_step("手写要点", "visit"), _step("手写要点", "confirm")]),
        ], 1600, style="handwritten_notes",
    ))
    plans.append(_plan(
        "VM-006", "首次拜访", "首次拜访：本地制造配套厂", "会员企业·己", 1,
        {"客户·郑厂长": "决策人", "客户·冯会计": "影响人"},
        [
            ("开场", [_filler("客户·郑厂长", 6), _filler("我方·经纪人乙", 7)]),
            ("场地", [_need("客户·郑厂长", "showroom"), _role("客户·郑厂长", "dm_owner")]),
            ("财税", [_need("客户·冯会计", "support"), _role("客户·冯会计", "infl_tech")]),
            ("价格", [_amount("客户·郑厂长", 45), _need("客户·郑厂长", "budget"), _step("我方·经纪人乙", "quote")]),
            ("收尾", [_step("客户·冯会计", "email"), _filler("客户·郑厂长", 25)]),
        ], 2000,
    ))
    plans.append(_plan(
        "VM-007", "首次拜访", "首次拜访：医疗器械初创", "会员企业·庚", 1,
        {"客户·韩博士": "影响人", "客户·曹总": "决策人"},
        [
            ("开场", [_filler("客户·韩博士", 8), _filler("我方·经纪人丙", 9)]),
            ("合规", [_need("客户·韩博士", "support"), _role("客户·韩博士", "infl_tech")]),
            ("场地", [_need("客户·曹总", "meeting"), _role("客户·曹总", "dm_boss")]),
            ("资源", [_need("客户·韩博士", "capital"), _amount("客户·曹总", 95)]),
            ("收尾", [_step("我方·经纪人丙", "prep"), _step("客户·韩博士", "list")]),
        ], 2300,
    ))
    plans.append(_plan(
        "VM-008", "首次拜访", "首次拜访：供应链服务公司", "会员企业·辛", 1,
        {"客户·许总": "决策人", "客户·邓": "对接人", "客户·徐组长": "使用人"},
        [
            ("开场", [_filler("客户·邓", 10), _filler("我方·经纪人戊", 11)]),
            ("需求", [_need("客户·许总", "supply"), _role("客户·许总", "dm_owner")]),
            ("使用", [_need("客户·徐组长", "meeting"), _role("客户·徐组长", "use_team")]),
            ("金额", [_amount("客户·许总", 72), _need("客户·许总", "budget")]),
            ("收尾", [_step("我方·经纪人戊", "send"), _step("客户·邓", "confirm")]),
        ], 2200,
    ))
    plans.append(_plan(
        "VM-009", "首次拜访", "首次拜访：园区运营方", "会员企业·壬", 1,
        {"客户·蒋主任": "对接人", "客户·沈总": "决策人"},
        [
            ("开场", [_filler("客户·蒋主任", 12), _filler("我方·经纪人丁", 13)]),
            ("场地", [_need("客户·沈总", "floor"), _role("客户·沈总", "dm_final")]),
            ("对接", [_need("客户·蒋主任", "service"), _role("客户·蒋主任", "liaison")]),
            ("金额", [_amount("客户·沈总", 180), _step("我方·经纪人丁", "pick")]),
            ("收尾", [_step("客户·蒋主任", "show"), _filler("客户·沈总", 29)]),
        ], 2600,
    ))
    plans.append(_plan(
        "VM-010", "首次拜访", "首次拜访：文化传媒工作室", "会员企业·癸", 1,
        {"客户·曾老师": "使用人", "客户·罗老板": "决策人"},
        [
            ("开场", [_filler("客户·曾老师", 14), _filler("我方·经纪人甲", 15)]),
            ("场地", [_need("客户·曾老师", "showroom"), _role("客户·曾老师", "use_eng")]),
            ("价格", [_need("客户·罗老板", "budget"), _role("客户·罗老板", "dm_boss"), _amount("客户·罗老板", 38)]),
            ("服务", [_need("客户·曾老师", "hc"), _step("我方·经纪人甲", "intro")]),
            ("收尾", [_step("客户·曾老师", "list"), _filler("客户·罗老板", 27)]),
        ], 2400,
    ))

    # ---- 需求沟通 (VM-011 .. VM-020), 2 of them handwritten notes -------- #
    plans.append(_plan(
        "VM-011", "需求沟通", "需求沟通：团队扩编后的工位重排", "会员企业·子", 2,
        {"客户·金经理": "使用人", "客户·姚总": "决策人"},
        [
            ("背景", [_filler("客户·金经理", 16), _filler("我方·经纪人戊", 17)]),
            ("需求", [_need("客户·金经理", "workshop"), _role("客户·金经理", "use_ops")]),
            ("预算", [_need("客户·姚总", "budget"), _role("客户·姚总", "dm_owner"), _amount("客户·姚总", 88)]),
            ("服务", [_need("客户·金经理", "hr")]),
            ("后续", [_step("我方·经纪人戊", "quote"), _step("客户·金经理", "email")]),
        ], 2800,
    ))
    plans.append(_plan(
        "VM-012", "需求沟通", "需求沟通：年会与路演场地规划", "会员企业·丑", 2,
        {"客户·傅总": "决策人", "客户·方主管": "影响人"},
        [
            ("背景", [_filler("客户·方主管", 18), _filler("我方·经纪人乙", 19)]),
            ("场地", [_need("客户·傅总", "showroom"), _role("客户·傅总", "dm_final")]),
            ("会议", [_need("客户·方主管", "meeting"), _role("客户·方主管", "infl_pm")]),
            ("金额", [_amount("客户·傅总", 110), _step("我方·经纪人乙", "prep")]),
            ("后续", [_step("客户·方主管", "confirm"), _filler("客户·傅总", 22)]),
        ], 3000,
    ))
    plans.append(_plan(
        "VM-013", "需求沟通", "需求沟通：政策申报与合规（要点）", "会员企业·寅", 2,
        {"客户·唐总": "决策人", "客户·袁顾问": "影响人"},
        [
            ("背景", [PlannedSegment("手写要点", "handwritten", "对方今年要申报专精特新，合规和财税都要人盯"),
                     _need("手写要点", "support")]),
            ("角色", [PlannedSegment("手写要点", "handwritten", "袁顾问评估，唐总签字"),
                     _role("手写要点", "infl_fin"), _role("手写要点", "dm_final")]),
            ("金额", [_amount("手写要点", 60), _need("手写要点", "budget")]),
            ("后续", [_step("手写要点", "send"), _step("手写要点", "show")]),
        ], 1650, style="handwritten_notes",
    ))
    plans.append(_plan(
        "VM-014", "需求沟通", "需求沟通：渠道资源对接清单", "会员企业·卯", 3,
        {"客户·程总": "决策人", "客户·萧经理": "对接人"},
        [
            ("背景", [_filler("客户·萧经理", 23), _filler("我方·经纪人甲", 24)]),
            ("资源", [_need("客户·程总", "channel"), _role("客户·程总", "dm_owner")]),
            ("对接", [_need("客户·萧经理", "service"), _role("客户·萧经理", "liaison")]),
            ("金额", [_amount("客户·程总", 140), _step("我方·经纪人甲", "intro")]),
            ("后续", [_step("客户·萧经理", "list"), _filler("客户·程总", 28)]),
        ], 3100,
    ))
    plans.append(_plan(
        "VM-015", "需求沟通", "需求沟通：办公面积与楼层", "会员企业·辰", 2,
        {"客户·魏总": "决策人", "客户·吕工程师": "使用人"},
        [
            ("背景", [_filler("客户·吕工程师", 26), _filler("我方·经纪人丁", 27)]),
            ("面积", [_need("客户·魏总", "floor"), _role("客户·魏总", "dm_boss")]),
            ("使用", [_need("客户·吕工程师", "meeting"), _role("客户·吕工程师", "use_eng")]),
            ("金额", [_amount("客户·魏总", 200), _need("客户·魏总", "budget")]),
            ("后续", [_step("我方·经纪人丁", "send"), _step("客户·吕工程师", "confirm")]),
        ], 3300,
    ))
    plans.append(_plan(
        "VM-016", "需求沟通", "需求沟通：招聘与人事服务联动", "会员企业·巳", 2,
        {"客户·苏总": "决策人", "客户·卢主管": "影响人"},
        [
            ("背景", [_filler("客户·卢主管", 30), _filler("我方·经纪人戊", 31)]),
            ("服务", [_need("客户·卢主管", "hr"), _role("客户·卢主管", "infl_tech")]),
            ("价格", [_need("客户·苏总", "budget"), _role("客户·苏总", "dm_owner"), _amount("客户·苏总", 55)]),
            ("资源", [_need("客户·苏总", "supply")]),
            ("后续", [_step("我方·经纪人戊", "quote"), _step("客户·卢主管", "email")]),
        ], 3200,
    ))
    plans.append(_plan(
        "VM-017", "需求沟通", "需求沟通：投资对接与路演", "会员企业·午", 3,
        {"客户·蒋合伙人": "决策人", "客户·韦分析员": "影响人"},
        [
            ("背景", [_filler("客户·韦分析员", 0), _filler("我方·经纪人乙", 2)]),
            ("资源", [_need("客户·韦分析员", "capital"), _role("客户·韦分析员", "infl_fin")]),
            ("场地", [_need("客户·蒋合伙人", "showroom"), _role("客户·蒋合伙人", "dm_final")]),
            ("金额", [_amount("客户·蒋合伙人", 260)]),
            ("后续", [_step("我方·经纪人乙", "intro"), _step("客户·韦分析员", "show")]),
        ], 3500,
    ))
    plans.append(_plan(
        "VM-018", "需求沟通", "需求沟通：异地团队的属地服务（要点）", "会员企业·未", 2,
        {"客户·秦总": "决策人", "客户·尤专员": "对接人"},
        [
            ("背景", [PlannedSegment("手写要点", "handwritten", "对方总部在外地，本地要落一个点，属地服务要看完整"),
                     _need("手写要点", "affiliation")]),
            ("角色", [PlannedSegment("手写要点", "handwritten", "尤专员直接对接，秦总决定"),
                     _role("手写要点", "liaison"), _role("手写要点", "dm_owner")]),
            ("金额", [_amount("手写要点", 130), _need("手写要点", "budget")]),
            ("后续", [_step("手写要点", "pick"), _step("手写要点", "confirm")]),
        ], 1700, style="handwritten_notes",
    ))
    plans.append(_plan(
        "VM-019", "需求沟通", "需求沟通：合同条款与付款节奏", "会员企业·申", 3,
        {"客户·何总": "决策人", "客户·潘财务": "影响人"},
        [
            ("背景", [_filler("客户·潘财务", 4), _filler("我方·经纪人甲", 6)]),
            ("价格", [_need("客户·何总", "budget"), _role("客户·何总", "dm_boss"), _amount("客户·何总", 76)]),
            ("条款", [_need("客户·潘财务", "support"), _role("客户·潘财务", "infl_tech")]),
            ("后续", [_step("我方·经纪人甲", "quote"), _step("客户·潘财务", "email"), _step("客户·何总", "list")]),
        ], 3400,
    ))
    plans.append(_plan(
        "VM-020", "需求沟通", "需求沟通：供应链会员撮合", "会员企业·酉", 3,
        {"客户·董总": "决策人", "客户·许经理": "使用人"},
        [
            ("背景", [_filler("客户·许经理", 8), _filler("我方·经纪人戊", 10)]),
            ("资源", [_need("客户·董总", "supply"), _role("客户·董总", "dm_final")]),
            ("使用", [_need("客户·许经理", "service"), _role("客户·许经理", "use_team")]),
            ("金额", [_amount("客户·董总", 230), _need("客户·董总", "budget")]),
            ("后续", [_step("我方·经纪人戊", "intro"), _step("客户·许经理", "list")]),
        ], 3700,
    ))

    # ---- 带看与复访 (VM-021 .. VM-030); 2 of 3 long records live here ----- #
    plans.append(_plan(
        "VM-021", "带看与复访", "带看与复访：整层跟着看完", "会员企业·戌", 4,
        {"客户·傅总": "决策人", "客户·方主管": "影响人", "客户·沈工": "使用人"},
        [
            ("开场", [_filler("客户·方主管", 12), _filler("我方·经纪人乙", 13), _filler(COLLEAGUE, 14)]),
            ("看场地", [_need("客户·傅总", "floor"), _role("客户·傅总", "dm_final"),
                        _need("客户·沈工", "workshop"), _role("客户·沈工", "use_eng")]),
            ("细节", [_need("客户·方主管", "meeting"), _amount("客户·傅总", 320),
                      _need("客户·沈工", "support")]),
            ("复访", [_step("我方·经纪人乙", "quote"), _step("客户·方主管", "visit"),
                      _step("我方·经纪人乙", "send")]),
        ], 6200,
    ))
    plans.append(_plan(
        "VM-022", "带看与复访", "带看与复访：两层联合办公", "会员企业·亥", 4,
        {"客户·姚总": "决策人", "客户·金经理": "使用人"},
        [
            ("开场", [_filler("客户·金经理", 16), _filler("我方·经纪人丙", 18), _filler(COLLEAGUE, 20)]),
            ("看场地", [_need("客户·姚总", "floor"), _role("客户·姚总", "dm_owner"),
                        _need("客户·金经理", "workshop"), _role("客户·金经理", "use_ops")]),
            ("价格", [_need("客户·姚总", "budget"), _role("客户·姚总", "dm_boss"), _amount("客户·姚总", 410)]),
            ("复访", [_step("我方·经纪人丙", "quote"), _step("客户·金经理", "confirm"),
                      _step("我方·经纪人丙", "pick")]),
        ], 6500,
    ))
    plans.append(_plan(
        "VM-023", "带看与复访", "带看与复访：路演厅专场", "会员企业·甲", 4,
        {"客户·唐总": "决策人", "客户·袁顾问": "影响人"},
        [
            ("开场", [_filler("客户·袁顾问", 22), _filler("我方·经纪人甲", 24)]),
            ("看场地", [_need("客户·唐总", "showroom"), _role("客户·唐总", "dm_final")]),
            ("服务", [_need("客户·袁顾问", "capital"), _role("客户·袁顾问", "infl_fin")]),
            ("金额", [_amount("客户·唐总", 155), _need("客户·唐总", "budget")]),
            ("复访", [_step("我方·经纪人甲", "prep"), _step("客户·袁顾问", "show")]),
        ], 3600,
    ))
    plans.append(_plan(
        "VM-024", "带看与复访", "带看与复访：新办公点的动线", "会员企业·乙", 5,
        {"客户·程总": "决策人", "客户·萧经理": "对接人", "客户·吕工程师": "使用人"},
        [
            ("开场", [_filler("客户·萧经理", 26), _filler("我方·经纪人丁", 28), _filler(COLLEAGUE, 30)]),
            ("看场地", [_need("客户·程总", "meeting"), _role("客户·程总", "dm_owner"),
                        _need("客户·吕工程师", "meeting"), _role("客户·吕工程师", "use_eng")]),
            ("细节", [_need("客户·萧经理", "affiliation"), _role("客户·萧经理", "liaison")]),
            ("复访", [_step("我方·经纪人丁", "send"), _step("客户·萧经理", "email"),
                      _step("客户·程总", "confirm")]),
        ], 4200,
    ))
    plans.append(_plan(
        "VM-025", "带看与复访", "带看与复访：属地服务验收", "会员企业·丙", 5,
        {"客户·苏总": "决策人", "客户·卢主管": "影响人", "客户·尤专员": "对接人"},
        [
            ("开场", [_filler("客户·尤专员", 0), _filler("我方·经纪人戊", 3)]),
            ("复访", [_need("客户·卢主管", "hr"), _role("客户·卢主管", "infl_pm")]),
            ("细则", [_need("客户·苏总", "budget"), _role("客户·苏总", "dm_boss"), _amount("客户·苏总", 96)]),
            ("后续", [_step("我方·经纪人戊", "quote"), _step("客户·尤专员", "list"), _step("客户·卢主管", "email")]),
        ], 4400,
    ))
    plans.append(_plan(
        "VM-026", "带看与复访", "带看与复访：供应链会员拜访", "会员企业·丁", 5,
        {"客户·董总": "决策人", "客户·许经理": "使用人", "客户·蒋主任": "对接人"},
        [
            ("开场", [_filler("客户·蒋主任", 6), _filler("我方·经纪人乙", 9), _filler(COLLEAGUE, 11)]),
            ("看场地", [_need("客户·董总", "supply"), _role("客户·董总", "dm_final"),
                        _need("客户·许经理", "service"), _role("客户·许经理", "use_team")]),
            ("价格", [_need("客户·董总", "budget"), _amount("客户·董总", 285)]),
            ("复访", [_step("我方·经纪人乙", "intro"), _step("客户·蒋主任", "visit"),
                      _step("客户·许经理", "confirm")]),
        ], 5800,
    ))
    plans.append(_plan(
        "VM-027", "带看与复访", "带看与复访：数字越高越好吗", "会员企业·戊", 6,
        {"客户·何总": "决策人", "客户·潘财务": "影响人", "客户·韦分析员": "使用人"},
        [
            ("开场", [_filler("客户·潘财务", 25), _filler("我方·经纪人丙", 29), _filler(COLLEAGUE, 1)]),
            ("复访", [_need("客户·何总", "budget"), _role("客户·何总", "dm_owner"),
                      _need("客户·潘财务", "support"), _role("客户·潘财务", "infl_tech")]),
            # A silently mis-scaled money mention: the guard must intercept it.
            ("金额", [_violation("客户·何总", 15000), _need("客户·韦分析员", "channel"),
                      _role("客户·韦分析员", "use_ops")]),
            ("后续", [_step("我方·经纪人丙", "send"), _step("客户·潘财务", "email")]),
        ], 5000,
    ))
    plans.append(_plan(
        "VM-028", "带看与复访", "带看与复访：投资方二轮看场", "会员企业·己", 6,
        {"客户·秦总": "决策人", "客户·罗老板": "影响人", "客户·曾老师": "使用人"},
        [
            ("开场", [_filler("客户·曾老师", 7), _filler("我方·经纪人丁", 15)]),
            ("看场地", [_need("客户·秦总", "showroom"), _role("客户·秦总", "dm_boss"),
                        _need("客户·曾老师", "showroom"), _role("客户·曾老师", "use_eng")]),
            ("资源", [_need("客户·罗老板", "capital"), _role("客户·罗老板", "infl_pm")]),
            ("后续", [_step("我方·经纪人丁", "prep"), _step("客户·曾老师", "list")]),
        ], 4000,
    ))
    plans.append(_plan(
        "VM-029", "带看与复访", "带看与复访：行业协会复访（要点）", "会员企业·庚", 6,
        {"客户·魏总": "决策人", "客户·吕工程师": "使用人", "客户·邓": "对接人"},
        [
            ("背景", [PlannedSegment("手写要点", "handwritten", "复访第二次，动线看过两遍，对方更关心落地细节"),
                     _need("手写要点", "affiliation")]),
            ("角色", [PlannedSegment("手写要点", "handwritten", "邓对接日常，吕工日常使用，魏总决定"),
                     _role("手写要点", "liaison"), _role("手写要点", "use_eng"), _role("手写要点", "dm_owner")]),
            ("金额", [_amount("手写要点", 105), _need("手写要点", "budget")]),
            ("后续", [_step("手写要点", "send"), _step("手写要点", "show")]),
        ], 1750, style="handwritten_notes",
    ))
    plans.append(_plan(
        "VM-030", "带看与复访", "带看与复访：年度续约面谈", "会员企业·辛", 6,
        {"客户·何总": "决策人", "客户·潘财务": "影响人", "客户·金经理": "使用人"},
        [
            ("开场", [_filler("客户·金经理", 24), _filler("我方·经纪人戊", 27), _filler(COLLEAGUE, 2)]),
            ("复访", [_need("客户·潘财务", "budget"), _role("客户·潘财务", "infl_fin"),
                      _need("客户·金经理", "hr"), _role("客户·金经理", "use_ops")]),
            ("条款", [_need("客户·何总", "budget"), _role("客户·何总", "dm_final"), _amount("客户·何总", 175)]),
            ("后续", [_step("我方·经纪人戊", "quote"), _step("客户·潘财务", "confirm"),
                      _step("客户·金经理", "list")]),
        ], 4500,
    ))
    return plans


# --------------------------------------------------------------------------- #
# Plan -> document (text materialisation + label authoring)
# --------------------------------------------------------------------------- #
#: ``"customer"`` means "the recorder's counterpart"; ``"recorder"`` means our own
#: sales person; any other speaker name is used verbatim.
CUSTOMER_SPEAKER = "客户"


def _resolve_speaker(speaker: str, plan: DocumentPlan, recorder: str) -> str:
    """Map a planned speaker token to a concrete alias."""
    if speaker == "我方" or speaker == "recorder":
        return recorder
    if speaker == CUSTOMER_SPEAKER:
        for alias in plan.cast:
            if plan.cast[alias] == "对接人":
                return alias
        return next(iter(plan.cast))
    if speaker == "手写要点":
        return "手写要点"
    if speaker.startswith("我方·"):
        return speaker
    if speaker in plan.cast:
        return speaker
    raise KeyError(f"{plan.doc_id}: 未知说话人 {speaker!r}")


def _customer_first(plan: DocumentPlan) -> str:
    """The interlocutor whose role is 对接人 if there is one, else the first alias."""
    for alias, role in plan.cast.items():
        if role == "对接人":
            return alias
    return next(iter(plan.cast))


def _pad(text: str, target: int) -> str:
    """Tighten a filler sentence to ``target`` visible characters.

    Padding exists to reach a target *length*. Two writing rules keep every
    filler in a document distinct (a shared sentence would let a naive evidence
    check pass by luck):

    * the template's trailing punctuation is dropped, so a truncated sentence
      never ends in ``？。``;
    * when ``target`` is shorter than the sentence, the cut ends in ``、``
      instead of a full stop -- the extent of a real record is worth more than
      pretending the sentence is complete.
    """
    body = text.rstrip("。？！")
    if target <= 4:
        return body[:target]
    if len(body) <= target:
        return body + "。"
    return body[: target - 1] + "、"


def _filler_line(token: str, plan: DocumentPlan, recorder: str, idx: int, speaker: str, pad: int = 0) -> str:
    """Materialise one filler token for a given speaker.

    A filler whose scripted role is *our side* must not be delivered by the
    customer and vice versa: a customer saying "我们先把情况讲清楚" would make the
    extractor's owner-side rule fire on the wrong party. The template is therefore
    chosen from the side the speaker actually is on, and ``pad`` (the filler
    sequence position, not the target length) varies the tail clause so two turns
    built from one template never collapse into identical segments.
    """
    speaker_is_ours = speaker == recorder or speaker == COLLEAGUE or speaker.startswith("我方")
    side = "我方" if speaker_is_ours else "客户"
    pool = [item for item in FILLERS if item[0] == side]
    _role_tag, text = pool[(idx // 2) % len(pool)] if pool else FILLERS[idx % len(FILLERS)]
    text = text.replace("{rec}", recorder).replace("{org}", plan.org_alias)
    if pad:
        body = text.rstrip("。？！")
        if body.endswith(("，", "、")):
            body = body[:-1]
        tail = FILLER_TAILS[(pad * 7 + len(body)) % len(FILLER_TAILS)]
        text = f"{body}，{tail}"
    return text


def _note_filler(idx: int, pad: int = 0) -> str:
    """Materialise one handwritten-note filler (two short bullets, deterministic order)."""
    first = NOTE_FILLERS[idx % len(NOTE_FILLERS)]
    second = NOTE_FILLERS[(idx * 3 + 5 + pad * 7) % len(NOTE_FILLERS)]
    third = NOTE_FILLERS[(idx * 5 + 11 + pad * 3) % len(NOTE_FILLERS)]
    if second == first:
        second = NOTE_FILLERS[(idx * 3 + 6 + pad * 7) % len(NOTE_FILLERS)]
    if third in (first, second):
        third = NOTE_FILLERS[(idx * 5 + 12 + pad * 3) % len(NOTE_FILLERS)]
    return f"· {first}；{second}；{third}"


def _header(plan: DocumentPlan, recorder: str) -> str:
    """Title block of the record (identity fields only, all fictional)."""
    people = "、".join(f"{alias}（{role}）" for alias, role in plan.cast.items())
    return "\n".join(
        [
            f"{CATEGORY_HEADERS[plan.category]}",
            f"会员企业：{plan.org_alias}｜轮次：第 {plan.visit_round} 次｜记录人：{recorder}",
            f"在场：{people}",
            "",
        ]
    )


def _materialise_speaker(topic: str, seg: PlannedSegment, plan: DocumentPlan, recorder: str, variant: int = 0) -> str:
    """Turn a planned segment into its sentence, with the right speaker.

    ``variant`` is the segment's index inside its beat: it picks the sentence
    template, so two needs of the same type on one record read differently.
    """
    if seg.kind == "need":
        _need_type, phrases = NEED_REALISATIONS[seg.payload]
        phrase = phrases[variant % len(phrases)]
        templates = (
            f"我们最关心的是{phrase}，这次主要想把这个说清楚。",
            f"说实话我们卡在{phrase}上，想看看有没有更好的解法。",
            f"回到{phrase}这块，我们内部已经讨论过几轮了。",
            f"眼下最实际的问题是{phrase}，别的可以先放一放。",
            f"再补一句，{phrase}这条是这一轮绕不过去的。",
        )
        return templates[variant % len(templates)]
    if seg.kind == "role":
        _role_type, sentence = ROLE_REALISATIONS[seg.payload]
        return f"{sentence}。"
    if seg.kind == "step":
        owner, phrases = STEP_REALISATIONS[seg.payload]
        detail = _STEP_DETAILS[seg.payload]
        if owner == "我方":
            return f"那我这边{phrases[0]}{detail}。"
        return f"我们先{phrases[0]}{detail}，回头给到你们。"
    if seg.kind == "amount":
        return AMOUNT_SENTENCES[variant % len(AMOUNT_SENTENCES)].format(
            who=seg.speaker, what="年度空间费用", amount=seg.payload
        )
    if seg.kind == "violation":
        return VIOLATION_SENTENCES[1].format(who=seg.speaker, amount=seg.payload)
    if seg.kind == "handwritten":
        return "· " + seg.payload
    return _filler_line(seg.payload, plan, recorder, int(seg.payload), seg.speaker)


def _materialise_note(seg: PlannedSegment, plan: DocumentPlan) -> str:
    """Materialise a labelled segment in handwritten-notes voice (no speaker turns)."""
    if seg.kind == "need":
        _need_type, phrases = NEED_REALISATIONS[seg.payload]
        templates = (
            f"对方明确要的是{phrases[0]}，这条是硬需求",
            f"对方反复提{phrases[0]}，判断是这一轮的主诉求",
            f"记：对方关心{phrases[0]}，后面要落到方案里",
        )
        return "· " + templates[len(seg.payload) % len(templates)]
    if seg.kind == "role":
        _role_type, sentence = ROLE_REALISATIONS[seg.payload]
        return f"· 角色备注：{seg.speaker}——{sentence}"
    if seg.kind == "step":
        owner, phrases = STEP_REALISATIONS[seg.payload]
        detail = _STEP_DETAILS[seg.payload]
        if owner == "我方":
            return f"· 待办（我方）：{phrases[0]}{detail}"
        return f"· 待办（对方）：{phrases[0]}{detail}"
    if seg.kind in {"amount", "violation"}:
        return f"· 金额记录：{seg.payload}"
    return "· " + seg.payload


def build_document(plan: DocumentPlan) -> VisitDocument:
    """Materialise one plan into a :class:`VisitDocument` with authored labels."""
    recorder = RECORDERS[plan.doc_id]
    handwritten = plan.style == "handwritten_notes"
    lines: List[str] = []
    segments: List[Segment] = []
    gold_needs: List[GoldNeed] = []
    gold_roles: Dict[str, str] = {}
    gold_steps: List[GoldNextStep] = []
    violation_seqs: List[int] = []
    speaker_by_text: List[str] = []

    if not handwritten:
        lines.append(_header(plan, recorder).rstrip("\n"))

    def push(speaker: str, text: str) -> Segment:
        seg = Segment(seq=len(segments) + 1, speaker=speaker, text=text)
        segments.append(seg)
        speaker_by_text.append(speaker)
        return seg

    def push_filler(speaker: str, text: str) -> Segment:
        """Push a small-talk segment guaranteed to be unique inside the record.

        Uniqueness is not cosmetic: an evaluation set where a labelled segment's
        text is repeated by small talk would let a naive ``text in segment``
        evidence check pass without looking at the seq it cites.
        """
        seen = {seg.text for seg in segments}
        candidate = text
        extra = 0
        while candidate in seen:
            candidate = f"{text.rstrip('。')}（补充{extra + 1}）。"
            extra += 1
        return push(speaker, candidate)

    variant = 0
    for _topic, planned in plan.beats:
        for seg in planned:
            if seg.kind == "filler":
                continue
            if handwritten:
                push("手写要点", _materialise_note(seg, plan))
            elif seg.kind == "need":
                speaker = _resolve_speaker(CUSTOMER_SPEAKER, plan, recorder)
                push(speaker, _materialise_speaker(_topic, seg, plan, recorder, variant))
            elif seg.kind == "role":
                push(seg.speaker, _materialise_speaker(_topic, seg, plan, recorder, variant))
            elif seg.kind == "step":
                speaker = _resolve_speaker(seg.speaker, plan, recorder)
                push(speaker, _materialise_speaker(_topic, seg, plan, recorder, variant))
            elif seg.kind in {"amount", "violation"}:
                speaker = _resolve_speaker(seg.speaker, plan, recorder)
                line = _materialise_speaker(_topic, seg, plan, recorder, variant)
                line = line.replace(seg.speaker, speaker)
                created = push(speaker, line)
                if seg.kind == "violation":
                    violation_seqs.append(created.seq)
            else:  # pragma: no cover - plan bug
                raise ValueError(f"{plan.doc_id}: 未处理的 kind {seg.kind!r}")
            variant += 1

    # ---- pad with small talk until the target length is reached ---------- #
    if handwritten:
        pad_index = 0
        while len(lines) + sum(len(seg.text) + 1 for seg in segments) < plan.target_chars:
            token = (pad_index * 3 + plan.visit_round) % len(NOTE_FILLERS)
            pad = pad_index + plan.visit_round
            push_filler("手写要点", _note_filler(token, pad))
            pad_index += 1
    else:
        customer = _customer_first(plan)
        extra = next((a for a, r in plan.cast.items() if r in {"影响人", "使用人"}), "")
        turn = 0
        while len(lines) + sum(len(seg.text) + len(seg.speaker) + 3 for seg in segments) < plan.target_chars:
            speaker = customer if turn % 2 == 0 else (COLLEAGUE if turn % 6 == 3 else recorder)
            # (the filler pool is chosen from the speaker's side inside _filler_line)
            if extra and plan.doc_id in _EXTRA_CAST_NEEDED and turn % 8 == 5:
                speaker = extra
            token = (turn * 7 + plan.visit_round * 5) % len(FILLERS)
            pad = turn * 5 + plan.visit_round
            push_filler(speaker, _filler_line(str(token), plan, recorder, int(token), speaker, pad))
            turn += 1

    # ---- interpolate filler between beats (round-robin, deterministic) --- #
    if not handwritten:
        lines.extend(_render_transcript(segments, plan, recorder))
    else:
        lines.extend(seg.text for seg in segments)

    raw_text = "\n".join(lines).strip() + "\n"

    # ---- author the labels from the plan -------------------------------- #
    for (topic, planned), seq_segments in zip(plan.beats, _split_by_beat(plan, segments)):
        for seg, seg_obj in zip(planned, seq_segments):
            if seg.kind == "need":
                need_type = NEED_REALISATIONS[seg.payload][0]
                gold_needs.append(
                    GoldNeed(need_type=need_type, summary=_need_summary(seg.payload), evidence_seqs=[seg_obj.seq])
                )
            elif seg.kind == "role":
                role = ROLE_REALISATIONS[seg.payload][0]
                alias = seg.speaker
                if alias in gold_roles:
                    continue
                gold_roles[alias] = role
            elif seg.kind == "step":
                owner = STEP_REALISATIONS[seg.payload][0]
                gold_steps.append(
                    GoldNextStep(action=_step_action(seg.payload), owner_side=owner, evidence_seqs=[seg_obj.seq])
                )
    if handwritten:
        # On a notes record the labeller names people by their role in the plan.
        gold_roles = {f"要点·{alias}": role for alias, role in plan.cast.items()}
        assert all(role in {"决策人", "影响人", "使用人", "对接人"} for role in gold_roles.values())

    evidence_seqs: Set[int] = set()
    for need in gold_needs:
        evidence_seqs.update(need.evidence_seqs)
    for step in gold_steps:
        evidence_seqs.update(step.evidence_seqs)
    for alias in gold_roles:
        evidence_seqs.update(_role_evidence(alias, segments, speaker_by_text))

    notes = []
    if violation_seqs:
        notes.append("amount_violation=" + ",".join(str(seq) for seq in violation_seqs))
    notes.append(f"style={plan.style}")
    return VisitDocument(
        doc_id=plan.doc_id,
        category=plan.category,
        style=plan.style,
        title=plan.title,
        recorder=recorder,
        org_alias=plan.org_alias,
        visit_round=plan.visit_round,
        raw_text=raw_text,
        segments=segments,
        labels=GoldLabels(
            needs=gold_needs,
            decision_makers=[
                GoldDecisionMaker(name=alias, role=role, evidence_seqs=_role_evidence(alias, segments, speaker_by_text))
                for alias, role in gold_roles.items()
            ],
            next_steps=gold_steps,
            evidence_seqs=sorted(evidence_seqs),
        ),
        notes=" ".join(notes),
    )


#: Documents whose cast has a third person (used by the filler rotation).
_EXTRA_CAST_NEEDED: Set[str] = {"VM-004", "VM-008", "VM-021", "VM-024", "VM-026", "VM-030"}


def _need_summary(topic: str) -> str:
    return {
        "area": "需要可拆分的独立办公面积",
        "showroom": "需要路演 / 展示场地",
        "workshop": "需要工位与会议室组合",
        "meeting": "需要长期可订的会议室",
        "floor": "需要整层办公面积",
        "budget": "需要明确的年度预算与报价",
        "support": "需要合规 / 财税 / 法务服务",
        "affiliation": "需要属地落地与工商服务",
        "capital": "需要投融资对接",
        "channel": "需要客户 / 渠道资源对接",
        "supply": "需要供应链资源",
        "service": "需要会员服务对接人",
        "hr": "需要招聘与人事支持",
        "hc": "需要行业合作方介绍",
    }[topic]


def _step_action(topic: str) -> str:
    return {
        "pick": "安排候选时间",
        "quote": "发报价",
        "send": "发空间资料包",
        "prep": "准备排期方案",
        "intro": "介绍会员企业",
        "list": "提供人员名单",
        "show": "带团队参观",
        "visit": "确认到访动线",
        "confirm": "确认内部时间",
        "email": "发座位需求",
    }[topic]


def _role_evidence(alias: str, segments: Sequence[Segment], speaker_by_text: Sequence[str]) -> List[int]:
    """Every segment spoken by ``alias`` (or, for notes labels, every note segment)."""
    if alias.startswith("要点·"):
        return [seg.seq for seg in segments if seg.speaker == "手写要点"][:1] or [1]
    return [seg.seq for seg, speaker in zip(segments, speaker_by_text) if speaker == alias][:1] or [1]


def _render_transcript(segments: Sequence[Segment], plan: DocumentPlan, recorder: str) -> List[str]:
    """Render segments as ``speaker：text`` lines with small-talk interludes."""
    out: List[str] = []
    customer = _customer_first(plan)
    seen = {seg.text for seg in segments}
    for index, seg in enumerate(segments, 1):
        if index % 5 == 0:
            token = (index * 7 + plan.visit_round) % len(FILLERS)
            speaker = customer if index % 10 == 0 else recorder
            pad = index + plan.visit_round
            text = _filler_line(str(token), plan, recorder, int(token), speaker, pad)
            extra = 0
            while text in seen:
                text = f"{text.rstrip('。')}（插话{extra + 1}）。"
                extra += 1
            seen.add(text)
            out.append(f"{speaker}：{text}")
        out.append(f"{seg.speaker}：{seg.text}")
    return out


def _split_by_beat(plan: DocumentPlan, segments: Sequence[Segment]) -> List[List[Segment]]:
    """Group the materialised labelled segments back per beat (filler excluded)."""
    labelled_counts = [
        sum(1 for seg in planned if seg.kind not in {"filler"})
        for _topic, planned in plan.beats
    ]
    groups: List[List[Segment]] = []
    cursor = 0
    for count in labelled_counts:
        groups.append(list(segments[cursor:cursor + count]))
        cursor += count
    return groups


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the evaluation set; print the measured composition."""
    parser = argparse.ArgumentParser(description="生成 visit_minutes 虚构评测集（JSONL）")
    parser.add_argument(
        "--out",
        default=str(SOLUTION_ROOT / "fixtures" / "eval_set" / "visit_minutes.jsonl"),
        help="输出路径",
    )
    parser.add_argument("--seed", type=int, default=20261213, help="随机种子（默认 20261213）")
    args = parser.parse_args(argv)
    random.seed(args.seed)  # noqa: S311 - reproducibility only, not cryptography
    docs = [build_document(plan) for plan in _plans()]
    from schema_expectations import build_expectations  # local import: sibling script

    expectations = build_expectations()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for doc in docs:
        payload = doc.model_dump()
        lines.append(json.dumps({"kind": "document", **payload}, ensure_ascii=False, sort_keys=True))
    for exp in expectations:
        lines.append(json.dumps({"kind": "schema_expectation", **exp.model_dump()}, ensure_ascii=False, sort_keys=True))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    from app.modules.sai.eval.loader import check_layout, load_eval_set

    loaded_docs, loaded_exp = load_eval_set(out)
    layout = check_layout(loaded_docs, loaded_exp)
    print(
        json.dumps(
            {
                "out": str(out),
                "docs": layout.total_docs,
                "by_category": layout.by_category,
                "handwritten": layout.handwritten,
                "over_chunk_threshold": layout.over_threshold,
                "min_chars": layout.min_chars,
                "max_chars": layout.max_chars,
                "schema_expectations": layout.schema_expectations,
                "layout_ok": layout.ok,
                "problems": layout.problems,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if layout.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AMOUNT_SENTENCES",
    "CATEGORY_HEADERS",
    "COLLEAGUE",
    "CUSTOMER_SPEAKER",
    "DocumentPlan",
    "FILLERS",
    "NEED_REALISATIONS",
    "NOTE_FILLERS",
    "PlannedSegment",
    "RECORDERS",
    "ROLE_REALISATIONS",
    "STEP_REALISATIONS",
    "VIOLATION_SENTENCES",
    "build_document",
    "main",
    "_plans",
]
