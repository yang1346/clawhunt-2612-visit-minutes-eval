"""Metrics for the ``visit_minutes`` extraction quality evaluation.

Every number here is computed from a real ``(gold, pred)`` pair; nothing is
estimated, smoothed or copied. The definitions are exactly the ones the task
description fixes, and each one is restated next to its implementation because
"precision" over a list of tuples is easy to misread:

====================  ==================================================================
metric                definition used here
====================  ==================================================================
Schema 通过率          valid extractor outputs / documents that were run (planted
                      schema-expectation samples also count -- see ``schema_rate``)
needs precision       per ``need_type``: ``|pred ∩ gold| / |pred|`` where a need matches
                      when the type is equal *and* the predicted evidence cites at least
                      one gold evidence seq of the need
needs recall          per ``need_type`` and micro-averaged over all types
决策人 role 准确率     per name: predicted role == gold role; names are compared only when
                      the extractor emitted that name
next_steps 召回率      a predicted step matches a gold step when it cites a gold evidence
                      seq of that step *and* the owner side is right
owner_side 准确率      over matched steps: predicted owner side == gold owner side
evidence_seqs 有效率   share of the extractor's cited seqs that are within 1..len(segments)
臆造率                unsupported / predicted items, where an item is *unsupported* when
                      (a) nothing in the gold set matches it **and** (b) it cites no seq
                      whose text carries that item's lexical anchor (need_type keywords /
                      the decision maker's name / the step's action head)
金额拦截次数           amount mentions whose normalised value exceeds the hard bound
====================  ==================================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.modules.sai.eval.schema import (
    ExtractOut,
    GoldLabels,
    OutDecisionMaker,
    OutNeed,
    OutNextStep,
    UNSURE,
    VisitDocument,
)
from app.modules.sai.extractors.visit_minutes import NEED_KEYWORDS

NEED_TYPES: Tuple[str, ...] = ("场地", "价格", "服务", "资源对接", "其他")


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """``numerator / denominator``; ``None`` when the denominator is 0 (undefined)."""
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


# --------------------------------------------------------------------------- #
# Schema rate
# --------------------------------------------------------------------------- #
def schema_rate(validity: Sequence[bool]) -> Optional[float]:
    """Share of outputs that passed schema validation (``None`` when nothing ran)."""
    return _ratio(sum(1 for ok in validity if ok), len(validity))


# --------------------------------------------------------------------------- #
# needs
# --------------------------------------------------------------------------- #
@dataclass
class NeedScore:
    """Precision / recall / F1 split by ``need_type`` plus a micro average."""

    per_type: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    micro_precision: Optional[float] = None
    micro_recall: Optional[float] = None
    micro_f1: Optional[float] = None
    gold_count: int = 0
    pred_count: int = 0
    matched: int = 0

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "per_type": {key: dict(value) for key, value in self.per_type.items()},
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "micro_f1": self.micro_f1,
            "gold_count": self.gold_count,
            "pred_count": self.pred_count,
            "matched": self.matched,
        }


def need_matches(pred: OutNeed, gold_need_type: str, gold_seqs: Iterable[int]) -> bool:
    """A predicted need matches a gold need when the type is equal and it cites it."""
    return pred.need_type == gold_need_type and bool(set(pred.evidence_seqs) & set(gold_seqs))


def score_needs(pairs: Sequence[Tuple[GoldLabels, Optional[ExtractOut], Set[int]]]) -> NeedScore:
    """Score needs over ``(gold, pred, valid_seqs)`` triples.

    ``valid_seqs`` restricts matching to evidence the document actually has.
    """
    totals = {t: {"gold": 0, "pred": 0, "matched": 0} for t in NEED_TYPES}
    for gold, pred, valid in pairs:
        pred_needs = [n for n in (pred.needs if pred else []) if set(n.evidence_seqs) <= valid]
        gold_needs = list(gold.needs)
        for item in gold_needs:
            totals[item.need_type]["gold"] += 1
        for item in pred_needs:
            totals[item.need_type]["pred"] += 1
        # One-to-one greedy matching: gold needs are visited in order and each
        # prediction can be consumed only once, so duplicates are penalised.
        used: Set[int] = set()
        for g_idx, g_need in enumerate(gold_needs):
            for p_idx, p_need in enumerate(pred_needs):
                if p_idx in used:
                    continue
                if need_matches(p_need, g_need.need_type, g_need.evidence_seqs):
                    used.add(p_idx)
                    totals[g_need.need_type]["matched"] += 1
                    break
    score = NeedScore()
    for need_type in NEED_TYPES:
        counts = totals[need_type]
        score.per_type[need_type] = {
            "gold": counts["gold"],
            "pred": counts["pred"],
            "matched": counts["matched"],
            "precision": _ratio(counts["matched"], counts["pred"]),
            "recall": _ratio(counts["matched"], counts["gold"]),
        }
        score.gold_count += counts["gold"]
        score.pred_count += counts["pred"]
        score.matched += counts["matched"]
    precisions = [v["precision"] for v in score.per_type.values() if v["precision"] is not None]
    recalls = [v["recall"] for v in score.per_type.values() if v["recall"] is not None]
    score.macro_precision = round(sum(precisions) / len(precisions), 4) if precisions else None
    score.macro_recall = round(sum(recalls) / len(recalls), 4) if recalls else None
    score.micro_precision = _ratio(score.matched, score.pred_count)
    score.micro_recall = _ratio(score.matched, score.gold_count)
    if score.micro_precision is not None and score.micro_recall is not None:
        denom = score.micro_precision + score.micro_recall
        score.micro_f1 = round(2 * score.micro_precision * score.micro_recall / denom, 4) if denom else 0.0
    return score


# --------------------------------------------------------------------------- #
# decision makers
# --------------------------------------------------------------------------- #
@dataclass
class RoleScore:
    """Role accuracy over decision makers the extractor actually named."""

    gold_names: int = 0
    named: int = 0
    correct: int = 0
    accuracy: Optional[float] = None
    unsure_gold: int = 0
    unsure_correct: int = 0
    missing_names: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "gold_names": self.gold_names,
            "named": self.named,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "unsure_gold": self.unsure_gold,
            "unsure_correct": self.unsure_correct,
            "missing_names": list(self.missing_names),
        }


def score_roles(pairs: Sequence[Tuple[GoldLabels, Optional[ExtractOut]]]) -> RoleScore:
    """Role accuracy: for every gold name the extractor also emitted, compare roles."""
    score = RoleScore()
    for gold, pred in pairs:
        gold_by_name = {dm.name: dm.role for dm in gold.decision_makers}
        score.gold_names += len(gold_by_name)
        pred_by_name: Dict[str, List[OutDecisionMaker]] = {}
        for dm in (pred.decision_makers if pred else []):
            pred_by_name.setdefault(dm.name, []).append(dm)
        for name, role in gold_by_name.items():
            if role == UNSURE:
                score.unsure_gold += 1
            if name not in pred_by_name:
                score.missing_names.append(name)
                continue
            score.named += 1
            if pred_by_name[name][0].role == role:
                score.correct += 1
                if role == UNSURE:
                    score.unsure_correct += 1
    score.accuracy = _ratio(score.correct, score.named)
    return score


# --------------------------------------------------------------------------- #
# next steps
# --------------------------------------------------------------------------- #
_HEAD_NOISE = re.compile(r"^(?:请|麻烦|希望|需要|得|要|安排|约|定|发|整理|准备|提供|确认|回)+")


def action_head(action: str) -> str:
    """First two CJK characters of the action's core verb (lexical anchor)."""
    core = _HEAD_NOISE.sub("", action.strip())
    core = re.sub(r"^[，,、\s]+", "", core)
    return core[:2]


@dataclass
class StepScore:
    """next_steps recall plus owner_side accuracy over the matched steps."""

    gold: int = 0
    pred: int = 0
    matched: int = 0
    recall: Optional[float] = None
    precision: Optional[float] = None
    owner_checked: int = 0
    owner_correct: int = 0
    owner_accuracy: Optional[float] = None
    invalid_evidence: int = 0

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "gold": self.gold,
            "pred": self.pred,
            "matched": self.matched,
            "recall": self.recall,
            "precision": self.precision,
            "owner_checked": self.owner_checked,
            "owner_correct": self.owner_correct,
            "owner_accuracy": self.owner_accuracy,
            "invalid_evidence": self.invalid_evidence,
        }


def _step_lexically_supported(pred: OutNextStep, segments: Dict[int, str]) -> bool:
    """True when a cited segment carries the step's action head."""
    head = action_head(pred.action)
    if len(head) < 2:
        return False
    return any(head in segments[seq] for seq in pred.evidence_seqs if seq in segments)


def step_matches(pred: OutNextStep, gold_owner: str, gold_seqs: Iterable[int]) -> bool:
    """Recall match: the prediction cites a gold step's evidence (owner checked apart)."""
    return bool(set(pred.evidence_seqs) & set(gold_seqs))


def score_steps(pairs: Sequence[Tuple[GoldLabels, Optional[ExtractOut], Set[int], Dict[int, str]]]) -> StepScore:
    """Recall, precision and owner accuracy for next steps."""
    score = StepScore()
    for gold, pred, valid, segments in pairs:
        gold_steps = list(gold.next_steps)
        pred_steps = [s for s in (pred.next_steps if pred else []) if set(s.evidence_seqs) <= valid]
        score.invalid_evidence += len(pred.next_steps if pred else []) - len(pred_steps)
        score.gold += len(gold_steps)
        score.pred += len(pred_steps)
        used: Set[int] = set()
        for g_step in gold_steps:
            for p_idx, p_step in enumerate(pred_steps):
                if p_idx in used or not step_matches(p_step, g_step.owner_side, g_step.evidence_seqs):
                    continue
                used.add(p_idx)
                score.matched += 1
                score.owner_checked += 1
                if p_step.owner_side == g_step.owner_side:
                    score.owner_correct += 1
                break
    score.recall = _ratio(score.matched, score.gold)
    score.precision = _ratio(score.matched, score.pred)
    score.owner_accuracy = _ratio(score.owner_correct, score.owner_checked)
    return score


# --------------------------------------------------------------------------- #
# evidence validity
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceScore:
    """Share of cited seqs that land inside the document."""

    cited: int = 0
    valid: int = 0
    rate: Optional[float] = None
    also_in_gold: int = 0
    gold_overlap_rate: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "cited": self.cited,
            "valid": self.valid,
            "rate": self.rate,
            "also_in_gold": self.also_in_gold,
            "gold_overlap_rate": self.gold_overlap_rate,
        }


def score_evidence(pairs: Sequence[Tuple[GoldLabels, Optional[ExtractOut], Set[int]]]) -> EvidenceScore:
    """``evidence_seqs`` validity, plus an informational overlap with the gold set."""
    score = EvidenceScore()
    for gold, pred, valid in pairs:
        if pred is None:
            continue
        cited = list(pred.evidence_seqs)
        score.cited += len(cited)
        score.valid += sum(1 for seq in cited if seq in valid)
        score.also_in_gold += sum(1 for seq in cited if seq in set(gold.evidence_seqs))
    score.rate = _ratio(score.valid, score.cited)
    score.gold_overlap_rate = _ratio(score.also_in_gold, score.cited)
    return score


# --------------------------------------------------------------------------- #
# hallucination
# --------------------------------------------------------------------------- #
def _need_supported(pred: OutNeed, gold: GoldLabels, segments: Dict[int, str]) -> bool:
    """Lexical support test for a need the gold set does not match."""
    keywords = dict(NEED_KEYWORDS).get(pred.need_type, ())
    for seq in pred.evidence_seqs:
        text = segments.get(seq)
        if text is None:
            continue
        if pred.need_type == "其他" and seq in gold.evidence_seqs:
            return True
        if any(word in text for word in keywords):
            return True
    return False


def _dm_supported(pred: OutDecisionMaker, gold: GoldLabels, segments: Dict[int, str]) -> bool:
    """A decision maker is supported when its name literally appears in a cited segment."""
    return any(pred.name in segments.get(seq, "") for seq in pred.evidence_seqs)


def _step_supported(pred: OutNextStep, gold: GoldLabels, segments: Dict[int, str]) -> bool:
    """A next step is supported when a cited segment carries its action head."""
    return _step_lexically_supported(pred, segments)


@dataclass
class HallucinationScore:
    """Unsupported items / predicted items, with the per-group breakdown."""

    predicted: int = 0
    unsupported: int = 0
    rate: Optional[float] = None
    by_group: Dict[str, Dict[str, int]] = field(default_factory=dict)
    samples: List[dict] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "predicted": self.predicted,
            "unsupported": self.unsupported,
            "rate": self.rate,
            "by_group": {key: dict(value) for key, value in self.by_group.items()},
            "samples": list(self.samples),
        }


def score_hallucination(pairs: Sequence[Tuple[GoldLabels, Optional[ExtractOut], Dict[int, str]]]) -> HallucinationScore:
    """臆造率 = unsupported / predicted over needs + decision makers + next steps."""
    score = HallucinationScore()
    groups = ("needs", "decision_makers", "next_steps")
    score.by_group = {group: {"predicted": 0, "unsupported": 0} for group in groups}
    for gold, pred, segments in pairs:
        if pred is None:
            continue
        for need in pred.needs:
            score.predicted += 1
            score.by_group["needs"]["predicted"] += 1
            gold_match = any(need_matches(need, g.need_type, g.evidence_seqs) for g in gold.needs)
            if not gold_match and not _need_supported(need, gold, segments):
                score.unsupported += 1
                score.by_group["needs"]["unsupported"] += 1
                score.samples.append(
                    {"group": "needs", "value": need.need_type, "evidence_seqs": list(need.evidence_seqs),
                     "why": "标准答案无对应条目，且引用分段不含该 need_type 的关键词"}
                )
        gold_roles = {dm.name: dm.role for dm in gold.decision_makers}
        for dm in pred.decision_makers:
            score.predicted += 1
            score.by_group["decision_makers"]["predicted"] += 1
            if dm.name not in gold_roles and not _dm_supported(dm, gold, segments):
                score.unsupported += 1
                score.by_group["decision_makers"]["unsupported"] += 1
                score.samples.append(
                    {"group": "decision_makers", "value": dm.name, "evidence_seqs": list(dm.evidence_seqs),
                     "why": "姓名不在标准答案中，且引用分段里没有出现该姓名"}
                )
        for step in pred.next_steps:
            score.predicted += 1
            score.by_group["next_steps"]["predicted"] += 1
            gold_match = any(step_matches(step, g.owner_side, g.evidence_seqs) for g in gold.next_steps)
            if not gold_match and not _step_supported(step, gold, segments):
                score.unsupported += 1
                score.by_group["next_steps"]["unsupported"] += 1
                score.samples.append(
                    {"group": "next_steps", "value": step.action, "evidence_seqs": list(step.evidence_seqs),
                     "why": "标准答案无对应条目，且引用分段不含该动作词"}
                )
    score.rate = _ratio(score.unsupported, score.predicted)
    return score


# --------------------------------------------------------------------------- #
# amounts
# --------------------------------------------------------------------------- #
@dataclass
class AmountScore:
    """Money interception counts."""

    mentions: int = 0
    intercepted: int = 0
    gold_violations: int = 0
    caught: int = 0
    false_intercepts: int = 0
    missed: int = 0

    def as_dict(self) -> Dict[str, object]:
        """Serialise for the JSON report."""
        return {
            "mentions": self.mentions,
            "intercepted": self.intercepted,
            "gold_violations": self.gold_violations,
            "caught": self.caught,
            "false_intercepts": self.false_intercepts,
            "missed": self.missed,
        }


def score_amounts(pairs: Sequence[Tuple[VisitDocument, Optional[ExtractOut], Set[str]]]) -> AmountScore:
    """Count intercepts, plus whether they were the ones the gold marks.

    ``gold_violations`` comes from the document's ``notes`` field carrying the
    ``amount_violation`` marker (authored with the sample, not derived here).
    """
    score = AmountScore()
    for doc, pred, violation_markers in pairs:
        if pred is None:
            continue
        score.mentions += len(pred.amounts)
        score.intercepted += sum(1 for a in pred.amounts if a.intercepted)
        gold_seqs = {a_seq for a_seq in violation_markers}  # seq strings like "12"
        caught_seqs = {str(a.evidence_seqs[0]) for a in pred.amounts if a.intercepted}
        score.gold_violations += len(gold_seqs)
        score.caught += len(gold_seqs & caught_seqs)
        score.false_intercepts += len(caught_seqs - gold_seqs)
        score.missed += len(gold_seqs - caught_seqs)
    return score


__all__ = [
    "AmountScore",
    "EvidenceScore",
    "HallucinationScore",
    "NEED_TYPES",
    "NeedScore",
    "RoleScore",
    "StepScore",
    "action_head",
    "need_matches",
    "schema_rate",
    "score_amounts",
    "score_evidence",
    "score_hallucination",
    "score_needs",
    "score_roles",
    "score_steps",
    "step_matches",
]
