"""JSONL schema for the ``visit_minutes`` evaluation set (pydantic v2).

Two document kinds share one file, one JSON object per line, distinguished by
``kind``:

* ``"document"`` -- the **input**: a fictional visit record (transcript or
  handwritten-notes style) plus its ``segments`` (the only unit that labels may
  reference) and its human labels (gold).
* ``"schema_expectation"`` -- a **planted-defect sample**: a raw extractor output
  that is *expected* to fail schema validation, so the reported "Schema 通过率"
  cannot be proxied by "the rule extractor always emits the right shape".

Sample annotation only. Labels are authored with the document (see
``tools/make_eval_set.py``); the code under test never derives them.
"""

from __future__ import annotations

import hashlib
from typing import ClassVar, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

#: The three visit categories and the required counts (10 each).
CATEGORIES: tuple[str, ...] = ("首次拜访", "需求沟通", "带看与复访")
CATEGORY_QUOTA: dict[str, int] = {name: 10 for name in CATEGORIES}

#: Transcript length window mandated by the task description.
MIN_TRANSCRIPT_CHARS = 1500
MAX_TRANSCRIPT_CHARS = 12000

#: A record longer than this is split when the "chunked" path runs.
CHUNK_THRESHOLD_CHARS = 4000
#: Maximum size of one chunk on the chunked path.
CHUNK_SIZE_CHARS = 2500

#: Enumerated uncertainty marker used both by the gold labels and by extractor
#: output ("经纪人推断，客户未确认").
UNSURE = "待确认"


class EvalSchemaError(ValueError):
    """Raised when a document violates the evaluation-set contract."""


class Segment(BaseModel):
    """One addressable slice of the input text (the unit of evidence)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(ge=1, description="1-based sequence number, unique per document")
    speaker: str = Field(min_length=1, max_length=32)
    text: str = Field(min_length=1)


class GoldNeed(BaseModel):
    """A human-labelled customer need."""

    model_config = ConfigDict(extra="forbid")

    need_type: Literal["场地", "价格", "服务", "资源对接", "其他"]
    summary: str = Field(min_length=2, max_length=120)
    evidence_seqs: List[int] = Field(min_length=1)


class GoldDecisionMaker(BaseModel):
    """A human-labelled decision maker with the role the platform taxonomy uses."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=32)
    role: Literal["决策人", "影响人", "使用人", "对接人", UNSURE]
    evidence_seqs: List[int] = Field(min_length=1)


class GoldNextStep(BaseModel):
    """A human-labelled next step and whose side owns it."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=2, max_length=120)
    owner_side: Literal["客户方", "我方"]
    evidence_seqs: List[int] = Field(min_length=1)


class GoldLabels(BaseModel):
    """The human-authored gold answer for one document."""

    model_config = ConfigDict(extra="forbid")

    needs: List[GoldNeed] = Field(min_length=1)
    #: At least one person; the *document-level* rule "every record names >= 2
    #: decision makers" is enforced in :meth:`VisitDocument._check_contract` and in
    #: :func:`app.modules.sai.eval.loader.check_layout`, because that is a property
    #: of the evaluation set, not of the metric's input type.
    decision_makers: List[GoldDecisionMaker] = Field(min_length=1)
    next_steps: List[GoldNextStep] = Field(min_length=1)
    evidence_seqs: List[int] = Field(min_length=1)


class VisitDocument(BaseModel):
    """One fictional visit record: input + segments + gold labels."""

    model_config = ConfigDict(extra="forbid")

    kind: ClassVar[Literal["document"]] = "document"

    doc_id: str = Field(pattern=r"^VM-\d{3}$")
    category: Literal["首次拜访", "需求沟通", "带看与复访"]
    style: Literal["transcript", "handwritten_notes"]
    title: str = Field(min_length=2, max_length=60)
    #: Fictional employee who owns the record; never a real person.
    recorder: str = Field(min_length=1, max_length=32)
    #: Fictional member company (all names are invented, see fixtures README).
    org_alias: str = Field(min_length=1, max_length=32)
    visit_round: int = Field(ge=1, le=6)
    raw_text: str
    segments: List[Segment] = Field(min_length=3)
    labels: GoldLabels
    notes: str = ""

    # -- derived helpers -------------------------------------------------- #
    @property
    def transcript_chars(self) -> int:
        """Number of characters in the raw input (``len(raw_text)``)."""
        return len(self.raw_text)

    @property
    def exceeds_chunk_threshold(self) -> bool:
        """True when this record is split on the chunked path."""
        return self.transcript_chars > CHUNK_THRESHOLD_CHARS

    @property
    def segment_map(self) -> dict[int, Segment]:
        """``{seq: segment}`` for evidence checks."""
        return {seg.seq: seg for seg in self.segments}

    @property
    def sha256(self) -> str:
        """Content hash of ``raw_text`` (stable, used by the loader report)."""
        return hashlib.sha256(self.raw_text.encode("utf-8")).hexdigest()

    # -- contract checks --------------------------------------------------- #
    @model_validator(mode="after")
    def _check_contract(self) -> "VisitDocument":
        """Enforce the distribution / evidence contract that the loader relies on."""
        if not (MIN_TRANSCRIPT_CHARS <= len(self.raw_text) <= MAX_TRANSCRIPT_CHARS):
            raise EvalSchemaError(
                f"{self.doc_id}: 转写长度 {len(self.raw_text)} 不在 "
                f"{MIN_TRANSCRIPT_CHARS}-{MAX_TRANSCRIPT_CHARS} 之间"
            )
        seqs = [seg.seq for seg in self.segments]
        if seqs != list(range(1, len(seqs) + 1)):
            raise EvalSchemaError(f"{self.doc_id}: segments 的 seq 必须是从 1 开始的连续整数")
        known = set(seqs)
        for label_group in ("needs", "decision_makers", "next_steps"):
            for item in getattr(self.labels, label_group):
                unknown = sorted(set(item.evidence_seqs) - known)
                if unknown:
                    raise EvalSchemaError(
                        f"{self.doc_id}: labels.{label_group} 引用了不存在的分段 {unknown}"
                    )
        if len(self.labels.decision_makers) < 2:
            raise EvalSchemaError(
                f"{self.doc_id}: 每份文档至少要标注 2 位决策人，实测 {len(self.labels.decision_makers)}"
            )
        unknown_top = sorted(set(self.labels.evidence_seqs) - known)
        if unknown_top:
            raise EvalSchemaError(f"{self.doc_id}: labels.evidence_seqs 引用了不存在的分段 {unknown_top}")
        union = {seq for item in self.labels.needs for seq in item.evidence_seqs}
        union |= {seq for item in self.labels.decision_makers for seq in item.evidence_seqs}
        union |= {seq for item in self.labels.next_steps for seq in item.evidence_seqs}
        if not union.issubset(set(self.labels.evidence_seqs)):
            missing = sorted(union - set(self.labels.evidence_seqs))
            raise EvalSchemaError(f"{self.doc_id}: labels.evidence_seqs 缺少条目证据分段 {missing}")
        if self.style == "handwritten_notes":
            speakers = {seg.speaker for seg in self.segments}
            if not speakers.issubset({"手写要点"}):
                raise EvalSchemaError(f"{self.doc_id}: 手写要点样式不得出现对话说话人 {sorted(speakers)}")
        elif len({seg.speaker for seg in self.segments}) < 2:
            raise EvalSchemaError(f"{self.doc_id}: 转写样式的对话至少要有两个说话人")
        return self


class SchemaExpectation(BaseModel):
    """A raw extractor output whose schema validity is a *planted* label."""

    model_config = ConfigDict(extra="forbid")

    kind: ClassVar[Literal["schema_expectation"]] = "schema_expectation"

    doc_id: str = Field(pattern=r"^VM-\d{3}$")
    expect_valid: bool
    defect: Optional[str] = None
    payload: dict

    @model_validator(mode="after")
    def _check_expectation(self) -> "SchemaExpectation":
        if not self.expect_valid and not self.defect:
            raise EvalSchemaError(f"{self.doc_id}: expect_valid=false 时必须写明 defect")
        if self.expect_valid and self.defect:
            raise EvalSchemaError(f"{self.doc_id}: expect_valid=true 时不应带 defect")
        return self


#: Extractor output schemas (the "Schema 通过率" subject) -----------------------
class OutNeed(BaseModel):
    """One need emitted by an extractor."""

    model_config = ConfigDict(extra="forbid")

    need_type: Literal["场地", "价格", "服务", "资源对接", "其他"]
    summary: str = Field(min_length=1, max_length=120)
    evidence_seqs: List[int] = Field(min_length=1)


class OutDecisionMaker(BaseModel):
    """One decision maker emitted by an extractor."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=32)
    role: Literal["决策人", "影响人", "使用人", "对接人", UNSURE]
    evidence_seqs: List[int] = Field(min_length=1)


class OutNextStep(BaseModel):
    """One next step emitted by an extractor."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1, max_length=120)
    owner_side: Literal["客户方", "我方"]
    evidence_seqs: List[int] = Field(min_length=1)


class OutAmount(BaseModel):
    """One monetary amount found in the record (already redacted, no raw digits).

    ``amount_cents`` is a **strict** int: the platform stores money as integer 分,
    and pydantic's lax mode would silently accept ``15000.0`` (a 万元 value written
    into the 分 field) by truncating it. That silent coercion is exactly the class
    of defect the planted schema-expectation samples are there to catch, so the
    schema refuses it instead of hiding it.
    """

    model_config = ConfigDict(extra="forbid")

    raw: str
    amount_cents: StrictInt = Field(ge=0)
    unit: Literal["元", "万元"]
    redacted: str
    intercepted: bool
    hard_bound_violation: bool
    evidence_seqs: List[int] = Field(min_length=1)


class ExtractOut(BaseModel):
    """The structured result an extractor must produce (validated by the harness)."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    category: Literal["首次拜访", "需求沟通", "带看与复访"]
    needs: List[OutNeed]
    decision_makers: List[OutDecisionMaker]
    next_steps: List[OutNextStep]
    amounts: List[OutAmount]
    #: Seqs the extractor actually cites anywhere in its output.
    evidence_seqs: List[int]
    path: Literal["unchunked", "chunked"]


__all__ = [
    "CATEGORIES",
    "CATEGORY_QUOTA",
    "CHUNK_SIZE_CHARS",
    "CHUNK_THRESHOLD_CHARS",
    "EvalSchemaError",
    "ExtractOut",
    "GoldDecisionMaker",
    "GoldLabels",
    "GoldNeed",
    "GoldNextStep",
    "MAX_TRANSCRIPT_CHARS",
    "MIN_TRANSCRIPT_CHARS",
    "OutAmount",
    "OutDecisionMaker",
    "OutNeed",
    "OutNextStep",
    "SchemaExpectation",
    "Segment",
    "UNSURE",
    "VisitDocument",
]
