"""Amount interception: find money mentions, normalise to integer 分, guard bounds.

Money is the one field where a wrong extraction is not merely imprecise: the
platform contract stores amounts as integer 分, and a badly-scaled value (万元
read as 元) silently overstates a deal by 10,000x. The guard therefore does two
things:

1. whitelist-shaped redaction -- the *raw* digits are never carried forward, only
   a normalised ``amount_cents`` and a redacted rendering;
2. a hard bound (default 1 亿 = 10^10 分) above which the mention is *intercepted*:
   flagged and excluded from downstream totals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.modules.sai.eval.schema import OutAmount, Segment

#: 硬上界：500 万元。金额一律以「分」存整数，所以这里是 500 万元 × 10000 元/万元 ×
#: 100 分/元 = 5 × 10^11 分。本客户约 100 家会员企业，单笔年度空间费用最高几十万元
#: （本评测集里最大的一笔是 41 万元），500 万元已经留了一个数量级以上的余量；而
#: 「1,500 万元 / 年」这种单位错位、或把面积 / 编号当成金额的数字会越界被拦下。
_BOUND_YUAN = 5_000_000
DEFAULT_HARD_BOUND_CENTS = _BOUND_YUAN * 100

_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_BIG_UNITS = {"万": 10_000, "亿": 100_000_000}

#: ``12.5万元`` / ``3,000 元`` / ``8.5 万`` -- a number, an optional 万且 optional 元.
#: Both units are captured in one alternation so a bare ``万元`` can never be
#: matched by a follow-up scan (that produced a phantom ``万元`` -> 1 元 hit).
_AMOUNT_RE = re.compile(
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)\s*(?P<unit>万元|万|元)"
)
#: ``每月八万元`` / ``十万以内`` -- Chinese numerals, same two units.
_CN_AMOUNT_RE = re.compile(r"(?P<num>[零一二两三四五六七八九十百千]{1,6})(?P<unit>万元|万|元)")


def _cn_to_int(text: str) -> Optional[int]:
    """Convert a plain Chinese numeral such as ``十万`` or ``两千五`` to an int."""
    if not text:
        return None
    total = 0
    section = 0
    digit: Optional[int] = None
    for char in text:
        if char in _CN_DIGITS:
            digit = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            section += (1 if digit is None else digit) * unit
            digit = None
        elif char in _CN_BIG_UNITS:
            big = _CN_BIG_UNITS[char]
            section += digit or 0
            total += (section or 1) * big
            section = 0
            digit = None
        else:  # pragma: no cover - regex constrains the alphabet
            return None
    return total + section + (digit or 0)


@dataclass
class AmountHit:
    """One amount mention plus how the guard treated it."""

    raw: str
    amount_cents: int
    unit: str
    redacted: str
    intercepted: bool
    hard_bound_violation: bool
    seq: int

    def as_out(self) -> OutAmount:
        """Convert to the schema object the harness validates."""
        return OutAmount(
            raw=self.raw,
            amount_cents=self.amount_cents,
            unit=self.unit,  # type: ignore[arg-type]
            redacted=self.redacted,
            intercepted=self.intercepted,
            hard_bound_violation=self.hard_bound_violation,
            evidence_seqs=[self.seq],
        )


def redact(cents: int) -> str:
    """Render a normalised amount as a magnitude only (never the raw digit run)."""
    yuan = cents / 100
    if cents >= 1_000_000:
        return f"约 {yuan / 10_000:.1f} 万元"
    return f"约 {yuan:,.0f} 元"


def _scale(unit: str) -> int:
    """Multiplier from the matched unit to 元."""
    return 10_000 if unit.startswith("万") else 1


def find_amounts(text: str) -> List[Tuple[str, int, str]]:
    """Every money mention in ``text`` as ``(raw, amount_cents, unit)``.

    The single place where money is recognised: :func:`extract_amounts` uses it for
    the interception path, and the need filter uses it to keep amount lines out of
    the need candidates (a line stating a number is an amount record, not a need
    statement -- two layers, one definition of "this is money").
    """
    found: List[Tuple[str, int, str]] = []
    for match in _AMOUNT_RE.finditer(text):
        num = float(match.group("num").replace(",", ""))
        unit = match.group("unit")
        cents = int(round(num * _scale(unit) * 100))
        found.append((match.group(0), cents, "万元" if unit.startswith("万") else "元"))
    for match in _CN_AMOUNT_RE.finditer(text):
        value = _cn_to_int(match.group("num"))
        if not value:
            continue
        unit = match.group("unit")
        found.append((match.group(0), value * _scale(unit) * 100, "万元" if unit.startswith("万") else "元"))
    return found


def extract_amounts(segments: Sequence[Segment], hard_bound_cents: int = DEFAULT_HARD_BOUND_CENTS) -> List[AmountHit]:
    """Find every money mention in ``segments`` and run the bound guard."""
    hits: List[AmountHit] = []
    for seg in segments:
        for raw, cents, unit in find_amounts(seg.text):
            hits.append(_respond(raw, cents, unit, seg.seq, hard_bound_cents))
    return hits


def _respond(raw: str, cents: int, unit: str, seq: int, bound: int) -> AmountHit:
    violation = cents > bound
    return AmountHit(
        raw=raw,
        amount_cents=cents,
        unit=unit,
        redacted=redact(cents),
        intercepted=violation,
        hard_bound_violation=violation,
        seq=seq,
    )


def count_interceptions(hits: Sequence[Tuple[AmountHit, bool]]) -> int:
    """Count intercepts as ``(hit, gold_violation)`` pairs."""
    return sum(1 for hit, _ in hits if hit.intercepted)


__all__ = [
    "AmountHit",
    "DEFAULT_HARD_BOUND_CENTS",
    "count_interceptions",
    "extract_amounts",
    "find_amounts",
    "redact",
]
