"""PII scan over the evaluation set (acceptance criterion 1).

The scan is a plain regex sweep over the **raw bytes of the JSONL file** -- not
over parsed fields -- so a number hidden in a segment, a label, a title or a note
is caught. The patterns are deliberately broad (they will flag a plausible-looking
number) and the fixtures are authored to be clean under them.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Union

#: Broad patterns: any hit fails criterion 1.
PII_PATTERNS: Dict[str, "re.Pattern[str]"] = {
    # 11-digit mainland mobile (optionally prefixed), with optional separators.
    "cn_mobile": re.compile(r"(?<!\d)(?:\+?86[\s\-]?)?1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    # Any e-mail shaped token -- no allow-list, the eval set must not contain one.
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    # Landline with area code.
    "landline": re.compile(r"(?<!\d)0\d{2,3}-\d{7,8}(?!\d)"),
}


def scan_text(text: str) -> List[Dict[str, object]]:
    """Return every PII hit in ``text`` as ``{kind, line, match}``."""
    hits: List[Dict[str, object]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, pattern in PII_PATTERNS.items():
            for match in pattern.finditer(line):
                hits.append({"kind": kind, "line": lineno, "match": match.group(0)})
    return hits


def scan_eval_set(path: Union[str, Path]) -> List[Dict[str, object]]:
    """Scan the raw file (all lines, all fields)."""
    return scan_text(Path(path).read_text(encoding="utf-8"))


def pii_is_clean(hits: List[Dict[str, object]]) -> bool:
    """True when the scan found nothing at all."""
    return not hits


__all__ = ["PII_PATTERNS", "pii_is_clean", "scan_eval_set", "scan_text"]
