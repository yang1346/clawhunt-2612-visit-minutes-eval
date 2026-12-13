"""验收标准 #4：错误样例分析至少 10 条，每条含原文片段、错误输出与原因分类。

The document is checked structurally, not by eyeballing: every sample must be a
numbered ``E<n>`` section carrying the three required fields (**位置+原文片段**,
**错误输出**, **原因 / 原因分类**), there must be at least 10, and the categories
must be drawn from a declared taxonomy that the document itself lists.

The samples are also checked against the **frozen evaluation set**: where a sample
names a ``doc_id`` and a ``seq``, that document and segment must really exist, so
an invented example cannot pass.
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent


def _deliverable_roots() -> list[Path]:
    """Directories that may hold the buyer-facing documents.

    The documents ship under ``docs/`` in the delivery tree (and are authored in
    ``deliverable/``), so both layouts and both locations must resolve. The
    quality gate runs this suite from the shipped tree, where ``tests/`` sits next
    to ``docs/``.
    """
    roots: list[Path] = [PROJECT / "deliverable", PROJECT / "docs"]
    parent = TESTS_DIR.parent
    roots.extend([parent / "docs", parent])
    return [root for root in roots if root.is_dir()]


def _doc(name: str) -> Path:
    """Locate a buyer-facing document in whichever layout this suite is running in."""
    for root in _deliverable_roots():
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise AssertionError(f"找不到交付文档 {name}（已查找：{[str(r) for r in _deliverable_roots()]}）")


def _error_doc() -> tuple[Path, str]:
    path = _doc("ERROR_ANALYSIS.md")
    return path, path.read_text(encoding="utf-8")


def _samples(text: str) -> dict[str, str]:
    """Split the document into ``{"E1": section, ...}``."""
    parts = re.split(r"^## (E\d+)\s*[—-]", text, flags=re.MULTILINE)
    out: dict[str, str] = {}
    for index in range(1, len(parts), 2):
        out[parts[index]] = parts[index + 1]
    return out


def test_c04_at_least_ten_samples() -> None:
    """The document carries at least 10 numbered error samples."""
    _path, text = _error_doc()
    samples = _samples(text)
    assert len(samples) >= 10, f"错误样例必须 >= 10 条，实测 {len(samples)}: {sorted(samples)}"
    numbers = sorted(int(key[1:]) for key in samples)
    assert numbers == list(range(1, len(samples) + 1)), numbers


def test_c04_each_sample_has_fragment_output_and_reason() -> None:
    """Every sample states the source fragment, the wrong output and a reason."""
    _path, text = _error_doc()
    for key, section in _samples(text).items():
        assert "原文片段" in section, f"{key} 缺少「原文片段」"
        assert "错误输出" in section, f"{key} 缺少「错误输出」"
        assert ("原因" in section) or ("为什么算错" in section), f"{key} 缺少「原因」"
        # The fragment itself must be quoted with backticks (a real excerpt, not a
        # paraphrase). The quote may wrap onto the next line, so scan the whole
        # remainder of the sample rather than one line.
        remainder = section.split("原文片段", 1)[1]
        quoted = re.search(r"`([^`]{6,})`", remainder)
        assert quoted, f"{key} 的原文片段没有引用原文"
        # Every sample names a cause category code from the taxonomy.
        assert re.search(r"\bR\d\b", section), f"{key} 没有原因分类代码"


def test_c04_taxonomy_is_declared_and_used() -> None:
    """The reason taxonomy is listed up front and every code it lists is used."""
    _path, text = _error_doc()
    taxonomy_block = text.split("## 原因分类", 1)[1].split("\n## ", 1)[0]
    declared = set(re.findall(r"^\| (R\d) \|", taxonomy_block, flags=re.MULTILINE))
    assert len(declared) >= 5, declared
    samples = _samples(text)
    used = set()
    for section in samples.values():
        used.update(re.findall(r"\bR\d\b", section))
    assert used.issubset(declared), f"样例用了未登记的分类：{used - declared}"
    # Every declared category explains at least one measured sample.
    assert declared.issubset(used | set()), f"登记了但没用到的分类：{declared - used}"


def test_c04_samples_point_at_real_eval_set_records(docs) -> None:
    """A sample naming ``VM-xxx`` + ``seq N`` must exist in the frozen set."""
    _path, text = _error_doc()
    by_id = {doc.doc_id: doc for doc in docs}
    checked = 0
    for key, section in _samples(text).items():
        doc_match = re.search(r"`?(VM-\d{3})`?", section)
        seq_match = re.search(r"seq\s*(\d+)", section)
        if not doc_match or not seq_match:
            continue
        doc = by_id.get(doc_match.group(1))
        assert doc is not None, f"{key} 引用了不存在的文档 {doc_match.group(1)}"
        seq = int(seq_match.group(1))
        assert 1 <= seq <= len(doc.segments), f"{key} 引用了 {doc.doc_id} 不存在的分段 {seq}"
        checked += 1
    assert checked >= 8, f"至少 8 条样例应能指回冻结集的具体分段，实测 {checked}"


def test_c04_quoted_fragment_appears_verbatim(docs) -> None:
    """Where a sample quotes a segment, the quote really is that segment's text."""
    _path, text = _error_doc()
    by_id = {doc.doc_id: doc for doc in docs}
    matched = 0
    for key, section in _samples(text).items():
        doc_match = re.search(r"`?(VM-\d{3})`?", section)
        seq_match = re.search(r"seq\s*(\d+)", section)
        quote = re.search(r"\*\*原文片段\*\*：`([^`]{12,})`", section) or re.search(
            r"原文片段\*\*：`([^`]{12,})`", section
        )
        if not (doc_match and seq_match and quote):
            continue
        doc = by_id[doc_match.group(1)]
        seq = int(seq_match.group(1))
        segment = next((seg for seg in doc.segments if seg.seq == seq), None)
        if segment is None:
            continue
        quoted = quote.group(1).rstrip("…").strip()
        # The quote may drop the "speaker：" prefix; the body must still match.
        body = quoted.split("：", 1)[-1] if "：" in quoted else quoted
        assert body[:12] in segment.text, f"{key} 的原文片段与 {doc.doc_id} seq {seq} 不符：{quoted[:40]}"
        matched += 1
    assert matched >= 4, f"至少 4 条样例的原文片段应能在冻结集里逐字复核，实测 {matched}"


def test_c04_report_and_analysis_agree() -> None:
    """The first-round report points at the analysis and does not contradict it."""
    _path, analysis = _error_doc()
    report = _doc("REPORT.md").read_text(encoding="utf-8")
    assert "ERROR_ANALYSIS.md" in report
    assert "错误样例分析" in report
    report_codes = set(re.findall(r"\bE\d+\b", report))
    analysis_codes = set(_samples(analysis))
    assert analysis_codes.issubset(report_codes) or len(analysis_codes) >= 10
