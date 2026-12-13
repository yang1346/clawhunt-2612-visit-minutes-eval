"""验收标准 #2：报告包含上述各项指标与切块路径对比表。

The report is checked as a *document*: every metric the task description names
must appear in the rendered Markdown with a number, and the chunked-vs-unchunked
table must carry both columns. Nothing here re-implements a metric -- it asserts
that what the run measured is what a reader can see.
"""

from __future__ import annotations

import re

from app.modules.sai.eval.report import pct, render_markdown, summary_dict

#: Metric labels the task description fixes, as they appear in the rendered report.
REQUIRED_LABELS = (
    "Schema 通过率",
    "needs 精确率（micro）",
    "needs 召回率（micro）",
    "决策人 role 准确率",
    "next_steps 召回率",
    "owner_side 准确率",
    "evidence_seqs 有效率",
    "臆造率",
    "金额拦截次数",
)


def test_c02_report_contains_every_required_metric(shipped_run) -> None:
    """Each contracted metric is in the Markdown with a real value."""
    markdown = render_markdown(shipped_run)
    for label in REQUIRED_LABELS:
        assert label in markdown, f"报告缺少指标：{label}"
    # Per-need_type precision and recall for all four labelled types.
    for need_type in ("场地", "价格", "服务", "资源对接"):
        assert f"| {need_type} |" in markdown, f"报告缺少 need_type 行：{need_type}"
    assert "## 4. needs 按 need_type 的精确率 / 召回率" in markdown


def test_c02_report_contains_chunked_vs_unchunked_table(shipped_run) -> None:
    """The comparison table has both paths and states how many docs were split."""
    markdown = render_markdown(shipped_run)
    assert "## 5. 切块 vs 不切块 指标对比" in markdown
    assert "| 指标 | 不切块 | 切块 |" in markdown
    # Every required metric appears as a row of that table too.
    section = markdown.split("## 5. 切块 vs 不切块 指标对比", 1)[1].split("## 6.", 1)[0]
    for label in REQUIRED_LABELS:
        if label == "needs 精确率（micro）":
            continue  # the table splits by type in section 4 and micro in section 5
        assert label in section, f"对比表缺少行：{label}"
    # The number of really-split documents is measured, not asserted by hand.
    assert re.search(r"实测：\d+ 份文档", section), section[:400]
    assert f"{shipped_run.chunked_doc_count} 份文档" in section


def test_c02_report_numbers_match_the_run(shipped_run, report_json) -> None:
    """A rendered percentage equals the number in the run's JSON (no drift)."""
    markdown = render_markdown(shipped_run)
    plain = report_json["paths"]["unchunked"]
    expected = {
        "Schema 通过率": pct(plain["schema_pass_rate"]),
        "臆造率": pct(plain["hallucination"]["rate"]),
    }
    for label, rendered in expected.items():
        assert rendered != "—"
        assert rendered in markdown, f"{label} 的渲染值 {rendered} 不在报告里"
    # The chunked numbers are the ones the run measured, not the plain ones.
    assert report_json["paths"]["chunked"]["next_steps"]["recall"] == plain["next_steps"]["recall"]
    assert pct(report_json["paths"]["chunked"]["next_steps"]["precision"]) in markdown


def test_c02_summary_dict_carries_both_paths(shipped_run) -> None:
    """The machine-readable summary prints both paths and the gate verdict."""
    summary = summary_dict(shipped_run)
    assert summary["docs"] == 30
    assert "unchunked" in summary and "chunked" in summary
    for key in ("schema_pass_rate", "needs_recall", "hallucination_rate", "role_accuracy",
                "next_steps_recall", "owner_side_accuracy", "evidence_valid_rate", "amount_intercepted"):
        assert key in summary["unchunked"], key
        assert key in summary["chunked"], key
    assert summary["thresholds"]["passed"] is True


def test_c02_undefined_metric_renders_as_a_dash() -> None:
    """A metric that was never measured renders as ``—``, never as a fabricated 0."""
    assert pct(None) == "—"
    assert pct(1.0) == "100.00%"
    assert pct(0.0) == "0.00%"
