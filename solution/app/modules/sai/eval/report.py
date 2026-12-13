"""Report rendering: the Markdown the command prints and the JSON it writes.

Only numbers that a real run produced are rendered -- the renderer reads
:class:`~app.modules.sai.eval.evaluate.EvalRun` and never invents or defaults a
value. A missing metric is rendered as ``—``, which the tests treat as *not a
number* (and the gate treats as a fail).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.modules.sai.eval.evaluate import EvalRun

#: Fixed display order of the need types.
_TYPES = ("场地", "价格", "服务", "资源对接", "其他")


def pct(value: Optional[float], digits: int = 2) -> str:
    """Render a 0..1 ratio as a percentage string (``—`` when undefined)."""
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def num(value: Optional[float], digits: int = 4) -> str:
    """Render a number (``—`` when undefined)."""
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _threshold_icon(passed: Optional[bool]) -> str:
    if passed is None:
        return "—"
    return "✅ 通过" if passed else "❌ 未达标"


def render_markdown(run: EvalRun, *, title: str = "visit_minutes 抽取质量离线评测") -> str:
    """Render the full Markdown report (the first-round evaluation report body)."""
    plain = run.paths["unchunked"]
    lines: List[str] = []
    add = lines.append
    add(f"# {title} — 评测命令输出")
    add("")
    add(f"- 任务：`{run.task}`")
    add(f"- 评测集：`{run.eval_set}`")
    add(f"- 生成时间（UTC）：`{run.generated_at}`")
    add(f"- 环境：Python {run.python} / {run.platform}")
    gate = run.gate
    add(f"- 门槛结论：**{'全部通过' if gate and gate.passed else '存在未达标项'}**"
        f"（退出码 {gate.exit_code() if gate else '—'}）")
    add("")
    add("## 1. 评测集构成")
    add("")
    layout = run.layout
    add(f"- 文档数：{layout.total_docs}")
    add("- 分类："
        + "，".join(f"{cat} {layout.by_category.get(cat, 0)}" for cat in ("首次拜访", "需求沟通", "带看与复访")))
    add(f"- 转写长度区间：{layout.min_chars}–{layout.max_chars} 字（要求 1500–12000）")
    add(f"- 超过切块阈值（> {layout.as_dict()['chunk_threshold_chars']} 字）：{layout.over_threshold}")
    add(f"- 手写要点样式：{layout.handwritten}")
    add(f"- 植入的 schema 期望样本：{layout.schema_expectations}（其中应判为不合规 {layout.expected_invalid}）")
    add("")
    add("## 2. 门槛")
    add("")
    add("| 门槛 | 要求 | 实测 | 结论 |")
    add("| --- | --- | --- | --- |")
    if gate:
        for result in gate.results:
            add(f"| {result.description} | {result.op} {result.bound:.2%} | {pct(result.value)} | {_threshold_icon(result.passed)} |")
    add("")
    add("## 3. 主指标（不切块路径）")
    add("")
    add("| 指标 | 数值 |")
    add("| --- | --- |")
    add(f"| Schema 通过率 | {pct(plain.schema_pass_rate)}（{plain.schema_valid}/{plain.schema_total}） |")
    needs = plain.needs
    if needs:
        add(f"| needs 精确率（micro） | {pct(needs.micro_precision)} |")
        add(f"| needs 召回率（micro） | {pct(needs.micro_recall)} |")
        add(f"| needs F1（micro） | {pct(needs.micro_f1)} |")
        add(f"| needs 精确率（macro） | {pct(needs.macro_precision)} |")
        add(f"| needs 召回率（macro） | {pct(needs.macro_recall)} |")
    roles = plain.roles
    if roles:
        add(f"| 决策人 role 准确率 | {pct(roles.accuracy)}（{roles.correct}/{roles.named} 个已识别姓名） |")
    steps = plain.steps
    if steps:
        add(f"| next_steps 召回率 | {pct(steps.recall)}（{steps.matched}/{steps.gold}） |")
        add(f"| next_steps 精确率 | {pct(steps.precision)}（{steps.matched}/{steps.pred}） |")
        add(f"| owner_side 准确率 | {pct(steps.owner_accuracy)}（{steps.owner_correct}/{steps.owner_checked}） |")
    evidence = plain.evidence
    if evidence:
        add(f"| evidence_seqs 有效率 | {pct(evidence.rate)}（{evidence.valid}/{evidence.cited}） |")
        add(f"| evidence_seqs 与标注重合率（参考） | {pct(evidence.gold_overlap_rate)} |")
    hallucination = plain.hallucination
    if hallucination:
        add(f"| 臆造率 | {pct(hallucination.rate)}（{hallucination.unsupported}/{hallucination.predicted}） |")
    amounts = plain.amounts
    if amounts:
        add(f"| 金额拦截次数 | {amounts.intercepted}（其中命中标注违规 {amounts.caught}/{amounts.gold_violations}，误拦 {amounts.false_intercepts}） |")
    add("")
    add("## 4. needs 按 need_type 的精确率 / 召回率（不切块路径）")
    add("")
    add("| need_type | 标注数 | 预测数 | 命中 | 精确率 | 召回率 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    if needs:
        for need_type in _TYPES:
            row = needs.per_type.get(need_type, {})
            add(
                f"| {need_type} | {row.get('gold', 0)} | {row.get('pred', 0)} | {row.get('matched', 0)} | "
                f"{pct(row.get('precision'))} | {pct(row.get('recall'))} |"
            )
    add("")
    add("## 5. 切块 vs 不切块 指标对比")
    add("")
    add("| 指标 | 不切块 | 切块 | 差值（切块 − 不切块） |")
    add("| --- | ---: | ---: | ---: |")
    for row in run.comparison_rows():
        key = row["key"]
        if key.startswith("amount"):
            add(f"| {row['metric']} | {row['unchunked']} | {row['chunked']} | {num(row['delta'])} |")
        else:
            add(f"| {row['metric']} | {pct(row['unchunked'])} | {pct(row['chunked'])} | {num(row['delta'])} |")
    add("")
    split = run.chunked_doc_count
    add(
        f"实测：{split} 份文档（转写超过 {layout.as_dict()['chunk_threshold_chars']} 字）在切块路径上真正被切开"
        f"（共 {sum(d['chunks'] for d in run.chunked_docs)} 个块），其余 {layout.total_docs - split} 份两条路径输入相同。"
    )
    if run.chunked_docs:
        add("")
        add("| 文档 | 转写字数 | 块数 | 各块分段区间 |")
        add("| --- | ---: | ---: | --- |")
        for item in run.chunked_docs:
            spans = "、".join(f"{b['first_seq']}–{b['last_seq']}" for b in item["bounds"])
            add(f"| {item['doc_id']} | {item['transcript_chars']} | {item['chunks']} | {spans} |")
    add("")
    add("## 6. 切块路径的 needs 分型（供对比）")
    add("")
    chunked_needs = run.paths["chunked"].needs
    add("| need_type | 标注数 | 预测数 | 命中 | 精确率 | 召回率 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    if chunked_needs:
        for need_type in _TYPES:
            row = chunked_needs.per_type.get(need_type, {})
            add(
                f"| {need_type} | {row.get('gold', 0)} | {row.get('pred', 0)} | {row.get('matched', 0)} | "
                f"{pct(row.get('precision'))} | {pct(row.get('recall'))} |"
            )
    add("")
    add("## 7. 口径说明")
    add("")
    add("- needs 命中：`need_type` 相同，且预测引用的证据分段至少命中该条标注证据分段之一。")
    add("- next_steps 召回：预测引用的证据分段命中该条下一步的标注证据分段；`owner_side` 准确率在命中的步骤上统计。")
    add("- 决策人 role 准确率：只统计抽取器确实输出的姓名（未识别算漏，不算错；漏识名单在 JSON 报告里）。")
    add("- evidence_seqs 有效率：引用的分段 seq 落在本文档 `1..len(segments)` 内的占比。")
    add("- 臆造率：既无标注对应、引用分段也没有该条词面依据（need_type 关键词 / 决策人姓名 / 动作词头）的条目占比。")
    add("- Schema 通过率：抽取器输出既通过 schema 校验、又与植入样本的标注判定一致的比例。")
    add("- 门槛施加在不切块路径（生产默认路径）的指标上；切块路径只在对比表中报告，不参与门槛。")
    add("")
    return "\n".join(lines)


def summary_dict(run: EvalRun) -> Dict[str, Any]:
    """The compact dict the CLI prints as one JSON line."""
    gate = run.gate
    plain = run.paths["unchunked"]
    chunked = run.paths["chunked"]
    return {
        "task": run.task,
        "docs": run.layout.total_docs,
        "handwritten": run.layout.handwritten,
        "over_chunk_threshold": run.layout.over_threshold,
        "unchunked": plain.key_numbers(),
        "chunked": chunked.key_numbers(),
        "thresholds": gate.as_dict() if gate else None,
    }


__all__ = ["pct", "num", "render_markdown", "summary_dict"]
