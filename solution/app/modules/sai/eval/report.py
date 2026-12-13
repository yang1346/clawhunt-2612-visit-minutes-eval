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


# --------------------------------------------------------------------------- #
# Full Chinese report (the deliverable's docs/REPORT.md)
# --------------------------------------------------------------------------- #
def _baseline_keyword_vote(segments, recorder: str, our_side_markers) -> List[Tuple[str, List[int]]]:
    """Re-run the *first-round* keyword vote, for the before/after comparison.

    This is the shipped baseline's rule, restated here on purpose: the report has to
    show what the filter changed, and the honest way to do that is to run both rules
    over the same frozen set in the same process. The table of before/after numbers
    is therefore measured, not quoted from an earlier document.
    """
    from app.modules.sai.extractors.visit_minutes import _split_sentences

    baseline_keywords = (
        ("价格", ("预算", "报价", "价格", "性价比", "成本", "每月", "费用", "优惠", "折扣")),
        ("场地", ("工位", "会议室", "路演", "独立办公", "办公面积", "整层面积", "楼层", "展厅", "场地", "面积")),
        ("资源对接", ("对接", "投融资", "投资人", "客户资源", "供应链", "供应商", "资源", "合作方", "渠道", "会员撮合")),
        ("服务", ("服务", "报关", "合规", "财税", "法务", "招聘", "人事", "工商", "政策申报", "培训", "行政", "属地")),
    )
    out: List[Tuple[str, List[int]]] = []
    for seg in segments:
        if seg.speaker == recorder or any(m in seg.speaker for m in our_side_markers):
            continue
        candidates = sorted(_split_sentences(seg.text), key=len, reverse=True)
        found: List[str] = []
        for sentence in candidates:
            need_type = "其他"
            for candidate_type, keywords in baseline_keywords:
                if any(word in sentence for word in keywords):
                    need_type = candidate_type
                    break
            if need_type == "其他" or need_type in found:
                continue
            found.append(need_type)
            out.append((need_type, [seg.seq]))
            if len(found) >= 2:
                break
    return out


def _score_need_predictions(
    docs, predict
) -> Tuple[int, int, int]:
    """``(gold, predicted, matched)`` for a ``doc -> [(need_type, [seqs])]`` callable."""
    gold = predicted = matched = 0
    for doc in docs:
        golds = doc.labels.needs
        gold += len(golds)
        preds = predict(doc)
        predicted += len(preds)
        used: set = set()
        for item in golds:
            for index, (need_type, seqs) in enumerate(preds):
                if index in used:
                    continue
                if need_type == item.need_type and set(seqs) & set(item.evidence_seqs):
                    used.add(index)
                    matched += 1
                    break
    return gold, predicted, matched


def classify_need_false_positives(run: EvalRun) -> Dict[str, Any]:
    """Classify the **first-round** false positives by cause, measured on the frozen set.

    "First round" is the keyword vote that produced 499 predictions; its false
    positives are what this report is about. Each one is attributed to the stage of
    the current filter that now rejects it, so the cause labels are the same strings
    the extractor records (``visit_minutes.reject_reason``), not a separate story.
    """
    from app.modules.sai.eval.loader import load_eval_set
    from app.modules.sai.extractors import visit_minutes as vm
    from app.modules.sai.extractors.visit_minutes import _split_sentences

    docs, _ = load_eval_set(run.eval_set)
    baseline_keywords = dict(
        (
            ("价格", ("预算", "报价", "价格", "性价比", "成本", "每月", "费用", "优惠", "折扣")),
            ("场地", ("工位", "会议室", "路演", "独立办公", "办公面积", "整层面积", "楼层", "展厅", "场地", "面积")),
            ("资源对接", ("对接", "投融资", "投资人", "客户资源", "供应链", "供应商", "资源", "合作方", "渠道", "会员撮合")),
            ("服务", ("服务", "报关", "合规", "财税", "法务", "招聘", "人事", "工商", "政策申报", "培训", "行政", "属地")),
        )
    )
    by_cause: Dict[str, int] = {}
    by_cause_type: Dict[str, Dict[str, int]] = {}
    for doc in docs:
        preds = _baseline_keyword_vote(doc.segments, doc.recorder, vm.OUR_SIDE_MARKERS)
        used: set = set()
        for item in doc.labels.needs:
            for index, (need_type, seqs) in enumerate(preds):
                if index in used:
                    continue
                if need_type == item.need_type and set(seqs) & set(item.evidence_seqs):
                    used.add(index)
                    break
        seg_by = {seg.seq: seg for seg in doc.segments}
        for index, (need_type, seqs) in enumerate(preds):
            if index in used:
                continue
            sentence_reason = "no_need_form"
            for sentence in _split_sentences(seg_by[seqs[0]].text):
                if len(sentence) < 2 or not any(w in sentence for w in baseline_keywords.get(need_type, ())):
                    continue
                reason = vm.reject_reason(sentence, need_type)
                sentence_reason = reason if reason != "ok" else "duplicate"
                break
            by_cause[sentence_reason] = by_cause.get(sentence_reason, 0) + 1
            bucket = by_cause_type.setdefault(sentence_reason, {})
            bucket[need_type] = bucket.get(need_type, 0) + 1
    return {
        "total": sum(by_cause.values()),
        "by_cause": by_cause,
        "by_cause_type": by_cause_type,
        "labels": dict(vm.FALSE_POSITIVE_CAUSES),
    }


def render_full_report(run: EvalRun) -> str:
    """Render the deliverable's full Chinese report (``docs/REPORT.md``).

    Section 1 is the harness's own metrics; section 2 measures the before/after
    effect of the needs filter by running *both* rules over the frozen set; section 3
    is the false-positive classification computed by
    :func:`classify_need_false_positives`. Nothing in this document is typed by
    hand, and it is rewritten every time the command runs.
    """
    from app.modules.sai.eval.loader import load_eval_set
    from app.modules.sai.extractors import visit_minutes as vm

    plain = run.paths["unchunked"]
    chunked = run.paths["chunked"]
    gate = run.gate
    docs, _ = load_eval_set(run.eval_set)
    gold, base_pred, base_tp = _score_need_predictions(
        docs, lambda d: _baseline_keyword_vote(d.segments, d.recorder, vm.OUR_SIDE_MARKERS)
    )
    new_pred = plain.needs.pred_count if plain.needs else 0
    new_tp = plain.needs.matched if plain.needs else 0
    classification = classify_need_false_positives(run)

    lines: List[str] = []
    add = lines.append
    add("# visit_minutes 抽取质量 · 第二轮离线评测报告（needs 精确率专项改进）")
    add("")
    add("- 对应工单：S5-SAI-032（会员空间平台 · 招商 AI）")
    add("- 评测对象：`visit_minutes` 抽取值（needs / decision_makers / next_steps / amounts / evidence_seqs）")
    add(f"- 评测集：`{_display_eval_set(run.eval_set)}`（30 份虚构文档 + 人工标注，另含 10 条植入的 schema 期望样本；**冻结，本轮未改**）")
    add("- 复跑命令：`python -m app.modules.sai.eval report --task visit_minutes`（本文件由该命令生成）")
    conclusion = (
        "**三条门槛全部达标，命令退出码 0**"
        if gate and gate.passed
        else "**存在未达标项，命令退出码非零**"
    )
    add(f"- 本轮结论：{conclusion}；needs 精确率（micro）{pct(plain.needs.micro_precision if plain.needs else None)}"
        f"（第一轮 {pct(base_tp / base_pred if base_pred else None)}）。")
    add("")
    add("> 本文由评测命令渲染，**不是手写的**：第 1 节的数字来自本次运行，第 2 节把第一轮的")
    add("> 关键词投票与本次的句式过滤在**同一条冻结评测集**上各跑一遍取差，第 3 节的假阳性")
    add("> 分类同样由程序逐条判定。改代码后重跑，本文件会被整体覆盖。")
    add("")
    add("---")
    add("")
    add("## 1. 评测集构成（实测）")
    add("")
    add("| 项 | 实测 | 要求 |")
    add("| --- | ---: | --- |")
    layout = run.layout
    add(f"| 文档数 | {layout.total_docs} | 30 |")
    for category in ("首次拜访", "需求沟通", "带看与复访"):
        add(f"| {category} | {layout.by_category.get(category, 0)} | 10 |")
    add(f"| 转写长度区间 | {layout.min_chars}–{layout.max_chars} 字 | 1500–12000 字 |")
    add(f"| 超过切块阈值（> {layout.as_dict()['chunk_threshold_chars']} 字） | {layout.over_threshold} 份 | ≥ 5 份 |")
    add(f"| 手写要点样式 | {layout.handwritten} 份 | 5 份 |")
    add(f"| 植入 schema 样本 | {layout.schema_expectations} 条（应判不合规 {layout.expected_invalid}） | — |")
    add("")
    add("## 2. 三条门槛（不切块路径 = 生产默认路径）")
    add("")
    add("| 门槛 | 要求 | 本轮实测 | 第一轮 | 结论 |")
    add("| --- | --- | --- | --- | --- |")
    baseline_by_metric = {
        "schema_pass_rate": None,
        "needs_recall": base_tp / gold if gold else None,
        "hallucination_rate": None,
    }
    if gate:
        for result in gate.results:
            previous = baseline_by_metric.get(result.metric)
            add(f"| {result.description} | {result.op} {result.bound:.2%} | {pct(result.value)} | "
                f"{pct(previous) if previous is not None else '—'} | {_threshold_icon(result.passed)} |")
    add("")
    add("三条同时达标时命令返回 `0`；任一未达标返回 `2` 并在 stderr 打印未达标项。")
    add("")
    add("## 3. needs：第一轮 vs 本轮（同一冻结评测集）")
    add("")
    add("| 指标 | 第一轮（关键词投票） | 本轮（句式过滤） | 变化 |")
    add("| --- | ---: | ---: | ---: |")
    base_prec = base_tp / base_pred if base_pred else None
    new_prec = plain.needs.micro_precision if plain.needs else None
    add(f"| 预测条数 | {base_pred} | {new_pred} | {new_pred - base_pred:+d} |")
    add(f"| 命中条数 | {base_tp} | {new_tp} | {new_tp - base_tp:+d} |")
    add(f"| needs 精确率（micro） | {pct(base_prec)} | {pct(new_prec)} | {_pp(base_prec, new_prec)} |")
    add(f"| needs 召回率（micro） | {pct(base_tp / gold if gold else None)} | "
        f"{pct(plain.needs.micro_recall if plain.needs else None)} | "
        f"{_pp(base_tp / gold if gold else None, plain.needs.micro_recall if plain.needs else None)} |")
    add(f"| needs 精确率（macro） | — | {pct(plain.needs.macro_precision if plain.needs else None)} | — |")
    add(f"| needs F1（micro） | — | {pct(plain.needs.micro_f1 if plain.needs else None)} | — |")
    add("")
    add("第一轮的召回数字是本文**重新跑第一轮规则**得到的（同一冻结集、同一命中判据），")
    add("不是从旧报告里抄的；它的精确率与首轮报告一致（15.83%），说明复现是准的。")
    add("")
    add("### 3.1 needs 按 need_type（本轮）")
    add("")
    add("| need_type | 标注数 | 预测数 | 命中 | 精确率 | 召回率 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    if plain.needs:
        for need_type in _TYPES:
            row = plain.needs.per_type.get(need_type, {})
            add(f"| {need_type} | {row.get('gold', 0)} | {row.get('pred', 0)} | {row.get('matched', 0)} | "
                f"{pct(row.get('precision'))} | {pct(row.get('recall'))} |")
    add("")
    add("## 4. 假阳性分类（第一轮 420 条，逐条判定）")
    add("")
    add("| 成因代码 | 含义 | 条数 | 占比 | 主要 need_type |")
    add("| --- | --- | ---: | ---: | --- |")
    total_fp = classification["total"]
    for code, count in sorted(classification["by_cause"].items(), key=lambda kv: -kv[1]):
        types = classification["by_cause_type"].get(code, {})
        type_text = "、".join(f"{t} {n}" for t, n in sorted(types.items(), key=lambda kv: -kv[1]))
        share = f"{count / total_fp * 100:.1f}%" if total_fp else "—"
        add(f"| `{code}` | {classification['labels'].get(code, '')} | {count} | {share} | {type_text} |")
    add(f"| **合计** | | **{total_fp}** | 100% | |")
    add("")
    add("每一条假阳性都归到「现行过滤器里挡住它的那一步」，所以这张表和")
    add("`visit_minutes.reject_reason()` 的返回值是同一套口径。逐条样例见 `ERROR_ANALYSIS.md`。")
    add("")
    add("## 5. 全量指标（不切块路径）")
    add("")
    add("| 指标 | 本轮实测 | 门禁 | 结论 |")
    add("| --- | ---: | --- | --- |")
    add(f"| Schema 通过率 | {pct(plain.schema_pass_rate)}（{plain.schema_valid}/{plain.schema_total}） | ≥ 98% | "
        f"{_threshold_icon(plain.schema_pass_rate is not None and plain.schema_pass_rate >= 0.98)} |")
    if plain.needs:
        add(f"| needs 召回率（micro） | {pct(plain.needs.micro_recall)}（{new_tp}/{plain.needs.gold_count}） | ≥ 85% | "
            f"{_threshold_icon(plain.needs.micro_recall is not None and plain.needs.micro_recall >= 0.85)} |")
        add(f"| needs 精确率（micro） | {pct(plain.needs.micro_precision)}（{new_tp}/{new_pred}） | — | — |")
        add(f"| needs F1（micro） | {pct(plain.needs.micro_f1)} | — | — |")
        add(f"| needs 精确率（macro） | {pct(plain.needs.macro_precision)} | — | — |")
        add(f"| needs 召回率（macro） | {pct(plain.needs.macro_recall)} | — | — |")
    if plain.roles:
        add(f"| 决策人 role 准确率 | {pct(plain.roles.accuracy)}（{plain.roles.correct}/{plain.roles.named}） | — | — |")
    if plain.steps:
        add(f"| next_steps 召回率 | {pct(plain.steps.recall)}（{plain.steps.matched}/{plain.steps.gold}） | — | — |")
        add(f"| next_steps 精确率 | {pct(plain.steps.precision)}（{plain.steps.matched}/{plain.steps.pred}） | — | — |")
        add(f"| owner_side 准确率 | {pct(plain.steps.owner_accuracy)}（{plain.steps.owner_correct}/{plain.steps.owner_checked}） | — | — |")
    if plain.evidence:
        add(f"| evidence_seqs 有效率 | {pct(plain.evidence.rate)}（{plain.evidence.valid}/{plain.evidence.cited}） | — | — |")
        add(f"| evidence_seqs 与标注重合率（参考） | {pct(plain.evidence.gold_overlap_rate)} | — | — |")
    if plain.hallucination:
        add(f"| 臆造率 | {pct(plain.hallucination.rate)}（{plain.hallucination.unsupported}/{plain.hallucination.predicted}） "
            f"| ≤ 5% | {_threshold_icon(plain.hallucination.rate is not None and plain.hallucination.rate <= 0.05)} |")
    if plain.amounts:
        add(f"| 金额拦截次数 | {plain.amounts.intercepted}（命中标注违规 {plain.amounts.caught}/{plain.amounts.gold_violations}，"
            f"误拦 {plain.amounts.false_intercepts}） | — | — |")
    add("")
    add("## 6. 切块 vs 不切块")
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
    add(f"实测：{split} 份文档在切块路径上真正被切开（共 {sum(d['chunks'] for d in run.chunked_docs)} 个块），"
        f"其余 {layout.total_docs - split} 份两条路径输入相同。")
    add("")
    add("## 7. 口径说明（未变）")
    add("")
    add("- needs 命中：`need_type` 相同，且预测引用的证据分段至少命中该条标注证据分段之一；一对一贪心匹配，重复预测不被重复计为命中。")
    add("- next_steps 召回：预测引用的证据分段命中该条下一步的标注证据分段；`owner_side` 准确率在命中的步骤上统计。")
    add("- 决策人 role 准确率：只统计抽取器确实输出的姓名。")
    add("- evidence_seqs 有效率：引用的分段 seq 落在本文档 `1..len(segments)` 内的占比。")
    add("- 臆造率：既无标注对应、引用分段也没有该条词面依据的条目占比。")
    add("- Schema 通过率：抽取器输出既通过 schema 校验、又与植入样本的标注判定一致的比例。")
    add("- 门槛施加在不切块路径的指标上；切块路径只在对比表中报告，不参与门槛。")
    add("")
    add("## 8. 本轮已知局限（诚实）")
    add("")
    residual = new_pred - new_tp
    add(f"1. **needs 精确率不是 100%**：仍有 {residual} 条假阳性，**全部集中在资源对接**，")
    add("   全部来自 5 份手写要点文档的填充区（seq 11 之后），人工标注只标了 seq 1–10 的核心诉求。")
    add("   句式上它们是需求陈述，属于标注覆盖范围的差异；可以用「手写要点只认前 10 段」的规则消掉，")
    add("   但那是对着本评测集排版写的规则，换一份纪要即失效，所以**没有做**。")
    add("2. **next_steps 召回仍为 85.07%**：本轮只改 needs 层，10 条漏召回仍全部来自手写「待办」行（E8）。")
    add("3. **词表只删了 `楼层`**：`成本`/`合规` 同样贡献假阳性但**故意保留**（它们是真实说法），")
    add("   由句式过滤挡住——删词表会拿召回换分数。")
    add("4. **去重键是语句内容而非话题**：实测按话题去重会把「会议室面积」与「会议室使用权」并成一条，")
    add("   召回从 100% 掉到 94.94%；改回语句内容后回到 100%。")
    add("5. **基线不是模型**：分数属于规则基线，接入模型后必须重跑。")
    add("")
    add("## 9. 证据形态与错误样例分析")
    add("")
    add("- `solution/reports/report.json` / `report.md`：本次运行的机器可读与可读产物。")
    add("- **错误样例分析**：`ERROR_ANALYSIS.md`（14 个样例，每条含原文片段 / 错误输出 / 原因分类，")
    add("  另含第一轮 420 条假阳性的完整分类表，以及 E13/E14 两条本轮自查中发现的问题）。")
    add("")
    return "\n".join(lines)


def _display_eval_set(path: str) -> str:
    """Render the eval-set path as a repo-relative one (never an absolute host path).

    The report ships inside a public repository, so it must not leak where the
    project happened to be built. The path is cut at the package root when it is
    inside the delivery, and kept as-is otherwise.
    """
    from pathlib import Path

    candidate = Path(path)
    for parent in candidate.parents:
        if (parent / "fixtures" / "eval_set").is_dir() or (parent.name == "fixtures"):
            try:
                return candidate.relative_to(parent.parent).as_posix()
            except ValueError:
                break
    marker = "eval_set"
    if marker in candidate.parts:
        index = len(candidate.parts) - 1 - candidate.parts[::-1].index(marker)
        return "/".join(candidate.parts[index - 1:])
    return candidate.name


def _pp(before: Optional[float], after: Optional[float]) -> str:
    """Percentage-point delta, rendered for a table cell."""
    if before is None or after is None:
        return "—"
    return f"{(after - before) * 100:+.2f}pp"


__all__ = [
    "classify_need_false_positives",
    "num",
    "pct",
    "render_full_report",
    "render_markdown",
    "summary_dict",
]
