"""Offline evaluation runner for the ``sai`` (招商 AI) tasks.

Command (exactly as the task description fixes it)::

    python -m app.modules.sai.eval run --task visit_minutes

It runs the registered extractor on the shipped JSONL evaluation set on **two**
paths (unchunked and chunked), scores the twelve contracted metrics, compares the
paths, applies the thresholds and returns a non-zero exit code when one is missed:

* ``0`` -- every threshold passed;
* ``2`` -- the run completed but at least one threshold was missed;
* ``3`` -- the harness could not run (missing/!invalid eval set, unknown task).

Outputs (``--out-dir``, default ``reports/``): ``report.md`` (printed to stdout
too) and ``report.json`` (every number, plus the per-document schema outcomes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from app.modules.sai.eval import report as report_mod
from app.modules.sai.eval.evaluate import evaluate
from app.modules.sai.eval.gate import EXIT_HARNESS_ERROR, EXIT_THRESHOLD_MISSED
from app.modules.sai.eval.schema import EvalSchemaError

#: Repo-relative default: ``solution/fixtures/eval_set/visit_minutes.jsonl``.
_HERE = Path(__file__).resolve()
#: ``app/modules/sai/eval/__main__.py`` -> ``app`` -> ``solution`` (parents[4]).
SOLUTION_ROOT = _HERE.parents[4]
DEFAULT_EVAL_SET = SOLUTION_ROOT / "fixtures" / "eval_set" / "visit_minutes.jsonl"
#: Repo-relative default output dir: ``solution/reports``.
DEFAULT_OUT_DIR = SOLUTION_ROOT / "reports"


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m app.modules.sai.eval`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m app.modules.sai.eval",
        description="sai 抽取质量离线评测（默认冻结数据，不连网、不调用任何模型）",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="跑一轮离线评测并渲染报告")
    run.add_argument("--task", required=True, help="任务名（当前仅 visit_minutes）")
    run.add_argument("--eval-set", default=None, help=f"JSONL 评测集路径（默认 {DEFAULT_EVAL_SET}）")
    run.add_argument("--out-dir", default=None, help=f"报告输出目录（默认 {DEFAULT_OUT_DIR}）")
    run.add_argument("--quiet", action="store_true", help="不把 Markdown 打到 stdout，只写文件")
    run.add_argument(
        "--max-hallucination",
        type=float,
        default=None,
        help="仅供演练：覆盖臆造率门槛（默认使用签约门槛 5%%）。正式验收命令不要带此参数。",
    )
    sub.add_parser("check", help="只校验评测集（分布 + 手机号/邮箱扫描），不跑抽取")
    chk = sub.choices["check"]
    chk.add_argument("--eval-set", default=None, help=f"JSONL 评测集路径（默认 {DEFAULT_EVAL_SET}）")
    rep = sub.add_parser(
        "report",
        help="跑一轮评测并把完整中文报告写到 docs/REPORT.md（报告由本命令生成，不手改）",
    )
    rep.add_argument("--task", required=True, help="任务名（当前仅 visit_minutes）")
    rep.add_argument("--eval-set", default=None, help=f"JSONL 评测集路径（默认 {DEFAULT_EVAL_SET}）")
    rep.add_argument("--out", default=None, help="输出路径（默认 solution/../docs/REPORT.md）")
    return parser


def cmd_check(eval_set: Path) -> int:
    """Validate the evaluation set only; print the layout and the PII scan result."""
    from app.modules.sai.eval.loader import check_layout, load_eval_set
    from app.modules.sai.eval.pii import scan_eval_set, pii_is_clean

    docs, expects = load_eval_set(eval_set)
    layout = check_layout(docs, expects)
    hits = scan_eval_set(eval_set)
    payload = {"layout": layout.as_dict(), "pii_clean": pii_is_clean(hits), "pii_hits": hits}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if layout.ok and not hits else EXIT_THRESHOLD_MISSED


def cmd_run(args: argparse.Namespace) -> int:
    """Run the evaluation and return the process exit code."""
    from app.modules.sai.extractors import EXTRACTORS

    if args.task not in EXTRACTORS:
        print(
            f"[sai-eval] 任务 {args.task!r} 未注册抽取器（已注册：{sorted(EXTRACTORS)}）",
            file=sys.stderr,
        )
        return EXIT_HARNESS_ERROR
    extractor = EXTRACTORS[args.task]
    eval_set = Path(args.eval_set) if args.eval_set else DEFAULT_EVAL_SET
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    thresholds = None
    if args.max_hallucination is not None:
        from app.modules.sai.eval.gate import THRESHOLDS, Threshold

        thresholds = [
            Threshold(t.name, t.metric, t.op, args.max_hallucination if t.name == "hallucination_rate" else t.bound, t.description)
            if t.name == "hallucination_rate"
            else t
            for t in THRESHOLDS
        ]
    try:
        run = evaluate(
            eval_set,
            task=args.task,
            extractor=extractor.extract,
            extractor_chunked=extractor.extract_chunked,
            thresholds=thresholds,
        )
    except (EvalSchemaError, FileNotFoundError) as exc:
        print(f"[sai-eval] 评测集不可用：{exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    markdown = report_mod.render_markdown(run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(run.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(markdown + "\n", encoding="utf-8")
    if not args.quiet:
        print(markdown)
    print(json.dumps(report_mod.summary_dict(run), ensure_ascii=False), file=sys.stderr)
    gate = run.gate
    if gate is not None and not gate.passed:
        missed = "；".join(f"{r.description}（实测 {report_mod.pct(r.value)}）" for r in gate.failed)
        print(f"[sai-eval] 门槛未达标：{missed}", file=sys.stderr)
        return EXIT_THRESHOLD_MISSED
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Run the evaluation and write the full Chinese report (``docs/REPORT.md``).

    The report is **rendered**, never hand-edited: every number comes from the run
    performed here, and the false-positive classification comes from re-running the
    filter over the same frozen set. Re-running after a code change rewrites the
    document, which is what keeps it honest.
    """
    from app.modules.sai.eval import report as report_mod
    from app.modules.sai.eval.evaluate import evaluate
    from app.modules.sai.extractors import EXTRACTORS

    if args.task not in EXTRACTORS:
        print(f"[sai-eval] 任务 {args.task!r} 未注册抽取器", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    extractor = EXTRACTORS[args.task]
    eval_set = Path(args.eval_set) if args.eval_set else DEFAULT_EVAL_SET
    out = Path(args.out) if args.out else SOLUTION_ROOT.parent / "docs" / "REPORT.md"
    try:
        run = evaluate(
            eval_set,
            task=args.task,
            extractor=extractor.extract,
            extractor_chunked=extractor.extract_chunked,
        )
    except (EvalSchemaError, FileNotFoundError) as exc:
        print(f"[sai-eval] 评测集不可用：{exc}", file=sys.stderr)
        return EXIT_HARNESS_ERROR
    markdown = report_mod.render_full_report(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown + "\n", encoding="utf-8")
    print(f"[sai-eval] 报告已生成：{out}", file=sys.stderr)
    print(json.dumps(report_mod.summary_dict(run), ensure_ascii=False), file=sys.stderr)
    gate = run.gate
    return gate.exit_code() if gate is not None else EXIT_HARNESS_ERROR


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "check":
        eval_set = Path(args.eval_set) if args.eval_set else DEFAULT_EVAL_SET
        try:
            return cmd_check(eval_set)
        except (EvalSchemaError, FileNotFoundError) as exc:
            print(f"[sai-eval] 评测集不可用：{exc}", file=sys.stderr)
            return EXIT_HARNESS_ERROR
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
