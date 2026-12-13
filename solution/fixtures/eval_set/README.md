# 评测集：`visit_minutes.jsonl`

30 份**完全虚构**的拜访纪要 + 人工标注，另附 10 条植入的 schema 期望样本，共 40 行。
一行一个 JSON 对象，用 `kind` 区分：

| `kind` | 数量 | 说明 |
| --- | ---: | --- |
| `document` | 30 | 输入 + 分段 + 人工标注（gold） |
| `schema_expectation` | 10 | 原始抽取输出的 schema 判定样本（应判合规 3 条、应判不合规 7 条） |

> 全部数据虚构：会员企业用「会员企业·甲/乙/…」这类占位名，人名用「客户·张总」这类
> 角色化代称，金额随意设定。**不含真实个人信息、真实企业信息与客户名称。**
> 任何一行都可以用 `pii.py` 的正则重新扫描复核（`python -m app.modules.sai.eval check`）。

## `document` 字段

| 字段 | 说明 |
| --- | --- |
| `doc_id` | `VM-001` … `VM-030` |
| `category` | `首次拜访` / `需求沟通` / `带看与复访`（各 10 份） |
| `style` | `transcript`（对话转写，有说话人轮次）或 `handwritten_notes`（手写要点，无轮次） |
| `title` | 纪要标题（虚构） |
| `recorder` | 记录人（我方经纪人，虚构） |
| `org_alias` | 会员企业占位名（虚构） |
| `visit_round` | 第几次到访 |
| `raw_text` | 完整转写（1500–12000 字） |
| `segments` | 分段数组，`seq` 从 1 连续编号，每段有 `speaker` 与 `text` |
| `labels` | 标准答案（见下） |
| `notes` | `amount_violation=<seq>...` 标注金额越界分段；另记 `style=` |

## `labels` 标准答案

| 字段 | 结构 | 口径 |
| --- | --- | --- |
| `needs` | `[{need_type, summary, evidence_seqs}]` | `need_type` ∈ 场地 / 价格 / 服务 / 资源对接 / 其他；只标注**客户明确表达的需求句** |
| `decision_makers` | `[{name, role, evidence_seqs}]` | `role` ∈ 决策人 / 影响人 / 使用人 / 对接人 / 待确认；每份文档 ≥ 2 人 |
| `next_steps` | `[{action, owner_side, evidence_seqs}]` | `owner_side` ∈ 客户方 / 我方 |
| `evidence_seqs` | `[seq...]` | 该文档全部标注引用的分段并集（旁证：每条标注的 `evidence_seqs` 必须是它的子集） |

标注由 `tools/make_eval_set.py` 里的人工叙事计划（`_plans()`）落定：每个 beat 先写清
"这里要表达什么需求 / 谁是什么角色 / 谁承诺了什么"，再用独立的实现词表把文字写出来。
抽取器里另有一套更粗糙的关键词表，两者不共享、互不 import。

## `schema_expectation` 字段

| 字段 | 说明 |
| --- | --- |
| `doc_id` | 该样本声称来自哪份文档（仅作标签，不参与抽取） |
| `expect_valid` | 这条原始输出应否通过 schema 校验 |
| `defect` | 不合规时的缺陷描述（中文，买家可直接读） |
| `payload` | 原始输出对象（被拿去跑真实的 pydantic 校验） |

## 分布核对

```bash
cd solution
python -m app.modules.sai.eval check
```

输出 JSON 里 `layout` 给出实测的 30 份 / 10-10-10 / 5 手写 / 13 份超阈值 / 长度区间，
`pii_clean` 给出手机号与邮箱扫描结果。

## 改评测集要注意

1. **不要为了让指标好看而改标注**：门槛是用来暴露问题的，改标注等于改考卷。
2. 改完必须重跑 `python -m app.modules.sai.eval run --task visit_minutes`，
   用新数字覆盖 `reports/report.json` 与 `REPORT.md`，禁止保留旧的最好值。
3. `segments` 的 `seq` 必须从 1 连续，且每条标注引用的 `seq` 必须存在（加载器会拒绝）。
4. 同一文档内不要出现完全相同的分段文本（会让"文本包含"式的证据校验失真，加载器会报错）。
5. 重新生成：`python tools/make_eval_set.py`（固定种子，逐字节可复现）。
