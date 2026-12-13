# visit_minutes 抽取质量离线评测（交付 README）

本目录是 `visit_minutes`（拜访纪要抽取）的**离线评测框架 + 虚构评测集 + 规则基线抽取器**。
它回答一个问题：把一段拜访纪要交给抽取器，抽出来的 `needs / decision_makers /
next_steps / amounts / evidence_seqs` 到底有多准，**切块与不切块**两条路径差多少，
以及不达标时能不能自动拦住。

一句话结论（实测）：三条签约门槛全部达标（Schema 100%、needs 召回 100%、臆造率 1.53%）；
needs 精确率从第一轮的 **15.83%** 提升到 **92.94%**（同一冻结评测集、同一命中判据），
做法是给关键词投票加一道**句式过滤**（疑问句 / 模糊表达 / 金额行 / 角色自述 / 无需求谓词 /
重复陈述），而不是删词表或改标注。剩余 6 条假阳性集中在手写要点样式的填充区，
已在报告第 8 节与错误分析 E14 逐条写明。

> **数据声明**：评测集 30 份文档全部为**虚构数据**（虚构会员企业、虚构人名、虚构金额），
> 不含真实个人信息、真实企业信息，也不含客户名称。手机号 / 邮箱正则扫描 0 命中。

---

## 1. 交付物清单

| 路径 | 内容 |
| --- | --- |
| `app/modules/sai/eval/` | 评测框架：schema、JSONL 加载、12 项指标、切块、门槛、报告渲染、CLI |
| `app/modules/sai/extractors/` | 规则基线的 `visit_minutes` 抽取器 + 金额守卫 |
| `app/modules/sai/models/` | 对外契约（`EvalReport` 结构 + 接口桩，见第 7 节） |
| `fixtures/eval_set/visit_minutes.jsonl` | 30 份虚构输入与人工标注 + 10 条植入的 schema 期望样本（40 行） |
| `fixtures/eval_set/README.md` | 评测集字段说明、标注口径、分布核对表 |
| `tools/make_eval_set.py` | 评测集生成脚本（固定种子，逐字节可复现；标注来自人工叙事计划） |
| `tests/` | 93 个 pytest 用例（每条验收标准一组 + 指标实现逐条核对 + needs 句式过滤 29 条） |
| `reports/report.md` / `report.json` | 一次真实运行的报告（Markdown / JSON） |
| `docs/REPORT.md` | 第二轮评测报告（**由 `report` 子命令渲染**，中文，含全量指标、首轮/本轮对比、假阳性分类） |
| `docs/ERROR_ANALYSIS.md` | 14 条错误样例分析（原文片段 / 错误输出 / 原因分类）+ 420 条假阳性分类表 |
| `SHA256SUMS` | 交付树逐文件 SHA-256 |

## 2. 如何运行评测

在**本交付目录根下**执行。`solution/` 是包根（里面就是 `app/`），所以用 `PYTHONPATH`
指向它即可，不需要 `cd`：

```bash
python -m pip install -r solution/requirements.txt
```

```bash
PYTHONPATH=solution python -m app.modules.sai.eval run --task visit_minutes
```

Windows（cmd / PowerShell）下可以在同一条命令前用 `set` 设置变量，再把上面的命令原样跑一遍：

```bash
set PYTHONPATH=solution && python -m app.modules.sai.eval run --task visit_minutes
```

跑一轮评测的等价显式写法（指定评测集与输出目录）：

```bash
PYTHONPATH=solution python -m app.modules.sai.eval run --task visit_minutes --eval-set solution/fixtures/eval_set/visit_minutes.jsonl --out-dir solution/reports
```

- 产物写到 `solution/reports/report.md` 与 `solution/reports/report.json`，同时把 Markdown 打到 stdout。
- 退出码：`0` 全部门槛通过；`2` 有门槛未达标；`3` 评测集不可用或任务未注册。

只想校验评测集（分布 + 手机号/邮箱扫描）而不跑抽取：

```bash
PYTHONPATH=solution python -m app.modules.sai.eval check
```

重新生成交付报告 `docs/REPORT.md`（**报告由这条命令渲染，不要手改**；改代码后重跑一次即可
让报告与实现同步）：

```bash
PYTHONPATH=solution python -m app.modules.sai.eval report --task visit_minutes
```

## 3. 如何测试

在本交付目录根下执行（交付树自带 `pytest.ini`，`tests/` 与 `solution/` 同级）：

```bash
python -m pytest -q
```

实测：**93 passed**（`python -m pytest -q`，Python 3.13.15，在交付目录根下执行）。

| 验收标准 | 测试 |
| --- | --- |
| #1 30 份且分布符合要求，正则扫描不含手机号/邮箱 | `tests/test_criteria_01.py` |
| #2 报告含全部指标与切块路径对比表 | `tests/test_criteria_02.py` |
| #3 门槛未达标时命令返回非零退出码 | `tests/test_criteria_03.py`（含真实子进程退出码验证） |
| #4 错误样例分析 ≥ 10 条，每条含原文片段/错误输出/原因分类 | `tests/test_criteria_04.py` |
| 指标实现本身的正确性 | `tests/test_metrics.py` |
| 加载器 / schema / 切块 | `tests/test_loader_schema_chunking.py` |
| **needs 句式过滤的四个阶段 + 冻结集回归护栏** | `tests/test_needs_filter.py`（29 条） |

## 4. 评测集构成（实测）

| 项 | 实测 | 要求 |
| --- | ---: | --- |
| 文档数 | 30 | 30 |
| 首次拜访 / 需求沟通 / 带看与复访 | 10 / 10 / 10 | 10 / 10 / 10 |
| 转写长度区间 | 1600–7792 字 | 1500–12000 字 |
| 超过切块阈值（> 4000 字） | 13 份 | ≥ 5 份 |
| 手写要点样式（无说话人轮次） | 5 份 | 5 份 |
| 植入的 schema 期望样本 | 10 条（应判不合规 7 条） | — |
| 手机号 / 邮箱正则扫描 | **0 命中** | 0 命中 |

每份文档的人工标注：`needs`（含 `need_type` 与证据分段）、`decision_makers`（含 `role`）、
`next_steps`（含 `owner_side`）、`evidence_seqs`。标注口径见
`fixtures/eval_set/README.md`。

## 5. 实测指标（不切块路径 = 生产默认路径）

| 指标 | 本轮实测 | 第一轮 | 门槛 | 结论 |
| --- | ---: | ---: | --- | --- |
| Schema 通过率 | **100.00%**（40/40） | 100.00% | ≥ 98% | ✅ |
| needs 召回率（micro） | **100.00%**（79/79） | 100.00% | ≥ 85% | ✅ |
| 臆造率 | **1.53%**（4/262） | 0.59% | ≤ 5% | ✅ |
| needs 精确率（micro） | **92.94%**（79/85） | 15.83% | — | 见下方说明 |
| needs F1（micro） | 96.34% | 27.33% | — | |
| needs 精确率（macro） | 93.48% | 20.20% | — | |
| 决策人 role 准确率 | 100.00%（54/54） | 100.00% | — | |
| next_steps 召回率 | 85.07%（57/67） | 85.07% | — | 未变（本轮只改 needs 层） |
| next_steps 精确率 | 47.90%（57/119） | 47.90% | — | 未变 |
| owner_side 准确率 | 98.25%（56/57） | 98.25% | — | |
| evidence_seqs 有效率 | 100.00%（268/268） | 100.00%（610/610） | — | 引用条数随 needs 去重下降 |
| 金额拦截次数 | 1（命中标注违规 1/1，误拦 0） | 1 | — | |

needs 按 `need_type`（本轮）：

| need_type | 标注 | 预测 | 命中 | 精确率 | 召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 场地 | 25 | 25 | 25 | 100.00% | 100% |
| 价格 | 22 | 22 | 22 | 100.00% | 100% |
| 服务 | 15 | 15 | 15 | 100.00% | 100% |
| 资源对接 | 17 | 23 | 17 | 73.91% | 100% |

**needs 精确率 15.83% → 92.94% 是怎么来的（可复核，不粉饰）**：命中判据完全没变（"类型相同
**且** 预测引用的证据分段落在该条标注的证据分段上"），评测集与标注一个字节都没改。改的是
抽取器：关键词投票之后加了四道句式闸门（陈述句式 / 非元信息 / 需求谓词 / 同文档去重）。
第一轮 420 条假阳性的逐条成因分类是：只有话题词没有需求谓词 264、疑问句 71、模糊表达 32、
金额行 22、重复陈述 17、元信息句 13、否定式 1（见 `docs/ERROR_ANALYSIS.md` 与
`docs/REPORT.md` 第 4 节，两张表由程序在同一条冻结集上算出）。

**剩余 6 条假阳性不粉饰**：全部是 `资源对接`，全部出现在 5 份手写要点文档的填充区
（seq 11 之后；人工标注只标了 seq 1–10 的核心诉求）。句式上它们确实是需求陈述，
可以用"手写要点只认前 10 段"的规则消掉——但那是对着这份评测集的排版写规则，换一份
真实纪要即失效，所以**没有做**。

**同时注意**：臆造率从 0.59% 升到 1.53%（仍远低于 5% 门槛）。这不是变差了，是**分母变了**：
分母从 676 条预测降到 262 条（needs 预测从 499 条降到 85 条），而 4 条"无标注对应且引用
分段无词面依据"的条目一条都没少，比例自然上升。这 4 条**全部在 `decision_makers` 分组**
（needs 与 next_steps 分组的臆造数都是 0），与 needs 层无关。

## 6. 切块 vs 不切块

| 指标 | 不切块 | 切块 | 差值 |
| --- | ---: | ---: | ---: |
| Schema 通过率 | 100.00% | 100.00% | 0 |
| needs 精确率 | 92.94% | 92.94% | 0 |
| needs 召回率 | 100.00% | 100.00% | 0 |
| 决策人 role 准确率 | 100.00% | 100.00% | 0 |
| next_steps 召回率 | 85.07% | 85.07% | 0 |
| next_steps 精确率 | 47.90% | 54.81% | **+6.91pp** |
| owner_side 准确率 | 98.25% | 98.25% | 0 |
| evidence_seqs 有效率 | 100.00% | 100.00% | 0 |
| 臆造率 | 1.53% | 1.62% | +0.09pp |
| 金额拦截次数 | 1 | 1 | 0 |

实测 **13 份**文档在切块路径上真正被切开（共 26 个块），其余 17 份两条路径输入相同。
报告 JSON 的 `chunked_docs` 字段列出每一份被切开文档的分块区间，可逐条核对。

**怎么读**：切块路径唯一的可见差异是 next_steps 精确率高 6.91pp，来源是合并阶段
按动作文本去重（`ERROR_ANALYSIS.md` E8/E9 说明这也会**丢**真实步骤，所以不是纯粹的
收益）。其余指标打平是因为本切块器切在句子边界上、不切断句子——真实 token 窗口切块
会切断句子，所以这里测出的差距是真实代价的**下界**，不是等号。

## 7. 对接点（接口桩）

本单是纯离线评测，不连任何外部系统：

| 对接点 | 现状 | 接入方式 |
| --- | --- | --- |
| 平台统一 runner（S5-EVAL） | **未就绪**，用本地 runner | 命令行与产物格式已固定：`run --task <task> --eval-set <jsonl> --out-dir <dir>`，产物 `report.json` 即统一 runner 要的载荷 |
| 模型抽取器 | **未接入**，用规则基线 | 把 `extract(doc) -> ExtractOut` 与 `extract_chunked(doc)` 两个函数注册进 `app/modules/sai/extractors/__init__.py` 的 `EXTRACTORS`，框架其余部分不动 |
| CRM / 知识库 / 业务工作台 | 本单不需要 | — |
| HTTP 接口 | `app.modules.sai.models.build_stub_app()` 只抛异常并说明未提供 ASGI 应用 | 接 FastAPI 时把 `EvalReport` 挂到 `/api/v1/sai/eval/summary` |

## 8. 已知边界（逐条诚实）

1. **基线的分数不是模型的分数**：本交付的抽取器是规则基线，needs 精确率 92.94%、
   next_steps 召回 85.07% 是**基线**的实测值；换接入模型后必须重跑，不能沿用本文数字。
2. **next_steps 召回损失全部来自手写要点样式**：实测 10 条漏召回 10 条都来自
   5 份手写文档的"待办（我方）/（对方）"行（E8）。本轮只改 needs 层，此项未动。
3. **切块路径的差距是下界**：切块器在句子边界切、不切断句子，真实 token 窗口切块
   损失更大，需要换成真实切块器后重测。
4. **评测集是模板化生成**：文字由 `tools/make_eval_set.py` 的人工叙事计划 + 模板拼出，
   标注来自叙事计划而非事后拟合。模板化带来的泛化风险已在 E12/E14 披露；买家换写法
   抽查时分数可能下降。
5. **10 条植入 schema 样本由人工写**：它们让 Schema 通过率有真实分母，但样本量小，
   100% 只代表"这次跑的这套输出没有 schema 违规"。
6. **只评测 `visit_minutes`**：`pricing_inquiry` 等其它任务未注册抽取器，命令会以
   退出码 3 明确拒绝，不会静默改评别的任务。
7. **needs 句式过滤的词表依赖中文表达习惯**：`最关心/要的是/卡在/关心/偏好/感兴趣/讨论过`
   等需求谓词是中国大陆商务口语的写法；换语种或极端口语化表达需要重新收集谓词，
   与 E11（角色词表）是同一类风险。
8. **不包含**：真实客户系统联调、生产性能指标（QPS / 延迟）、模型训练与微调、
   S5-EVAL 统一 runner 的真实接入（依赖工单未就绪）。
9. **不自动提交**：仓库与 `evidence/DELIVERY.json` 由人复核后提交，交付流程不代提交。

## 测试与证据

- 测试源码随交付提供在 `tests/`（同一份也留在项目源目录 `Projects/2612/tests/`），已真实执行；每条验收标准对应的测试节点见第 4 节与 `PLAN.md` 第 5 节。
- 真实执行记录：项目 `evidence/RUNLOG.json`；逐条证据表：`evidence/CRITERIA_EVIDENCE.md`；质量门禁：`evidence/QUALITY_REPORT.md`。
- 交付树自校验：`SHA256SUMS` 列出交付树内每个文件的 SHA-256（`evidence/MANIFEST.md` 同源）。
