# 执行计划 — #2612 【S5-SAI-032】会员空间平台 · 拜访纪要虚构评测集与抽取质量离线评测

- 生成时间（UTC）：`2026-12-13T01:15:24Z`
- 状态：`planned`
- 平台元信息：类别 `ml` · 难度 `hard` · 预算 $165.00（16500 分） · 托管 `funded`
- 原始详情缓存：`Research/raw/details/2612.json`

## 1. 本单摘要

为 visit_minutes 建立离线评测，评测集按评测模块约定的 JSONL 格式登记，命令接入其统一 runner（未就绪时先用本地 runner）。评测集全部虚构：30 份输入（首次拜访 10、需求沟通 10、带看与复访 10；转写长度 1500–12000 字，其中 5 段超过切块阈值，另有 5 份为手写要点），每份人工标注 needs、decision_makers、next_steps 的标准答案与证据分段。命令 python -m app.modules.sai.eval run --task visit_minutes 输出：Schema 通过率；needs 按 need_type 的精确率与召回率；决策人 role 准确率；next_steps 召回率与 owner_side 准确率；evidence_seqs 有效率（引用分段确实包含相关内容，按标注比对）；臆造率（标

## 2. 交付族与套件

- 交付族：**`generic_python`** — 通用 Python 交付（无专用套件，从零搭）
- 判定置信度：0.28
- 得分：cleaning_rules=2.27，mapper_reconcile=0.0，statemachine_api=1.0，generic_python=0.9
- 套件：`（无，从零搭建）`（可用：False）
- 套件提示：最高专业分 2.3 < 门槛 3：按通用 Python 交付处理
- 判定信号：
  - [body] README ×3 (+0.9)

## 3. 验收标准清单（买家逐条核对的就是这些）

- [ ] **#1**（unknown）评测集 30 份且分布符合要求，经正则扫描不含手机号、邮箱格式字符串
- [ ] **#2**（unknown）报告包含上述各项指标与切块路径对比表
- [ ] **#3**（test_assertable）门槛未达标时命令返回非零退出码（测试）
- [ ] **#4**（test_assertable）错误样例分析至少 10 条，每条含原文片段、错误输出与原因分类

## 4. 交付文件清单（`Projects/2612/` 内）

- `deliverable/README.md`
- `deliverable/SHA256SUMS`
- `solution/<module>/core.py            # 业务实现`
- `tests/test_<module>.py               # pytest 用例`
- `evidence/RUNLOG.json                 # assemble 阶段真实执行记录（自动生成）`
- `evidence/QUALITY_REPORT.json         # 质量门禁报告（自动生成）`
- `evidence/CRITERIA_EVIDENCE.md        # 验收标准 → 证据表（自动生成）`
- `evidence/DELIVERY.json               # 平台提交载荷（自动生成，不自动提交）`
- `evidence/SUBMIT_COMMAND.txt          # 人工提交命令（自动生成，不自动执行）`

## 5. 测试计划（验收标准 → 测试名）

> 下表是**计划**，不是结果。`status=planned` 表示尚未有真实执行证据；
> `assemble` 阶段只有 RUNLOG 里真实出现并通过的测试节点才能把状态改成 `covered`，
> 否则必须标记 `MISSING` 并阻塞交付。

| # | 类型 | 验收标准 | 计划测试节点 | 状态 |
| ---: | --- | --- | --- | --- |
| 1 | unknown | 评测集 30 份且分布符合要求，经正则扫描不含手机号、邮箱格式字符串 | `tests/test_criteria_01.py::test_c01` | planned |
| 2 | unknown | 报告包含上述各项指标与切块路径对比表 | `tests/test_criteria_02.py::test_c02` | planned |
| 3 | test_assertable | 门槛未达标时命令返回非零退出码（测试） | `tests/test_criteria_03.py::test_c03` | planned |
| 4 | test_assertable | 错误样例分析至少 10 条，每条含原文片段、错误输出与原因分类 | `tests/test_criteria_04.py::test_c04` | planned |

## 6. 时间线（72 小时窗口，内部硬截止 48 小时）

- 平台硬截止（hand-in）：`2026-12-16T01:15:24Z`（剩余 72.0 小时，档位 `ok`）
- 内部硬截止：`2026-12-15T01:15:24Z`（留 24.0 小时做人工复核与提交）
- 截止依据：`assumed award at now + 72h`；窗口估算：True

| 阶段 | 计划时点（UTC） | 距离中标 | 要做什么 |
| ---: | --- | ---: | --- |
| 0 · 计划与脚手架（intake + scaffold） | `2026-12-13T01:15:24Z` | 0h | 生成 PLAN.md、复制套件、建立可运行的空测试骨架 |
| 1 · 核心实现 + 第一条验收标准 | `2026-12-13T09:15:24Z` | 8h | 实现主导功能，先让验收标准 #1 有真实测试通过 |
| 2 · 覆盖全部验收标准 | `2026-12-13T21:15:24Z` | 20h | 逐条补测试；每条的规定阈值（条数 / 性能 / 边界）都要实测 |
| 3 · 冻结功能（feature freeze） | `2026-12-14T09:15:24Z` | 32h | 不再加功能，只修 bug；README 与对照表同步 |
| 4 · 证据固化（assemble） | `2026-12-14T17:15:24Z` | 40h | 跑 assemble：RUNLOG + 质量门禁 + DELIVERY.json，缺证据的条目必须补齐 |
| 5 · **内部硬截止**（internal deadline） | `2026-12-15T01:15:24Z` | 48h | 此时间点之后只允许人工复核与提交，不允许再改代码 |
| 6 · 人工复核 + 提交 | `2026-12-15T09:15:24Z` | 56h | 人工阅读 DELIVERY.json 与 QUALITY_REPORT.md，执行 SUBMIT_COMMAND.txt 中的命令 |
| 7 · 平台硬截止（hand-in window） | `2026-12-16T01:15:24Z` | 72h | 超时 = 本单失败 + 整账号暂停 30 天；必须在此之前提交 |

> **错过窗口的代价**：本单判失败，且该账号被平台暂停 **30 天**。因此 intake 在剩余时间低于
> `18` 小时时**拒绝开工**；内部硬截止之后只允许复核与提交，不再改代码。

## 7. 我们**不会**声称的内容（诚实边界）

- **不声称有专用套件支撑**：本单未命中已有套件，从零搭建，复用度低于其他三类交付族，工期风险更高。
- **不声称对接真实客户系统**：所有外部依赖（CRM / 员工目录 / 合同台账 / 数据库）均用接口桩或 mock；README 会写明对接点与替换方式。
- **不使用真实数据**：全部样例为虚构数据；交付物中不出现客户名称，不含任何真实个人信息或企业信息。
- **不声称图像类证据**：本流水线不读取、不生成、不保存任何图片；所有证据均为文本 / JSON / 日志。
- **不声称未跑过的测试通过**：`evidence/RUNLOG.json` 只记录真实执行过的命令与其真实输出；没有证据的验收标准一律标记 `MISSING` 并阻塞交付，绝不编造测试结果。
- **不声称生产级性能**：除非本单明确要求并有实测记录，否则不给出 QPS、并发、端到端时延等生产环境数字。
- **不声称完整实现跨工单依赖**：依赖的其他工单只提供接口桩，联调与真实集成不在本单范围。
- **不自动提交**：`assemble` 只生成 `DELIVERY.json` 与提交命令文本，提交动作必须由人工执行并确认。

## 8. 保密与数据约束（原文）

```text
【数据与保密】只用虚构的测试数据，不得使用任何真实个人信息或企业信息；交付物中不出现客户名称；本单信息仅用于完成本单。
```

---

下一步：`python -m execution_engine.cli scaffold 2612` → 在 `solution/` 写代码、在 `tests/` 写测试 → `assemble`。
