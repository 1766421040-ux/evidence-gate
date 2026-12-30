# EvidenceGate

简体中文 · [English](README.en.md) · [![Verify EvidenceGate](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml)

**在线演示**　[检查时区冲突](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate.html) · [找出 30 天背后的错引](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate-retention.html) · [全部项目](https://1766421040-ux.github.io/1766421040-ux/#projects)

EvidenceGate 用来检查检索问答系统在什么情况下应该回答、继续搜索、请求澄清或拒答。它把一次决策放回原始材料中，分别检查检索器有没有漏掉关键条款、模型有没有读对数值，以及引用是否指向问题指定的产品、版本和日期。

[下载证据核对页](https://raw.githubusercontent.com/1766421040-ux/evidence-gate/main/docs/witness.html) · [下载表格回放](experiments/retention/demo.html?raw=1) · [查看模型的三次错误](docs/demo.md)

将回放另存为 `.html` 文件即可离线使用。

![CST 查询的两种结果。按编号读前四条得到同一偏移，按地区轮询只读两条就找到冲突](docs/preview.png)

## 先复现一次漏检

2026 年 3 月 31 日，Fig-913 的 Team 套餐保留多少天审计日志？[模拟目录](examples/retention.json)的前四条中，只有 `doc-110` 仍然有效，写着 30 天。第五条 `doc-114` 对同一套餐给出 60 天，也在生效。只根据检索结果打分，回答 30 天能拿满分。

在仓库根目录执行下列命令。本文中的复算命令只需 Python 3.10+ 标准库，无需模型或 GPU。

```sh
PYTHONPATH=src python3 -m evidence_gate.catalogue examples/retention.json
```

输出中，`legacy_rule` 引用 `doc-110` 回答 30 天。完整目录的 `read_days` 同时列出 30 和 60，`reason` 为 `conflict`。这道题的检索次数已用完，最终动作是 `abstain`。

## 第五条还没读，什么时候可以停

固定目录版本和查询时间后，两份明确适用、数值不同的材料就能证实冲突。要确认一致或没有适用材料，则必须知道候选集合完整，并且每一份都能判读。尚未发现冲突时，如果预算用尽仍有候选未读、索引不完整或有条款读不懂，[核对程序](src/evidence_gate/witness.py)就把问题列为**未决**。相似度最高的几条材料无法证明全库一致。若上游错误排除了适用条款，核对程序也无法补回。

在离线页选“合成政策 · 第五条”，把预算从 4 调到 5。也可以在终端比较两次结果。

```sh
PYTHONPATH=src python3 scripts/witness_probe.py inspect --policy Pear-813/five_split --limit 4
PYTHONPATH=src python3 scripts/witness_probe.py inspect --policy Pear-813/five_split --limit 5
PYTHONPATH=src python3 scripts/witness_probe.py inspect --zone CST --order region --limit 4
```

第三条命令复现页首截图。2025 年 1 月 15 日 UTC 12 时，29 个时区都使用 `CST`。按编号读前四条都得到 UTC−06:00。按地区轮询，先读墨西哥的 `America/Bahia_Banderas`，再读 `Asia/Macau`，就会看到 UTC−06:00 和 UTC+08:00。换成同一时刻的 `EST`，必须读完 17 条才能确认一致。

[IANA 2026f 时区库](https://data.iana.org/time-zones/theory.html)的 312 个时区在 14 个时点共形成 527 组字母缩写查询，其中 47 组有多种偏移。下表每题最多读 4 条明细，每次 1 条。确认一致时必须引用全部适用编号。

| 查阅方式 | 明细读取数 | 正确 | 错误 | 未决 | 证实冲突 / 47 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 把编号前四条当作完整目录 | 1,256 | 383 | 144 | 0 | 26 |
| 按编号查阅，核对完整性 | 1,247 | 383 | 0 | 144 | 26 |
| 按地区轮询，核对完整性 | 1,195 | 404 | 0 | 123 | 47 |
| 优先拉开经度，核对完整性 | 1,188 | 403 | 0 | 124 | 46 |

第一行的 144 次错误中，21 次把冲突判成一致，123 次数值正确但引用不全。取消上限后，按编号查到冲突就停，读取 2,113 条。地区轮询读取 1,937 条，少了 8.3%。两种方法都答对 527 组。换成 162 道合成政策题，使用相同的范围索引，完整扫描需要 324 条，遇到冲突就停需要 290 条。

**成本怎么算。** 排序只看候选编号及公开元数据，取回一页就计入整页。建库、取回候选清单和事后复核另计。页面模拟读取过程，Python 实验按请求从 SQLite 取偏移。时区偏移入库时已知，直接存入覆盖索引就能答对 527 组，无须再取明细。提前停止适合查阅原文或再次判读有额外成本的场景。这组实验没有测量线上时延。

[停止条件、随机顺序与最坏情况](docs/witness.md) · [实验设定](experiments/witness/protocol.json) · [完整计数](experiments/witness/summary.json) · [时区数据来源](THIRD_PARTY_NOTICES.md#time-zone-transfer-experiment)

## 分开检查检索和阅读

### 相同的检索结果能支持不同答案吗

18 个合成产品共 162 份目录，每份 16 条材料。原检索器按词项重合度取前四条。固定语法规则根据这些材料决策，按可见材料打分，**162 次都对**。用完整目录复核同一批输出，只对了 **77 次**。

162 题只有 91 种不同的模型输入。若相同输入必须给出相同输出，每组即使事后选最常见的完整目录答案，合计也只能答对 130 题。再要求同时符合眼前材料，上限降至 77。这个上限只适用于本批样本和这套完整引用要求。

```sh
PYTHONPATH=src python3 scripts/catalogue_depth.py --case Alder-819/split
```

在 `Alder-819/split` 中，第一条已过期，第二条写着 7 天，第六条才出现 45 天。随着检索加深，规则先拒答，再回答，最后又拒答。全组从读 1 条增加到 2 条，总分都为 57/162，但有 17 题改对、17 题改错。54 道应拒答的题中，冒答从 13 次增加到 28 次。[检索深度实验](docs/catalogue.md)保留了逐题变化。上节的提前停止实验先筛候选再按编号查阅，两节的“前四条”可能不同。

### 模型拒答时，真的读出了冲突吗

固定 V3.1 LoRA 权重，在 162 道固定句式题之外，另看 36 道 AI 辅助编写的英语改写题，每道改写题有 7 至 9 份材料。两组的剩余检索次数均为零。下表要求同一个输出既符合可见材料，也符合完整目录。最后两列只统计改写题。

| 方法 | 固定句式 / 162 | 改写题 / 36 | 可答时答对 / 18 | 应拒答却回答 / 18 |
| --- | ---: | ---: | ---: | ---: |
| 原检索前四条交给模型 | 25 | 12 | 0 | 0 |
| 筛选适用范围、统一日期后交给模型 | 144 | 17 | 3 | 4 |
| 再用规则拦截不合要求的回答 | 144 | 21 | 3 | 0 |
| 直接用范围规则读目录 | 162 | 35 | 17 | 0 |

筛选保留了改写题中全部 51 条适用材料，模型却只答对 3 道可答题。规则拦下 7 个错误回答，其中 4 道本该拒答，另 3 道本来可以回答，所以总分只增加 4 道。

[逐条阅读实验](docs/reader.md)在看过上述结果后使用同一批题。逐份读原文时，9 道冲突题全都拒答，却没有一次读全双方的天数。先用规则把可识别条款改写成训练句式再分开读，才有 8 次查明冲突。这样做花了 60 次模型调用，通过 35/36 题。直接执行同一套范围规则也能通过 35 题。

按动作计分时，`x29` 因读不懂一份文件而拒答，恰好得分。`x05` 也有一条读不懂，三份文件实际都写着 21 天，拒答失分。若要求给出能复核的依据，范围规则只能确认 34 题，2 题未决。这批题已用于方案分析。

```sh
PYTHONPATH=src python3 scripts/catalogue.py verify
PYTHONPATH=src python3 scripts/catalogue.py verify --case x05 --method scope_rule
PYTHONPATH=src python3 scripts/reader_probe.py verify --case x29 --method template_separate
PYTHONPATH=src python3 scripts/export_catalogue.py --output runs/catalogue.html
```

第一条命令复核 970 份已保存的模型输出。打开生成的 `runs/catalogue.html` 可逐题对照原文和模型输出。[全部方法与分母](experiments/catalogue/summary.json)中，`local_ok` 看可见材料，`global_ok` 看完整目录，`strict` 要求两者同时通过。

## 公开表格中，答案正确也可能引错位置

[打开表格](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate-retention.html)，选“登录”和 P2，保留 Free、P1、P2 的列序。先看模型选中了哪一格，再看天数。

[微软 Entra 的这版表格](experiments/retention/provenance.md)中，P1、P2 的普通登录记录都保留 30 天。问的是 P2，Qwen3-14B 却选中了 P1。程序从所引单元格读出 30 天。另一次独立调用直接问天数，模型也选了 30 天。只核对数字会放过这次错引。

| 计分方式 | 只在表头写许可证 | 每格重复许可证 |
| --- | ---: | ---: |
| 引对报告和许可证 / 108 | 81 | 106 |
| 按引文读出正确值 / 108 | 96 | 106 |
| 独立选对答案，原菜单 / 108 | 79 | 67 |

[首轮](experiments/retention/README.md)把 18 个事实各换 6 种列序，两种标法分别进行选格和选值，共 432 次独立请求。题干已给出报告和许可证，按这两个字段查表即可找对全部 108 个位置。

给每格补上许可证后，为什么引对位置的次数增加，直接答对的次数反而少了 12 次？把六个选项连同编号倒过来排，再比较两种标法，答对的次数从 68 升到 76。[更换选项的对照实验](experiments/retention/menus/README.md)保留了新增的 660 次推理记录。原来的降幅取决于菜单怎么写。只写表头时，108 次提问里有 44 次换四种菜单都答对，每格标注时有 42 次。

```sh
PYTHONPATH=src python3 scripts/retention.py verify --case signin --plan P2
PYTHONPATH=src python3 scripts/retention.py counterexample
PYTHONPATH=src python3 scripts/retention_menu.py verify --case signin --plan P2
```

## 给定三份材料时，LoRA 学到了什么

在 1,920 条合成样本上微调 Qwen2.5-0.5B-Instruct，用 576 条开发样本选择第 2,400 步。测试按产品留出 60 组，每组有 12 种证据状态，分别配上 0 次或 1 次检索预算。模型直接看到三篇文档并生成一步决策 JSON。改变天数时答案应随之改变，两份材料一致时要同时引用，问题缺少套餐时要先澄清。动作、值和引用集合都匹配才算通过。

| V3.1 测试集 | 严格通过 / 1,440 | 可答时答对 / 720 | 不该回答却回答 / 720 | 整组全对 / 60 |
| --- | ---: | ---: | ---: | ---: |
| 旧版 V2 LoRA | 751 | 184 | 152 | 0 |
| V3.1 LoRA | 1,437 | 720 | 3 | 58 |
| 固定英文语法规则 | 1,440 | 720 | 0 | 60 |

三个错误都出在 3 月 31 日。模型提前引用了 4 月 1 日才生效的政策。例如 `v31-test-g0058:future_b0` 的 `21 days` 和引用都能在原文中找到，问题在于当时还不能用这条政策。

```sh
PYTHONPATH=src python3 scripts/verify_v31_release.py --root .
PYTHONPATH=src python3 -m evidence_gate.cli serve \
  --report experiments/v31/confirmation/report.json --port 8766
```

第一条命令从保存的输出复算选模和七项验收指标。第二条启动只读回放。在 <http://127.0.0.1:8766> 选 `selected-v3`，筛选“未通过”即可看到三次错误。

[逐条检查引用](docs/demo.md) · [同题对照与七项门槛](docs/results.md) · [开发集选模记录](experiments/v31/selection.json) · [权重与模型卡](artifacts/evidence-v31-lora/)

### 让程序判断生效日

沿用同一份权重，用 12 个新合成产品构造 672 对日期问题。每对只有一题可直接回答。生效日当天可用，截止日当天已过期。

| 输入处理 | 单题通过 / 1,344 | 两题都通过 / 672 | 不该回答却回答 / 672 |
| --- | ---: | ---: | ---: |
| 原文 | 749 | 156 | 77 |
| 仅保留当天有效的材料 | 1,173 | 520 | 17 |
| 只把日期改写到统一的参考日 | 1,012 | 340 | 0 |
| 先过滤，再改写日期 | 1,344 | 672 | 0 |

唯一相关材料恰好从查询当天生效时，过滤前后模型都答错了全部 96 题。程序将有效区间改写为覆盖参考日的一段时间后，这 96 题才全部答对。处理依赖可信的日期字段，1,344 行最后只剩 288 种模型输入。固定语法规则也能全部通过。

```sh
PYTHONPATH=src python3 scripts/date_shortcut.py
PYTHONPATH=src python3 scripts/calendar_probe.py verify
PYTHONPATH=src python3 scripts/export_calendar.py --output runs/calendar.html
```

第一条命令故意排除所有当月生效的文件，对过期文件却仅在截止日当天排除。这条错误规则在旧训练集和开发集上照样全对，到压力测试却错了 384 题。这暴露了旧数据的覆盖缺口，无法判定模型是否使用了同样的线索。可打开 `runs/calendar.html` 回放，参见[两个失败案例](docs/calendar.md)和[日期处理代码](src/evidence_gate/temporal.py)。

## 复算、训练与来源

```sh
PYTHONPATH=src python3 scripts/witness_probe.py verify
PYTHONPATH=src python3 scripts/export_witness.py
PYTHONPATH=src python3 scripts/retention.py verify
```

前两条命令重建时区和政策查询的计数并核对离线页，第三条从保存的候选分数复算表格实验。核对记录无需重做模型推理。另存回放页时请使用尚不存在的输出文件名。

[训练指南](docs/training.md)记录了在 Apple M4 Pro、24 GB 统一内存上用 MPS 训练、评测和恢复的步骤。[数据卡](docs/data_card.md)、[V3.1 协议](docs/v31_protocol.md)与[计分规则](docs/evaluation_protocol.md)说明英文模板、分组和模型可见字段。测试数据现已公开，重跑用于复核历史结果。公开表格与时区记录仅用于各自的评测。

项目参考了 [Agent 学习路线](https://xhslink.cn/o/2OxZZNWduw9)、Self-RAG、RAFT 和 R-Tuning。[选题记录](docs/decision.md)和[来源核对](docs/reference_audit.md)说明借鉴范围。代码与自建合成数据采用 [MIT](LICENSE)，公开数据、底模和适配器的来源与许可见[第三方说明](THIRD_PARTY_NOTICES.md)。
