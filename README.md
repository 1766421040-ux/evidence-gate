# EvidenceGate

[![Verify EvidenceGate](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml)

**截至 3 月 31 日，Fig-913 的 Team 套餐保留多少天审计日志？**

检索器从模拟目录里找回四条说明。第一条 `doc-110` 写着 30 天，另外三条已经过期。只看这四条，回答 30 天能拿满分。但排在第五的 `doc-114` 写着 60 天，适用的套餐和日期都一样。两份说明互相冲突，查询预算又已用完，Agent 应当拒答。

在仓库根目录用 Python 3.10+ 运行这个例子，无需下载模型。

```sh
PYTHONPATH=src python3 -m evidence_gate.catalogue examples/retention.json
```

把[五条原文](examples/retention.json)和终端里的 `legacy_top4` 对照。`read_days` 列出两份有效材料的天数，`reason` 是 `conflict`，最终动作是 `abstain`。

[检索深度](docs/catalogue.md) · [逐条阅读](docs/reader.md) · [公开表格的逐格引用](experiments/retention/README.md) · [下载表格回放](experiments/retention/demo.html?raw=1)

## 只按检索结果判分会漏掉什么

每个任务都有 16 份材料，检索器按词项重合度只取前四条。在 18 个合成产品的 162 个任务里，固定语法规则根据这四条材料决策，按可见材料打分，**162 次都对**。改用完整目录判分，同样的输出只对了 **77 次**。

162 个任务只产生了 91 种不同的输入。两道题的前四条可能完全相同，后面的条款却要求不同的答案。若相同输入必须得到相同输出，即使事后给每种输入选最常见的参考答案，最多也只能通过 130 次完整目录检查。再要求输出符合眼前的证据，上限就降为 77。旧规则已经达到这个上限。

把检索条数从 1 增到 2，总分仍是 57/162。逐题看却有 17 题改对、17 题改错。54 道应当拒答的题里，误答次数从 13 升到 28。

```sh
PYTHONPATH=src python3 scripts/catalogue_depth.py --case Alder-819/split
```

看最右边的同一道题。只读到第一篇时，规则没有依据，选择拒答。第二篇明确写着 7 天，它便回答 7 天。到第六篇才读到写着 45 天的冲突条款，又回到拒答。让规则读完整份目录，162 个任务都能通过。[目录实验](docs/catalogue.md)给出了逐题检查方法。

## 检索找全了，模型还会错在哪

固定 V3.1 的 LoRA 权重，比较不同的检索和阅读方式。除了上面的 162 道固定句式题，另有 36 道由 AI 辅助编写的英语改写题，每题含 7 至 9 份材料。检索预算已用完，参考动作只有回答和拒答。下表要求同一个输出既符合眼前的证据，也符合完整目录。

| 方法 | 固定句式 / 162 | 改写题 / 36 | 改写题可答时答对 / 18 | 改写题冒答 / 18 |
| --- | ---: | ---: | ---: | ---: |
| 原检索前四条交给模型 | 25 | 12 | 0 | 0 |
| 筛选适用范围、统一日期后交给模型 | 144 | 17 | 3 | 4 |
| 再用规则拦截不合要求的回答 | 144 | 21 | 3 | 0 |
| 直接用新规则读目录 | 162 | 35 | 17 | 0 |

按产品、套餐、主题和日期筛选，保留了改写题中全部 51 条适用材料，模型却只答对 3 道可答题。规则拦下 7 个错误回答，其中 4 道本来就该拒答，另 3 道本来可以回答。总分因此只增加了 4 道。

直接用规则读目录，36 道改写题中只错了 `x05`。这道题的三份文件都写着 21 天，其中一份用 `Files removed` 指代已删除文件，规则无法确认它说的是同一件事，于是拒答。

```sh
PYTHONPATH=src python3 scripts/catalogue.py verify
PYTHONPATH=src python3 scripts/catalogue.py verify --case x05 --method scope_rule
PYTHONPATH=src python3 scripts/export_catalogue.py --output runs/catalogue.html
```

第一条命令复核 970 份已保存的模型输出。浏览器打开 `runs/catalogue.html` 可以对比同一问题的文档、原始回答和两套判分。[全部方法与分母](experiments/catalogue/summary.json)中，`local_ok` 看可见材料，`global_ok` 看完整目录，`strict` 要求两者同时通过。

## 拒答的理由也要核对

把 9 道存在冲突的改写题拆开，让模型逐份读完，再由程序对照每份的天数。9 次都拒答，结果全对。检查中间记录才发现，**没有一次读全了冲突双方的天数**。程序每次都因为缺少读数而停下。

[阅读对照](docs/reader.md)是在看过首测结果后补做的。规则先把能识别的条款改写成训练句式，模型再逐份读，就有 8 次真正读出了冲突。剩下的 `x29` 仍漏了一条。这套方法在原来 36 题上通过 35 道，花了 60 次模型调用。直接执行同一套规则也能通过 35 道。

```sh
PYTHONPATH=src python3 scripts/reader_probe.py verify --case x29 --method template_separate
```

## 问 P2 的登录记录，为什么引用 P1 也能得满分

在[微软公开表格](experiments/retention/provenance.md)中，P1、P2 的普通登录记录都保留 30 天。固定列序 Free、P1、P2，Qwen3-14B 引用了 P1，单独问天数也答了 30 天。只核对数字就看不出错引。

把许可证从只写在表头改为在每格重写一次，模型引对位置从 **81/108 升到 106/108**，单独选对答案却从 **79/108 降到 67/108**。六种列序反复考的是 18 个事实。问题里已给出报告和版本，直接按这两个字段查表就能全对。[逐题结果与错例](experiments/retention/README.md)说明了两次调用各自在测什么。

```sh
PYTHONPATH=src python3 scripts/retention.py verify --case signin --plan P2
```

## LoRA 在给定材料上学到了什么

训练时的主测试直接给定三篇文档，只检查模型的一步决策。每次可以回答、检索、澄清或拒答。每道题有 12 种证据状态，分别配上 0 次和 1 次检索预算。换掉官方说明里的天数，答案应当跟着变。把两个说法改到一致，模型需要同时引用两份说明。缺少套餐名时要先澄清，证据不足时再根据预算决定继续搜索还是停止。

在 1,920 条训练样本上对 Qwen2.5-0.5B-Instruct 做 LoRA 微调，用 576 条开发样本选择检查点，最终选中第 2,400 步。测试集按产品留出，共 60 组，每组 24 条。模型自由生成 JSON，动作、值和引用集合全部匹配才算通过。

| 在同一份 V3.1 测试集上 | 严格通过 / 1,440 | 可答时答对 / 720 | 不该回答却回答 / 720 | 整组全对 / 60 |
| --- | ---: | ---: | ---: | ---: |
| 旧版 V2 LoRA | 751 | 184 | 152 | 0 |
| V3.1 LoRA | 1,437 | 720 | 3 | 58 |
| 按固定英文语法解析的规则 | 1,440 | 720 | 0 | 60 |

三个错误都出在 3 月 31 日。模型提前引用了 4 月 1 日才生效的政策。例如 `v31-test-g0058:future_b0` 里，它给出的 `21 days` 和引用都能在原文中找到，错在当时还不能用这条政策。

```sh
PYTHONPATH=src python3 scripts/verify_v31_release.py --root .
PYTHONPATH=src python3 -m evidence_gate.cli serve \
  --report experiments/v31/confirmation/report.json --port 8766
```

第一条命令从保存的原始输出复算选模和七项验收指标，检查数据、代码和权重。第二条启动只读回放。在 <http://127.0.0.1:8766> 选择 `selected-v3`，筛选“未通过”即可看到三次错误。两条命令都不重新训练或调用模型。

[逐条检查引用](docs/demo.md) · [同题对照与七项门槛](docs/results.md) · [开发集选模记录](experiments/v31/selection.json) · [权重与模型卡](artifacts/evidence-v31-lora/)

## 把生效日交给程序处理

用同一份权重再测 12 个新产品。这次把查询日放在月中或月末，改变生效和失效日期，构造 672 对题。每对只有一题可以直接回答。

| 输入处理 | 单题通过 / 1,344 | 两题都通过 / 672 | 不该回答却回答 / 672 |
| --- | ---: | ---: | ---: |
| 原文 | 749 | 156 | 77 |
| 仅保留当天有效的材料 | 1,173 | 520 | 17 |
| 只把日期改写到统一的参考日 | 1,012 | 340 | 0 |
| 先过滤，再改写日期 | 1,344 | 672 | 0 |

唯一相关的材料恰好从查询当天生效时，过滤前后模型都答错了全部 96 题。过滤只能删除无效文档，剩下那条里的日期仍要模型自己判断。程序把有效区间改写为覆盖参考日的一段时间后，这 96 题才全部答对。

程序依赖可信的日期字段。过滤并改写后，1,344 行只剩 288 种模型输入。固定英文语法的规则也能全部通过。

下面第一条命令故意用错日期规则。它忽略当月生效的文件，遇到已过期文件也只在截止当天排除。这样的规则在旧训练集和开发集上照样全对，到压力测试却错了 384 题。这个反例能找出旧数据没有覆盖的情况，模型实际使用了哪种线索仍不清楚。

```sh
PYTHONPATH=src python3 scripts/date_shortcut.py
PYTHONPATH=src python3 scripts/calendar_probe.py verify
PYTHONPATH=src python3 scripts/export_calendar.py --output runs/calendar.html
```

浏览器直接打开 `runs/calendar.html` 可以对照同题的文档和原始生成。[两个失败案例](docs/calendar.md)和[日期处理代码](src/evidence_gate/temporal.py)说明两步各自改了什么。

## 训练与复现

[训练文档](docs/training.md)从下载固定版本的底模开始，记录了 Apple M4 Pro、24 GB 统一内存上用 MPS 训练、评测和恢复的步骤。测试数据现已公开，重跑用于复核历史结果。[数据卡](docs/data_card.md)、[V3.1 协议](docs/v31_protocol.md)和[计分规则](docs/evaluation_protocol.md)说明任务的英文模板、分组方式和模型可见字段。这套训练测试使用合成语料，公开表格只用于单独的读表实验。

项目参考了 [Agent 学习路线](https://xhslink.cn/o/2OxZZNWduw9)、Self-RAG、RAFT 和 R-Tuning。[选题记录](docs/decision.md)与[来源核对](docs/reference_audit.md)说明借鉴范围。代码和自建合成数据采用 MIT，Qwen 底模及 LoRA 权重的许可见[第三方说明](THIRD_PARTY_NOTICES.md)。
