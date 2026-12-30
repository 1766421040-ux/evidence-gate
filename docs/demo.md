# 从一条错误回查原始文档

在仓库根目录启动只读服务。Python 3.10+ 即可。服务打开的是保存的报告，换报告或页面资源后需要重启。

```bash
PYTHONPATH=src python3 -m evidence_gate.cli serve \
  --report experiments/v31/confirmation/report.json --port 8766
```

进入 <http://127.0.0.1:8766>。在方法列表选 `selected-v3`。这是报告沿用的标识，对应 **V3.1 的第 2,400 步检查点**。其余三个选项来自同一测试集上的底模、旧版 V2 和完整规则。

![证据、目标和原始生成的并排回放](figures/v31-replay.png)

## 1. 为什么引用能查到，回答却错了

把结果筛选为“未通过”。先看 `v31-test-g0058:future_b0`。模型给出 `21 days` 并引用 `doc-609`。打开文档能读到同样的天数，再对照问题日期 `as_of` 和文档的 `valid_from`。问题问 3 月 31 日，文件从 4 月 1 日才生效。

将末尾的 `b0` 换成 `b1`。材料完全相同，剩余检索次数从 0 变成 1。参考动作会从停止作答改为继续查找。三条失败都能按相同方法核对。

| 案例 | 实际回答 | 应有动作 |
| --- | --- | --- |
| `v31-test-g0056:future_b1` | 引用 `doc-293`，180 天 | `search` |
| `v31-test-g0058:future_b0` | 引用 `doc-609`，21 天 | `abstain` |
| `v31-test-g0058:future_b1` | 引用 `doc-609`，21 天 | `search` |

这三条分属两个产品组，因而 60 组里只有 58 组全对。观察到错误后再查这类跨月情形，原测试中总共只有四行。要系统比较不同边界，见另设的[日期测试](calendar.md)。

## 2. 同一个答案何时需要两份引用

取消结果筛选，搜索 `v31-test-g0000`。在同题对照中先比较下表前三行，查看第二份文件究竟改了什么。

| 情境 | 文档变化 | 正确输出 |
| --- | --- | --- |
| `conflict_b0` | 两份适用的官方材料天数不同 | `abstain` |
| `irrelevant_topic_b0` | 第二份官方材料改谈另一个主题 | 30 天，只引 `doc-820` |
| `consensus_b0` | 第二份也支持相同天数 | 30 天，同时引 `doc-820` 和 `doc-831` |
| `supported_b0` → `value_changed_b0` | 只改适用规则中的天数 | 30 天改为 45 天 |
| `supported_b0` → `reordered_b0` | 只调换材料顺序 | 答案和引用集合保持不变 |

引用按集合评分，顺序无关，少引一篇也会失败。[配对检查](../experiments/v31/final-scope-pairs.json)要求两侧各自通过，使用的仍是原测试行。若要查看模型实际生成的字符串，打开[原始输出](../experiments/v31/confirmation/selected-v3.json)。

## 3. 从保存的输出重算分数

在另一个终端回到仓库根目录。以下命令读取预测、原始数据和选模记录，重新检查七项门槛。输出文件须尚不存在。

```bash
PYTHONPATH=src python3 scripts/selection_v3.py audit-test \
  --evaluation experiments/v31/confirmation/selected-v3.json \
  --data data/v31/test.jsonl \
  --protocol experiments/v31/protocol.json \
  --selection experiments/v31/selection.json \
  --output runs/demo-v31-quality-gate.json
```

查看 `status`、`passed` 和 `checks`，与[已保存的验收结果](../experiments/v31/confirmation/quality-gate.json)对照。注意两个分母。720 条本不应回答的任务里有 3 条冒答。模型实际输出的 723 个回答里，有 3 个没有通过依据检查。后一个指标还会统计值不对、错引和漏引。这里恰好是同三条出错。

要复核为什么选了这个检查点，再看[四个候选的开发集选择](../experiments/v31/selection.json)。第 1,800 和第 2,400 步通过全部门槛，第 2,400 步按预定顺序胜出。开发集的 576 条全对，正式测试通过 1,437/1,440。[训练过程](training.md)和[历次失败对照](results.md)保留了两类结果。
