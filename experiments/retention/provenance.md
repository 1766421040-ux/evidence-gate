# 18 个单元格从哪里来

[微软原件](https://github.com/MicrosoftDocs/entra-docs/blob/f2abd6066048433ad1957290cb166bc71216f34c/docs/identity/monitoring-health/reference-reports-data-retention.md)的两张表按报告类型和 Microsoft Entra ID 许可证给出默认保留条件。[提取结果](facts.json)保留六种报告、三种许可证和每格的含义。审计日志、登录、MFA 使用情况和 Graph 活动日志来自第一张表。风险用户和有风险的登录来自第二张表。

读表时有三个容易混淆的值。

- `unavailable` 表示 Free 不提供 Graph 活动日志。
- `external` 表示 P1、P2 的 Graph 活动日志需要另行归档到存储账户或接入分析工具。脚注没有给出固定天数。
- `unlimited` 表示风险用户没有固定天数上限。表后说明提到了风险处置，不能把它理解为永久保存。

其余值按天计。P2 的普通登录与有风险的登录分别是 30 天和 90 天。这份快照只用于核对指定版本的表格，不涵盖升级前的记录、额外归档期限或实时产品政策。

原文作者为 Microsoft Corporation 及其贡献者。[仓库说明](https://github.com/MicrosoftDocs/entra-docs/blob/f2abd6066048433ad1957290cb166bc71216f34c/README.md)对文档列出 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，该提交的 [LICENSE](https://github.com/MicrosoftDocs/entra-docs/blob/f2abd6066048433ad1957290cb166bc71216f34c/LICENSE) 另载 MIT 声明。这里保留两项出处，改动仅涉及选行、重命名和归并条件。详见[第三方说明](../../THIRD_PARTY_NOTICES.md)。

## 复核

将[固定版本的原始文件](https://raw.githubusercontent.com/MicrosoftDocs/entra-docs/f2abd6066048433ad1957290cb166bc71216f34c/docs/identity/monitoring-health/reference-reports-data-retention.md)按原字节保存为 `entra.md`，在仓库根目录执行以下命令。脚本不联网。

```sh
python3 scripts/extract_retention.py entra.md --check experiments/retention/facts.json
python3 scripts/extract_retention.py entra.md > /tmp/retention-facts.json
```

第一条命令校验原件的 SHA-256、两张表的行列顺序和 Graph 脚注，再逐字节比较导出结果。改动原件的换行符也会导致校验失败。第二条命令将相同结果写入新文件。仓库只保留派生数据，离线单元测试使用自拟表格，不代替原件核对。
