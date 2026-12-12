# 数值检查的证据来源

算式能算对，不代表引用了正确的实验记录。`scripts/arithmetic_evidence.py` 专门检查事实附件中的原文绑定，不计算算式，也不判定操作数选择、研究方法或科学结论正确。

输入 packet 包含 `context`（冻结事实附件文本）、`checks`，以及可选的 `other_inputs`（其他允许输入的路径到文本映射，仅用于指出引用是否找错了文件）。不得把 gold 或正确母稿放入 other_inputs。每个 check 采用下面一种形式，不能同时给两种：

- `evidence_quote`：一个非空精确片段，兼容旧格式。
- `evidence_quotes`：多个非空精确片段，分别在事实附件中核对，适用于操作数和定义来自不同记录的情况。

例如事实附件是 `denominator=200\nrecord separator\nnumerator=40`，可给两个片段 `denominator=200`、`numerator=40`。不能拼成 `denominator=200\nnumerator=40` 后冒充原文。即使该引文通过，`40/200` 的实际计算、分母范围和预期值仍需要另一项数值与语义检查。

```text
python <skill-dir>/scripts/arithmetic_evidence.py <packet.json> <new-output.json>
python <skill-dir>/scripts/test_arithmetic_evidence.py
```

检查器不做字符替换、近似匹配或静默改写来源；负号、转义和换行必须与读取后的文本一致。发现引用只在稿件中出现时，返回该输入文件名帮助定位，仍不将其自动升级为事实依据。数学可以正确而证据绑定失败，也可以引文完全存在但算错数字；两项不得混为一个通过标记。

本模块不能证明一段引文覆盖了所有操作数。仍须独立审查分析单位、选择规则、定义、执行版本与关联位置。生成协议若只接受旧的单字符串字段，须继续遵守其冻结 schema；不要把新增字段直接塞入旧格式。本轮已冻结的生成调用保留其旧格式与历史记录，新增检查独立记录为补充 QA。
