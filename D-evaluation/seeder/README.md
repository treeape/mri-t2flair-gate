# medical-error-seeding 1.7.0 候选版 · 出题工具源码

用研究记录约束可更改的事实，标明需要一起校正的位置，同时保留正确事实和缺证据项。医学校审工具 medai-tex-audit 单独交付，作答时不能加载此出题工具。

- [出题规则](SKILL.md)和 [案例结构](references/case_contract.md) 说明如何从研究记录构建教学材料。
- [错误类型目录](references/error_catalog_96.csv)用于选取问题类型，不代表实际测了 96 类错误。
- [输入导出与核验](scripts/case_tools.py)和[修订工具](scripts/root_mutator.py)来自出题工具。只对自己的开发案例操作。完整组内流程还需独立评分依据和复核，本目录仅提供规则、参考文件和主要脚本。未打包参考解、内部开发卷、宿主或配套测试环境。
- [本轮公开输入](../dataset/README.md)可用于复查和教学。复算已发表的表格请按[统计说明](../results/README.md)操作，不需要重新出题。
