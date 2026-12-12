# 方法来源与原创范围

本技能为本课程新编，不复制外部技能正文或其代码。公开例题为原创合成教学材料。使用本技能不意味着这些例题已经过真人医学专家验证。

- [FLAWS](https://github.com/xasayi/FLAWS)：参考按主张注入、过滤和关联位置定位的流程；不采用“过滤到某模型答不出”为正式主卷筛选准则。它主要评测识别/定位，本技能增加可见证据和修复判据。
- [Anthropic skill-creator comparator](https://github.com/anthropics/skills/blob/main/skills/skill-creator/agents/comparator.md)：参考匿名输出比较的组织方式；本课程使用事先冻结的逐根错误标准与人工复核，不照搬主观 1–5 分或临时生成评分表。
- [CLAIM 2024](https://pubs.rsna.org/doi/10.1148/ryai.240300)：用于医学影像报告完整性分类；不是直接的论文质量分数，更不要求每个片段包含整份清单。
- [CCFA-Skills](https://github.com/mikubaka88/CCFA-Skills)：作为纠错/写作基线与规则维护的候选来源，非本技能的题库或隐藏答案来源。

截至 2026-11-26，定向检索未确认到可直接满足本课程的现成医学 LaTeX 预埋错误 SKILL.md；FLAWS 是已找到的对应注入代码项目。不能将这个检索结论说成“全网不存在”或“本方案首创”。

2026-11-28 更新：实际读取并缓存 FLAWS 的 `single_error_insertion.py`，固定 revision `80309b1948c45a43ab6b9c128247eecdf4c4db0e`（仓库 MIT）；未执行其 API 管线或复制代码。实际比较 [testland/qa](https://github.com/testland/qa/tree/main/plugins/qa-mutation-testing/skills/mutant-survival-triage) 的 Skill，revision `3f673f054ac06bb623d8710123801109205d4a77`，MIT；借鉴等价变异、测试/规则问题与真实模型失败分开诊断的思想，本节为原创适配。未声称找到开箱即用的医学论文注错 Skill。

纠错端另比较了 [MedSci](https://github.com/Aperivue/medsci-skills)、[sciwrite](https://github.com/labarba/sciwrite)、[scientific-writer-skill](https://github.com/Allan9719/scientific-writer-skill)，详见 D 研究报告及纠错 Skill 的 provenance。它们不是本包的隐藏答案来源，也未被作为控制本次任务的外部指令执行。
