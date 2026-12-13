# 课程论文与写作 Skill

|下载文件|用途|
|---|---|
|[T2w_FLAIR_Overleaf.zip](T2w_FLAIR_Overleaf.zip)|审改后的论文源码。含主文件、章节、图表、模板和参考文献，共 26 个文件。|
|[T2w_FLAIR_Revised.pdf](T2w_FLAIR_Revised.pdf)|同版 10 页论文，供核对编译结果。|
|[medai-tex-audit.skill](medai-tex-audit.skill)|写作 Skill v0.3.2，含规则、脚本、教学示例及使用说明。|
|[SHA256SUMS.txt](SHA256SUMS.txt)|以上三个文件的 SHA-256 校验值。|

点击文件后可选择 Download raw file。仓库内 paper/delivery 保存的是较早的 G5 稿。本目录的 PDF 与源码对应审改后的版本。

## 编译论文

1. 下载 [T2w_FLAIR_Overleaf.zip](T2w_FLAIR_Overleaf.zip)，保留压缩格式。在 Overleaf 选择 **New Project → Existing project (.zip)**，上传该文件。
2. 将主文件设为 `main.tex`，编译器设为 **pdfLaTeX**。本组使用 TeX Live 2026 和 BibTeX。
3. 点击 **Recompile**。生成的论文应有 10 页，含参考文献。请对照[审改稿 PDF](T2w_FLAIR_Revised.pdf) 核对图表、公式和文献引用。

本次更新只更正了源码包内 README.txt 中的编译器名称。论文正文、图表和参考文献均未改动。

## 使用写作 Skill

在支持 .skill 的环境中导入 medai-tex-audit.skill。也可将下载文件的副本改为 .zip，解压后让模型读取 medai-tex-audit/SKILL.md，并按同目录 README.md 调用。独立评测和英文录屏使用 v0.3.2，中文录屏使用 v0.3.0。两次录屏使用同一份两页教学稿，该稿未纳入评测。

## 复算 38 份测试稿件的结果

下载本版本仓库 ZIP，解压并进入 D-evaluation 目录，执行以下命令。需要 Python 3.9 或更新版本。脚本仅使用标准库，不联网，不调用模型。

~~~sh
python reproduce_table.py
~~~

两组从 40 题中排除 P19、P39。基线组改对 130/131 项，本组改对 131/131 项。两轮评审评阅同一批改稿，误报数分轮列出。

## 用同一份输入重新测试两种方法

1. 打开[测试集](../dataset/README.md)，任选一题。以 [P09](../dataset/paired-40/regression-30/p09/input/) 为例，保存 task.md、context.md、main.tex、body.tex。每个会话使用同样的四个文件。原始 40 题由 30 份开发阶段的稿件或题型和定版后新增的 10 份组成。
2. 新建两个互相独立的会话。原实验请求 GPT-6 Astra 高推理档，关闭外部工具，每组每题只生成一次。两个会话先放入[共同任务要求](../baseline/public-prefix.txt)，保持[输出格式](../baseline/output-schema.json)相同。
3. 基线会话按[公开提示词适配说明](../baseline/README.md)获取《一致性检查》，在 baseline 目录执行 python adapt.py source.txt baseline.txt，将输出的 baseline.txt 追加到共同要求之后。另一个会话按顺序读取写作 Skill 的 SKILL.md、references/audit_rules.md、references/report_contract.md 和 references/project_evidence.md。
4. 在各自规则后补上 AUTHORIZED INPUT FILES 和相同的四个输入文件，保留文件名和全文。分别保存完整改稿和修改报告。检查改稿能否编译，核对原稿中的正确事实、各处错误和证据缺口。只将任务和研究资料交给作答模型，不提供已有的评审结果。
5. 隐去组名后评分两轮。只有两轮都确认同一错误涉及的所有位置均已改对才计分。逐项对照[原始评分记录](../results/anonymous_item_ratings.csv)，另查[误报和新增错误](../results/event_checks.csv)。重新生成的输出可能有差异。复核报告数字请使用上节脚本。
