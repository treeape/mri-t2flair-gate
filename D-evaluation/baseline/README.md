# 公开基线从哪里来

主对照使用 ChenZiHong-Gavin 的 [paper-prompt · 一致性检查](https://github.com/ChenZiHong-Gavin/paper-prompt/blob/1f22c7f53fdaf6989107a5870b3f837497963f9e/5-%E7%BF%BB%E8%AF%91%E4%B8%8E%E6%B6%A6%E8%89%B2/%E4%B8%80%E8%87%B4%E6%80%A7%E6%A3%80%E6%9F%A5.txt)。该模板审查术语、数学与符号、图表、引用和论证，包含数值及证据核对，适合检验跨文件问题。原模板以检查报告和建议为输出。我们只将第 3 节替换为[本组统一的输出要求](section3_replacement.txt)，以便直接检查实际修订稿。第 1、2、4、5、6 节逐字保留。称为“公开提示词（输出适配）”。未加入本组医学规则或题目答案。

- 固定提交为 1f22c7f53fdaf6989107a5870b3f837497963f9e。核查 [README](https://github.com/ChenZiHong-Gavin/paper-prompt/blob/1f22c7f53fdaf6989107a5870b3f837497963f9e/README.md) 和[原始文件](https://raw.githubusercontent.com/ChenZiHong-Gavin/paper-prompt/1f22c7f53fdaf6989107a5870b3f837497963f9e/5-%E7%BF%BB%E8%AF%91%E4%B8%8E%E6%B6%A6%E8%89%B2/%E4%B8%80%E8%87%B4%E6%80%A7%E6%A3%80%E6%9F%A5.txt)。
- 上游原始文件 SHA-256 为 d5024c3cd12d1a0efd6c26fee5b92fbf08f5168d0bda24f6d016c5c66516cce6。
- 适配后规则按 UTF-8 和 LF 换行计算的 SHA-256 为 e226c1fe4bb9faff07868609a0bf66cdccd5c1d720d604757763812564a9b177。
- 从原始文件链接保存原始字节，运行 python adapt.py 一致性检查.txt 即可核对，附第二个输出路径可生成适配文本。目录中仅分发替换节、共用条件和核验脚本。

## 如何做同题比较

每题仅使用 input 目录的四个文件。三个条件都要求修订两个源文件，输出统一的[结构化报告](output-schema.json)。[普通提示词](common.txt)源自本地评测协议和 run_public_development.py 中的 COMMON，共用任务与上次 30 题测试相同。它是检查规则增益的辅助对照。

公开提示词和 Skill 共享[任务与接口前缀](public-prefix.txt)，然后分别接入完整适配提示词或 v0.3.2 的 SKILL.md、audit_rules.md、report_contract.md、project_evidence.md。随后各自追加相同的 AUTHORIZED INPUT FILES 标记和输入 JSON。两者均禁用外部工具。没有把仅做语言润色的任务当成纠错基线。

本轮先启动普通提示词对照，之后按组员要求增加公开提示词。选择发生在部分普通组与 Skill 输出返回之后，早于任何公开提示词回复。题目、参考稿和 Skill 保持不变。公开提示词使用单独时段发起的 40 次新请求，Skill 使用本轮已经生成或正在生成的同一批 40 份改稿。共 120 份独立输出。每个对照各做两次隐藏方法名的配对评审，主结果使用公开对照评审。两组对照的 Skill 分数如有差异，来源是重复评审，不能算两次 Skill 运行。时间包含网络等待，不能据此判定推理速度。
