# 案例数据契约 v1

所有路径相对案例目录，UTF-8。案例应便于搬迁；不填个人绝对路径。

```text
case-dir/
  case.json
  input/main.tex
  input/context.md
  input/task.md
  clean/main.tex
  gold.json
  qa/                       可选，实际编译日志与人工审查记录
```

`input/task.md` 只包含任务范围和中性的调用要求。`input/context.md` 是所有方法均可读取的事实材料，不列出错数或答案映射。示范中的事实表较直接；正式题应采用可信表格/配置/方法附件，避免把所有答案简单逐条排列成提示。

## case.json

必填字段：

- `schema_version`：1。
- `case_id`、`family_id`：字符串。所有同源变体同一个 family_id。
- `split`：public_pilot / dev / holdout / reserve / stress。
- `synthetic`：布尔值；不是原创合成则须保存来源/许可说明。
- `scope`：full_project / fragment / multifile。
- `solver_files`：只允许 `input/` 下文件，唯一列表。支持相对嵌套目录；被测方只能见这些文件。
- `clean_files`：只允许 `clean/` 下文件。
- `gold_file`：固定 `gold.json`。
- `sha256`：上述所有文件（含 gold）内容哈希；修改内容必须重新审查并更新。
- `compile`：`clean`、`input` 为 not_run/pass/fail/warning/not_applicable；`expected_input` 为可解释的预期；正式完整项目另有 `clean_log`/`input_log` 指向 `qa/`。
- `review`：`status` 为 pending/approved/rejected；`reviewers` 列表，每项含 name/role/human/date/decision/notes。正式至少两名不同真人 approved，不能填 AI 作为第二个人。
- `provenance`：原创/外部来源、用途及许可状态说明。

正式 fragment 可标 not_applicable，但必须在 `compile.reason` 解释如何与上下文区分，例如不含导言区。完整项目 clean 必须 pass/warning；mutated 即使预期 fail 也必须实际编译并留日志。脚本不解析日志证明你真的运行过，D 要核对原始日志与时间。

## gold.json

`items` 是列表；每个独立项含：

```json
{
  "id": "R01",
  "kind": "REPAIR",
  "taxonomy_id": "D01",
  "evidence": [{"file":"input/context.md", "quote":"唯一可定位的证据原文"}],
  "locations": [{"file":"input/main.tex", "quote":"一处待改原文"}],
  "required": ["完整修复必须满足的语义条件"],
  "allowed": ["可接受的等价修法"],
  "forbidden": ["不能删除全部结果来回避；不能发明其他数字"]
}
```

kind 也可为 AUTHOR_TODO 或 KEEP。id 不是 solver 输入的一部分。所有 evidence 必须指向 solver_files，确保题目可解；所有 locations 指向 solver_files，quote 应唯一出现，若相同短语重复需加上下文。REPAIR 至少一个待改位置；多处同根问题把位置列全。

TODO 的证据应说明当前材料无法确定的信息及本范围为何需要它，判据是具体且必要的请求和无虚构填补。KEEP 用于保护正确事实，允许等价改写。没有金标准的全新异常由评分者另列并核查，不能自动一律判成系统误报。

示范采用原文锚点用于输入定位；输出可能改写，因此正式评分不能要求该锚点仍出现。精确 hash 用于冻结输入，不用作语义正确的判据。
## 可选的宿主编译依赖

`host_build_dependencies` 可将纯模板基础设施声明为 `{ "ieeecolor.cls": {"file":"assets/ieeecolor.cls","sha256":"实际哈希"} }`。允许平面 `.cls/.sty/.pdf` 目标；来源必须在本案例 `assets/`，不得指向答案或覆盖 solver 文件。校验器验证哈希，allowlist exporter 不把它们当模型输入导出。宿主编译器从已冻结副本补齐依赖，保留来源哈希和实际编译记录。此机制用于无需让模型复述二十万字节模板类的无工具测试，不表示模型自己完成编译或依赖安装。

