# 实验记录

| 日期 | run_id | 阶段 | 目的 | 配置 | 结果路径 | 结论 | 是否进入论文 |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | P0_env_B | P0 | 验证 B 的 CPU 运行环境 | Python 3.11.18、`requirements_eval.txt` | `handoff/20261203_B_to_A_G0.md` | 依赖导入、CPU 张量运算及 pip check 通过 | 供复现 |
| 2026-12-03 | P0_split_v1 | P0 | 核验原始数据并固定受试者划分 | 共同约定 §1.5，NumPy default_rng(42) | `data/checksums.txt`、`data/split.json`、`handoff/20261203_B_to_A_G0.md` | 元数据与磁盘的 484 对影像标签一致；338/73/73 例，互斥。B 本地复算一致，待 A 独立复核 | Data 章节的数据来源与划分 |
