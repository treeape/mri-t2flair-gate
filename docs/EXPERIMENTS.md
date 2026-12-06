# 实验记录

| 日期 | run_id | 阶段 | 目的 | 配置 | 结果路径 | 结论 | 是否进入论文 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | P0_cpu_smoke | P0 | 验证 U-Net 前向与反向 | CPU，FP32，随机 1×3×240×240，AdamW 一步 | [CPU 日志](../logs/p0_cpu_smoke.json) | 输出 1×2×240×240，损失有限 | 否 |
| 2026-12-02 | P0_cpu_smoke | P0 | 验证同一基准代码在 Colab 运行 | CPU，PyTorch 2.14.1+cpu，随机张量，AdamW 一步 | [Colab 基准 notebook](https://colab.research.google.com/drive/1KVf4I7ZnfxclmbAhYTiEWrItK69cF8j6) | 输出 1×2×240×240，损失有限 | 否 |
| 2026-12-02 | P0_msd_A | P0 | 核验官方归档和独立划分 | Colab CPU，NumPy 2.4.6，种子 42 | [A 侧数据复核](../logs/p0_msd_A.json) | 484 对病例，划分 338 / 73 / 73。12 月 3 日复核 B 的远端提交，原始包 SHA-256 与划分文件均一致 | 否 |
| 2026-12-02 | P0_unet_throughput | P0 | 实测 U-Net 训练吞吐和显存 | NVIDIA L4，BF16，batch 16，预热 5 步，计时 200 步 | [GPU 实测](../logs/p0_l4_throughput.json) | 7.55 it/s，峰值已分配显存 3,225 MiB，峰值保留显存 3,440 MiB | 否 |
| 2026-12-03 | P0_env_B | P0 | 验证 B 的 CPU 运行环境 | Python 3.11.18、`requirements_eval.txt` | [B 的交接记录](../handoff/20261203_B_to_A_G0.md) | B 报告依赖导入、CPU 张量运算及 `pip check` 通过 | 供复现 |
| 2026-12-03 | P0_split_v1 | P0 | 核验原始数据并固定受试者划分 | 共同约定 §1.5，`numpy.random.default_rng(42)` | [归档校验和](../data/checksums.txt)、[病例划分](../data/split.json) | B 核对 484 对影像和标签。A 独立复算与 B 的远端划分文件逐字节一致 | Data 章节的数据来源与划分 |
| 2026-12-03 | P1_interface_cpu | P1 | 验证数据、模型、预测导出与过拟合入口 | 本地 CPU，合成 `proc_v1` 病例 | [接口测试](../tests/test_p1_interfaces.py) | 6 项测试通过。另用实际 U-Net 权重在合成病例上核对全 155 层的 `mu`、`b`、脑掩膜和权重 SHA-256 | 否 |
| 2026-12-03 | P1_proc_v1 | P1 | 生成预处理数据并核验方向、配对、归一化与掩膜 | 约定 §1.6，先做 5 例，全量用 2 个 CPU worker | [归一化参数](../data/norm_params.csv)、[质控报告](../results/qc/qc_report.md)、[交接](../handoff/20261203_B_to_A_P1.md) | 484 例归档，逐例回读。14 例共 99 个掩膜外标签体素已回查原始数据 | Data 与质控 |
| 2026-12-03 | DUMMY_identity | P1 | 在 B 端用 A 的导出器运行三例真实病例的导出、融合与评价 | pilot_val 前三例，阈值来自 73 例验证集 | [逐例指标](../results/qc/identity/metrics.csv)、[空间定位](../results/qc/identity/summary.md) | 全链路跑通，脑室假高信号可见。等待 A 的独立导出和两例过拟合记录 | 接口自检 |
| 2026-12-03 | DUMMY_identity | P1 | 复核真实 `proc_v1` 的预测接口 | 本地 CPU，`pilot_val` 前三例，T2 乘脑掩膜 | [P1 回传记录](../handoff/20261203_A_to_B_P1.md) | 三例与加脑掩膜后的 T2 逐体素一致，文件大小与 B 对照一致 | 否 |
| 2026-12-03 | P1_overfit_cpu | P1 | 检查两例训练数据的脑内 L1 是否下降 | `BRATS_434`、`BRATS_295`，本地 CPU，300 步，batch 1，种子 42 | [训练损失](../results/pilot/overfit/train_loss.csv) · [固定探针](../results/pilot/overfit/metrics.json) | 固定探针脑内 MAE 从 0.39237 降至 0.10353（73.6%）。部分脑室仍比目标亮 | 否 |
| 2026-12-03 | P1_A_handoff_recheck | P1 / G1 | 用 A 的三例导出独立复算，复核两例过拟合日志 | A 导出 d2da998，B 评价 d7307e8，验证集 P99，CPU | [G1 回执](../handoff/20261203_B_to_A_G1.md)、[复核记录](../results/qc/g1/verification.json) | 三例评价 CSV 与叠加图逐字节一致；300 步训练的前后 30 步平均 L1 为 0.18990、0.10149。G1 技术复核通过 | 接口自检 |
| 2026-12-03 | L1_t2_s42、C_t2_s42 | P2 | 检查 Laplace NLL 对均值预测的影响 | Tesla T4、FP16 AMP，40/10 例，batch 16，种子 42，各 15 轮 | [逐轮日志](../results/pilot/p2/logs)、[曲线](../results/pilot/p2/learning_curves.png) | C 第 9 轮的验证脑内 MAE 为 0.131277，L1 第 15 轮为 0.137642。C/L1 为 0.95375，待 B 复算 | 供 G2 |
| 2026-12-03 | S_t2_w1_s42、S_t2_w3_s42 | P2 | 交付两种对抗损失权重的预测 | 从 C 第 9 轮初始化，各训练 8 轮并导出末轮 | [逐轮日志](../results/pilot/p2/logs)、[元数据](../results/pilot/p2/run_meta) | 训练吞吐中位数分别为 39.14、39.16 切片/秒；末轮判别器损失为 0.1900、0.2284 | 供 G2 |
| 2026-12-03 | P2_pilot_export | P2 | 校验 10 例预测和估算 P3 算力 | 8 个 run，155 层/例，含 C 的 20 次 MC-Dropout 和 4 个 DNI 点 | [A 核验](../results/pilot/p2/verification_A.json)、[给 B 的交接](../handoff/20261203_A_to_B_P2.md) | 下载包逐例复核通过。P2 约 3.48 CU；按实测吞吐推算 P3 约 41.62 CU | 供 G2 |
| 2026-12-04 | P2_B_eval | P2 / G2 | 复算 C1–C4 并核验 C5 工程条件 | 10 例 pilot_val，分别用 10 例及 73 例的真实图像计算阈值 | [G2 报告](decisions/G2_report.md) · [逐例结果](../results/pilot/p2/b_eval) | C1、C3、C4 通过。b 的 AUROC 为 0.6153，C2 未达 0.70；待双方确认 G2 | 供 G2 |
| 2026-12-04 | G2 | G2 | 登记 P3 准入决定 | 共同约定 v1.0，双方交付和逐例指标复核 | [G2 决策](decisions/G2.md) | 通过 G2。主门控保留 b，记录 H3 的阴性预期。P3 约 41.62 CU | 阶段记录 |
| 2026-12-04 | P3_val_preparation | P3 | 复算完整验证集的 P99 阈值及病灶体积三分位 | 固定 73 例 val，proc_v1 | [初始阈值复核](../results/val/threshold_review.md) | P99 为 0.82568359，三分位切点为 78,274 和 131,589 mm³。待正式预测进行目视阈值复核及选参 | 供 G3 |
| 2026-12-05 | C_t2_s42、S_t2_w1_s42、S_t2_w3_s42、S_t2_w0.3_s42 | P3 | 正式训练 T2w 合成模型 | Tesla T4，338 例训练、20 例监控，C 训练 15 轮，三套 S 各 8 轮 | [A 核验](../results/val/a_delivery/verification_A.json) | C 选第 15 轮，S 取第 8 轮。五项训练合计 59 轮，含 SEG | 方法与实现 |
| 2026-12-05 | SEG_flair_s42 | P3 | 在 73 例真实 FLAIR 上评价分割器 | 真实 FLAIR 2.5D 输入，20 轮，按监控集选第 7 轮 | [Dice 与权重校验](../results/val/a_delivery/verification_A.json) | 验证集平均 Dice 0.87555，达到 0.80。CPU 推理入口两例通过 | 供 G3 |
| 2026-12-05 | P3_val_export | P3 | 核验正式验证预测与同步恢复 | 8 套预测，73 例，20 次 MC-Dropout 与 4 个 DNI 权重点 | [交接](../handoff/20261205_A_to_B_P3.md) · [算力明细](../results/val/a_delivery/compute_sessions.json) | 整包 SHA-256、584 份 NPZ 及 730 个数组通过核验。9 条会话记录估算 28.15 CU，12 条预算上限合计 64.32 CU | 供 G3 |
| 2026-12-05 | P3_B_validation | P3 / G3 | 核验正式预测与 SEG 权重，用 73 例匹配锐度与评估 FH | 固定 val，P99=0.82568359，δ=0.10，10 mm³，R=0.70 | [验证报告](../results/val/validation_report.md) · [送审配置](../configs/eval_frozen.yaml) | 584 份预测通过核验。G-b、Global 的 FH 均值为 685.1、666.8 mm³ | 供 G3 |
| 2026-12-05 | DNI_t2_w1_a0.7364104020 | P3 / G3 | 复核匹配锐度的 DNI 工作点 | 正式 C 和 S_w1 权重，73 例 val，CPU | [DNI 结果](../results/val/b_eval/dni_working_point.json) | R=0.69907，平均 FH=1,113.3 mm³；已备同批预测供 SEG 使用 | 供 G3 |
| 2026-12-06 | P3_B_segmentation_review | P3 / G3 | B 用本地标签复算 A 交付的全部分割掩膜 | 同一 SEG 权重，8 套掩膜各 73 例，另有 B 本机三套基线和七套交叉核对结果 | [核验记录](../results/val/b_eval/seg_mask_verification.json) · [分割汇总](../results/val/b_eval/segmentation_means.csv) · [签字交接](../handoff/20261205_B_to_A_G3.md) | 584 份掩膜通过哈希和格式核验。真实 FLAIR 的平均 Dice 为 0.87555。DNI 的平均 Dice 为 0.83823，HD95 中位数为 7.280 mm | 供 G3 |
| 2026-12-06 | G3 | G3 | 登记双方签字确认的测试评价配置 | `f9c5903` 中的匹配参数、权重校验值、统计方法和测试病例清单 | [签字交接](../handoff/20261205_B_to_A_G3.md) · [冻结配置](../configs/eval_frozen.yaml) | 双方签字确认，配置冻结于 `g3-freeze`。进入 P4 | 阶段记录 |
| 2026-12-06 | P4_three_case_reproducibility | P4 / G4 | 复核 C 和 S_w1 的测试推理复现性 | `g3-freeze`，Tesla T4 FP16，种子 42，batch 16，固定测试集前 3 例 | [原始复现报告](../results/test/a_delivery/P4_three_case_reproducibility.json) | 12 个数组的最大绝对差为 0.0009765625，通过 0.001 的验收阈值 | 供 G4 |
