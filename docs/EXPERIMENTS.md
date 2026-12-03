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
| 2026-12-03 | DUMMY_identity | P1 | 复核真实 `proc_v1` 的预测接口 | 本地 CPU，`pilot_val` 前三例，T2 乘脑掩膜 | [P1 回传记录](../handoff/20261203_A_to_B_P1.md) | 三例与加脑掩膜后的 T2 逐体素一致，文件大小与 B 对照一致 | 否 |
| 2026-12-03 | P1_overfit_cpu | P1 | 检查两例训练数据的脑内 L1 是否下降 | `BRATS_434`、`BRATS_295`，本地 CPU，300 步，batch 1，种子 42 | [训练损失](../results/pilot/overfit/train_loss.csv) · [固定探针](../results/pilot/overfit/metrics.json) | 固定探针脑内 MAE 从 0.39237 降至 0.10353（73.6%）。部分脑室仍比目标亮 | 否 |
