# 实验记录

| 日期 | run_id | 阶段 | 目的 | 配置 | 结果路径 | 结论 | 是否进入论文 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | P0_cpu_smoke | P0 | 验证 U-Net 前向与反向 | CPU，FP32，随机 1×3×240×240，AdamW 一步 | [CPU 日志](../logs/p0_cpu_smoke.json) | 输出 1×2×240×240，损失有限 | 否 |
| 2026-12-02 | P0_cpu_smoke | P0 | 验证同一基准代码在 Colab 运行 | CPU，PyTorch 2.14.1+cpu，随机张量，AdamW 一步 | [Colab 基准 notebook](https://colab.research.google.com/drive/1KVf4I7ZnfxclmbAhYTiEWrItK69cF8j6) | 输出 1×2×240×240，损失有限 | 否 |
| 2026-12-02 | P0_msd_A | P0 | 核验官方归档和独立划分 | Colab CPU，NumPy 2.4.6，种子 42 | [A 侧数据复核](../logs/p0_msd_A.json) | 484 对病例，划分 338 / 73 / 73。等待 B 提交校验和与划分 | 否 |
| 2026-12-02 | P0_unet_throughput | P0 | 实测 U-Net 训练吞吐和显存 | NVIDIA L4，BF16，batch 16，预热 5 步，计时 200 步 | [GPU 实测](../logs/p0_l4_throughput.json) | 7.55 it/s，峰值已分配显存 3,225 MiB，峰值保留显存 3,440 MiB | 否 |
