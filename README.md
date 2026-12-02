# T2w → FLAIR 合成 · 成员 A

在 MSD 脑肿瘤数据上比较不确定性门控与全局插值的病灶保真表现。项目的划分、模型、预测接口和阶段关口见 [共同约定 v1.0](docs/CONTRACT.md)。

## P0 本地 CPU 检查

在仓库根目录安装依赖，运行一次合成张量训练。

```bash
python -m pip install -r requirements.txt
python -m scripts.p0_benchmark --device cpu
```

## P0 Colab

打开 [成员 A notebook](notebooks/colab_A.ipynb) 并配置 `GITHUB_TOKEN` 以只读方式克隆私有仓库。先使用 CPU 运行时验证 Drive 挂载、仓库克隆、依赖安装和 `logs/pip_freeze_colab.txt` 的生成。GPU 测试使用 T4 或 L4，200 步 AMP 吞吐、峰值显存、资源面板速率和估算 CU 记录在 `MRI_T2FLAIR_shared/logs/`。

## P0 数据复核

从 [MSD 官方 AWS 下载页](https://medicaldecathlon.com/dataaws/) 获取 `Task01_BrainTumour.tar`，放在 `data/raw/`。B 的校验和文件使用 `sha256sum`、`shasum -a 256` 或 BSD `SHA256 (文件名) = 摘要` 的输出格式。

```bash
python scripts/verify_g0_data.py data/raw/Task01_BrainTumour.tar
```

复核器读取归档内的病例文件索引与 `dataset.json`，独立重跑种子为 42 的划分。退出码 0 表示双方结果一致，1 表示校验失败，2 表示本地归档检查已通过但 B 侧文件待交付。
