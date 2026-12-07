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

## P1 数据接口联调

B 的 `proc_v1` 解包后，将包含病例 `.npz` 的目录传给 `--proc_root`。先交付五例即可启动真实数据联调。当前 `pilot_val` 前三例为 `BRATS_029`、`BRATS_429`、`BRATS_210`，`pilot_train` 前两例为 `BRATS_434`、`BRATS_295`。

```bash
python -m src.infer.export_preds --run_id DUMMY_identity --split pilot_val --keys x --proc_root proc
python -m src.train.p1_overfit --proc_root proc
```

第一条命令导出 `preds/DUMMY_identity/pilot_val/` 下的三例预测和 run 目录中的 `run_meta.json`。每例保留全部 155 层，应用脑掩膜，输出 `float16` 的 `x`。P1 的导出范围为 `pilot_val` 和 `val`。

第二条命令用两例训练病例在本地 CPU 做 300 步脑内 L1 检查。诊断结果写入 `results/pilot/overfit/`。训练读取使用 `data/cache/p1/` 下的本地 `.npy` 内存映射，并筛选脑区面积至少 5% 的轴位切片。

```bash
python -m unittest discover -s tests -v
```

本地测试使用合成 `proc_v1` 病例核对轴向、通道顺序、掩膜、输出格式和训练诊断文件。

## P2 预实验

`proc/` 包含 `data/split.json` 指定的 40 例 `pilot_train` 和 10 例 `pilot_val`。训练设置固定于 [P2 配置](configs/p2_pilot.json)。在 Colab 中将工作目录指向项目的 Drive，切片缓存放在运行时本地磁盘。把资源面板显示的每小时 CU 速率传给 `--cu_per_hour`，用于估算各 run 的用量。

```bash
python -m src.train.p2_pilot --proc_root proc --work_root /content/p2_work --cache_root /content/p2_cache
python -m scripts.package_p2 --proc_root proc --work_root /content/p2_work
```

训练逐轮保存 checkpoint 和日志。中断后在同一提交、配置与病例划分下重跑第一条命令。打包前逐例验证形状、类型、脑掩膜和数组键，压缩包包含八个 run 的 `pilot_val` 预测、`run_meta.json`、逐轮记录和学习曲线。

## P3 正式训练

P3 使用固定的 338 例 `train`、20 例 `val_monitor` 和 73 例 `val`。切片阈值沿用 P2。SEG 使用真实 FLAIR、前景标签和脑内 Dice+BCE，优化器为 AdamW，学习率为 2 × 10⁻⁴，采用余弦退火，保存 `val_monitor` Dice 最高的权重。 [G2 决策](docs/decisions/G2.md) · [参数配置](configs/p3_production.json)

```bash
python -m scripts.stage_p3_inputs /path/to/proc_v1.tar data/raw/p3_production/20261204_P3_train_val_proc_v1.tar
python -m scripts.make_p3_colab --data data/raw/p3_production/20261204_P3_train_val_proc_v1.tar --cu-limit 70
```

把生成的病例和源码 TAR 上传到 A 的 `MRI_T2FLAIR_shared` 文件夹，用 Colab 打开生成的 `20261204_P3_formal.ipynb`。默认采用 T4，按 `C`、`S_w1`、`SEG`、`S_w3`、可选的 `S_w0.3`、`export` 顺序，每次运行一个步骤。中断后重跑同一步骤，权重和逐轮日志从 Drive 恢复。若跳过可选消融，导出时设置 `EXPORT_W03 = False`。会话日志、验证集预测包和 SHA-256 输出到 `A_p3_production_20261204`。

恢复原训练提交 `043c3da` 的导出时，在上面的笔记本生成命令末尾加 `--training-commit 043c3da`。生成的笔记本内置修正代码，按原提交核对已完成的 checkpoint，并记录实际执行导出的提交。

## P4 正式测试评价

使用包含 `g3-freeze` 的 P4 评价分支。先取得 A 的测试 ZIP 和 SHA-256 文件及原版 `proc_v1.tar`，准备已解包的 `proc/` 和正式 SEG 权重。现有 `proc/` 中的 73 个测试输入会逐例与原版 TAR 核对。`--out` 指向新的复算目录。

```bash
git fetch origin tag g3-freeze
python -m src.eval.p4_delivery A_to_B_P4_test_predictions.zip A_to_B_P4_test_predictions.zip.sha256 tmp/p4_received
sh scripts/reproduce_eval.sh --test --delivery tmp/p4_received --out tmp/p4_repro --progress-dir tmp/p4_progress
sh scripts/reproduce_eval.sh --test-seg --delivery tmp/p4_received --ckpt path/to/SEG_flair_s42/best.pt --out tmp/p4_repro/segmentation_per_case.csv
sh scripts/reproduce_eval.sh --test-summary --out tmp/p4_repro --segmentation tmp/p4_repro/segmentation_per_case.csv
sh scripts/reproduce_eval.sh --test-figures --delivery tmp/p4_received --out tmp/p4_repro
```

独立复算指定病例时，给 `--test` 增加 `--cases` 及病例 ID。正式统计需要 73 例完整逐例表。分割也可使用支持 CUDA 的 PyTorch，先用 `--test-masks export --device cuda --ckpt path/to/SEG_flair_s42/best.pt` 导出，再用 `--test-masks measure --out tmp/p4_repro/segmentation_per_case.csv` 评分。两步都要传入同一 `--delivery tmp/p4_received --masks tmp/p4_masks`。GPU 推理使用 FP32 并关闭 TF32。

## P5 定稿与复现（G5）

检出 `g5` 可查看 [双方确认的定稿与复现登记](handoff/20261207_A_to_B_G5.md)。PDF、Overleaf 源码包和校验清单在 [paper/delivery/](paper/delivery/)。编辑 LaTeX 时，从 `paper/main.tex` 使用 XeLaTeX 和 BibTeX 编译。

校验原交付文件并按 `g4` 检查两张论文结果表。

```bash
(cd paper/delivery && shasum -a 256 -c SHA256SUMS.txt)
python3 scripts/generate_paper_tables.py --check
```

用现有预测从干净检出复算时，使用 `g4`（`0ca1dde`），按 [B 的实测环境和命令](handoff/20261207_B_to_A_G5_review.md#干净环境与实际复算命令)运行。复算输出写入新的目录。三例推理的对照和门槛见 [A 的三例记录](results/test/a_delivery/P4_three_case_reproducibility.json)。

## 成员间文件交接

A 和 B 通过夸克网盘交接数据归档、预测包等大文件。交接文档、SHA-256 校验文件和小型日志直接通过微信发送。收到归档后，先按随附的 SHA-256 核对，再解压使用。
