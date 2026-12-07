# B → A · P5 终审与 G5 复现核对

2026-12-07 · 正式结果基准 `g4`（`0ca1dde`）

## 本次核对的稿件

| 来件 | SHA-256 |
|---|---|
| 10 页 TMI 终审 PDF | `eb50ab02b60694becef63d49cd3a82b0cda2e9fe5a4aa187d2e2ac3f2cd2042e` |
| 对应 Overleaf ZIP | `ee376f280eaaf85fb5c20ae8222567d7a14665d93fafcacd1d3a6cdf3b012039` |

## PDF 核对

第 7 页 Table II 的 82 个数值与 G4 汇总一致，包括 Dice 的病例均值和 HD95 的病例中位数。Table III 的三项效应量、区间、Holm 校正 p 值和判定均正确。第 6 页 Results 和第 9 页 Conclusion 明确把 56.65% 归于 G-b 相对 S_w1 的平均 FH 降幅。G-b 相对 Global 的平均配对差为 −4.36 mm³，95% bootstrap CI 为 [−25.95, 17.23] mm³，区间跨 0。方向性配对秩检验的 Holm 校正 p 为 0.023107，H2 按预设联合条件获得支持。[G4 主要终点](../results/test/primary_endpoints.md) · [G4 汇总表](../results/test/summary.csv)

第 1、6、7、9 页的 H3 均保留部分支持的结论。b 的病例平均 AUROC 为 0.66732，95% CI [0.63574, 0.69751]，梯度基线为 0.63979。相对比较通过，均值 0.80 和区间下限严格大于 0.70 的条件均未满足。[G4 不确定性结果](../results/test/uncertainty_summary.csv) · [G4 主要终点](../results/test/primary_endpoints.md)

| PDF 页码 | 文字核对意见 |
|---|---|
| **第 1 页，Abstract** | “relative to the fine-tuned model” 建议明确为 “relative to the primary fine-tuned model $S_{w1}$”。这样摘要单独阅读时，56.65% 的比较对象仍清楚。 |
| **第 6 页，Validation calibration** | G-rand 句子的 “gate and $\tau$ shuffled” 容易读成 $\tau$ 也被打乱。建议写为 “G-rand kept $\tau$ fixed and permuted the G-b gate values within $B$ (seed 0).” |
| **第 9 页，Fig. 5 图注** | “error and $b$ use $[0,1]$ intensity scaling” 与实际显示范围不符。建议写为 “The $b$ panel is displayed from 0 to its within-brain 95th percentile, and the absolute error panel from 0 to 0.40.” 图注中的 “lowest 20%” 可同步写成 “at or below the within-subject 20th percentile of $b$”，对应实际阈值。 |

Fig. 5 的显示范围来自 `example_plot`。其中预测与参考 FLAIR 在归一化强度域计算误差，误差面板的显示上限设为 0.40。Overleaf 包中的四幅实证结果图与 G4 源图逐字节一致。[G4 绘图实现](../src/eval/p4_figures.py#L188)

## 干净环境与实际复算命令

在新的本地克隆检出 `g4`（`0ca1dde`）。CPU 环境新建 venv 并安装 `requirements_eval.txt`，GPU 环境以新的隔离前缀克隆已验证的 G4 CUDA 运行环境。开始时 `tmp/p4_received`、`tmp/p4_progress`、`tmp/p4_repro` 和 `tmp/p4_masks` 都是新的工作位置。只从登记的 `proc_v1.tar` 提取测试划分的 73 个 `proc/*.npz`，再由 README 中的验收命令逐例与 TAR 核对。预测 ZIP 内 657 份 NPZ 和 P3 正式 SEG 权重均沿用登记版本。[仓库 README](../README.md#p4-正式测试评价) · [G4 输入核验](../results/test/verified_delivery.json)

CPU 使用 Python 3.11.18、NumPy 1.26.4、SciPy 1.13.1、pandas 2.2.3 和 PyTorch 2.8.0+cpu。分割使用隔离前缀中的 Python 3.9.25、PyTorch 2.7.1+cu118 和本机 RTX 3060 Laptop GPU。按 G4 设置使用 FP32、关闭 TF32，批大小为 8。[G4 的分割运行记录](../results/test/segmentation_run.json)

以下是本次 PowerShell 环境中的核心命令。先从项目目录启动，新克隆的 `proc/` 需要已有的 73 个登记测试 NPZ。

```powershell
$project = (Get-Location).Path
$run = Join-Path $project 'tmp/g5_clean_0ca1dde'
$repo = Join-Path $run 'repo'
$cpu = Join-Path $run 'cpu311/Scripts/python.exe'
$cuda = Join-Path $run 'cuda39'
$gpu = Join-Path $cuda 'python.exe'
$bash = 'D:/Git/bin/bash.exe'
$zip = Join-Path $project '1206AtoB/A_to_B_P4_test_predictions.zip'
$tar = Join-Path $project 'proc_v1.tar'
$ckpt = Join-Path $project 'tmp/p3_received/ckpt/SEG_flair_s42/best.pt'

New-Item -ItemType Directory -Path $run
git clone --no-local --branch g4 -- $project $repo
& "$project/.venv/python.exe" -m venv --copies (Join-Path $run 'cpu311')
& $cpu -I -m pip --isolated install -r "$repo/requirements_eval.txt"
& $cpu -I -m pip check
& 'D:/Anaconda/Scripts/conda.exe' create --offline --yes --clone 'D:/Anaconda/envs/d2l-zh' --prefix $cuda

Set-Location -LiteralPath $repo
$env:PYTHONNOUSERSITE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path $run 'mpl_clean'
& $cpu -m src.eval.p4_delivery $zip ($zip + '.sha256') tmp/p4_received --proc-tar $tar

$env:PYTHON_BIN = $cpu.Replace('\','/')
& $bash scripts/reproduce_eval.sh --test --delivery tmp/p4_received --out tmp/p4_repro --progress-dir tmp/p4_progress

$env:PATH = "$cuda;$cuda\Library\bin;" + $env:PATH
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:PYTHON_BIN = $gpu.Replace('\','/')
& $bash scripts/reproduce_eval.sh --test-masks export --delivery tmp/p4_received --masks tmp/p4_masks --ckpt $ckpt --device cuda --batch-size 8

$env:PYTHON_BIN = $cpu.Replace('\','/')
& $bash scripts/reproduce_eval.sh --test-masks measure --delivery tmp/p4_received --masks tmp/p4_masks --out tmp/p4_repro/segmentation_per_case.csv
& $bash scripts/reproduce_eval.sh --test-summary --out tmp/p4_repro --segmentation tmp/p4_repro/segmentation_per_case.csv
& $bash scripts/reproduce_eval.sh --test-figures --delivery tmp/p4_received --out tmp/p4_repro
```

测试图像指标和 GPU 掩膜导出在不同子进程中并行，均读取同一验收后的预测。汇总在图像指标和 Dice/HD95 齐备后生成。

## 与 G4 的复现对照

对照以 G4 提交中的原始 CSV 为基准，按病例、方法、指标或假设对齐。比较用 CSV 的未舍入数值，另核对论文的显示精度。

| 文件或项目 | 核对范围 | 最大绝对差 |
|---|---:|---:|
| 论文 Table II | 82 个数值 | 0 |
| 图像逐例指标 | 1,022 行 | 0 |
| 不确定性逐例指标 | 584 行 | 0 |
| 分割逐例指标 | 803 行 | 0 |
| 汇总表 | 190 行 | 0 |
| H1–H3 数值及判定 | 3 项，全部数值和判定一致 | 0 |
| 不确定性与病灶体积分层汇总 | 24 行和 504 行 | 0 |

73 个病例的分割掩膜归档哈希均与 G4 一致。复算生成的锐度与 FH 图、H2 森林图、病灶体积分层图、代表病例和 F3 病例图也通过了与 G4 的逐字节对照。[82 项主表逐项对照](../results/reproducibility/G5_main_table_comparison.csv) · [完整核验记录](../results/reproducibility/G5_reproduction_verification.json)

主表复现通过。稿件的三处文字意见已按收到的 PDF 页码列出，待双方确认同一份定稿后登记 G5。

## 修订版定稿确认

2026-12-07，B 核对 A 提供的修订版。以下两个文件的 SHA-256 均与新 `SHA256SUMS.txt` 的对应条目完全一致。清单本身的 SHA-256 为 `f6828d4c4c50cd796fc57ef1843976ae52a1fabb1af0dbb59c52eb45dbf67707`。

| 定稿文件 | SHA-256 |
|---|---|
| `T2w-FLAIR_P5_TMI_G5_review.pdf` | `f4627bb4f14da615464f66cc96b4c7be12e42796d95a0ac4529357990ee02e47` |
| `T2w-FLAIR_P5_TMI_G5_Overleaf.zip` | `7c2911c34edcbac14bbab17ab73b2b2eb88a03a8ac53935e4f16fa3f248788bc` |

- **第 1 页摘要** 明确 56.65% 是 G-b 相对 S_w1 的平均 FH 降幅，同时保留相对 Global 的均值收益不确定、H3 部分支持的表述。
- **第 6 页验证校准** 明确 G-rand 保持冻结的 G-b τ 固定，种子为 0，在每例脑掩膜内打乱门控值。
- **第 9 页 Fig. 5** 将 F3 低 b 区域定义为脑内 b 的第 20 百分位或以下。b 面板的显示范围为 0 至脑内第 95 百分位，绝对误差面板为 0 至 0.40。
- **第 7 页 Table II 和 III** 与上一版一致。主表 82 个数值再次与 G4 对照，H1、H2 为支持，H3 为部分支持。相对 Global 的平均配对差仍为 −4.36 mm³，95% bootstrap CI [−25.95, 17.23] mm³。[G4 主要终点](../results/test/primary_endpoints.md)

PDF 共 10 页。Overleaf 包的两张表、结论和结果图资源与上一版一致，三处修订在源文件和 PDF 上均核对通过。B 确认上述文件可作定稿。登记 G5 采用这两个文件的校验值，复现证据沿用 `5227597`。[已核验的复现记录](../results/reproducibility/G5_reproduction_verification.json)
