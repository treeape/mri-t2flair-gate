# 成员 B 工作文档 · 数据、融合与评价（v1.0）

> **项目：** 不确定性门控融合抑制 T2w→FLAIR 合成中的病灶幻觉（两人课程项目）
> **本文件读者：** 成员 B 本人，以及成员 B 使用的 AI 助手
> **配套文件：** 《成员 A 工作文档 · 模型与 GPU》。两份文档的第一部分逐字相同。

## 当前状态（每次推进后由 B 更新）

```
当前阶段：P3          最近通过的关口：G2（9aa6d5d，远端标签 g2）          约定版本：v1.0
最近一次交接：2026-12-06，A 交付的 584 份补充分割掩膜已全部验收，B 用本地标签复算 Dice 和 HD95。
已完成：73 例阈值与切点、20 例 FH 审阅、敏感性分析、匹配锐度选参和完整分割评价。真实 FLAIR 平均 Dice 为 0.87555，达到 G3 门槛。验证报告见 results/val/validation_report.md。
DNI 工作点：α=0.7364104020，实测 R=0.69907。下游分割的平均 Dice 为 0.83823，HD95 中位数为 7.280 mm。
待办：A 与 B 核对同一版 configs/eval_frozen.yaml，并在 G3 交接记录签字。A 登记 g3-freeze 后进入 P4。
```

## 给 AI 助手的说明（把整份文档发给 AI 时，AI 应遵守）

你是成员 B 的科研编程助手。成员 B **没有付费 GPU**，负责数据预处理、QC、融合、全部评价与统计、图表和失败案例分析。所有工作都在 CPU 上完成（本地电脑，或免费 Colab 的 CPU 运行时挂载共享 Drive）。你必须：

1. **先读第一部分（共同约定），它的优先级最高。** 不得擅自改变数据格式、划分、轴顺序、指标定义或统计方法。确实需要改变时，先停下，起草一份交接记录，说明理由，等待两人同意。
2. **按阶段推进。** 只做"当前状态"中所写阶段的任务。不得跳过关口；关口条件没有逐条满足之前，不开始下一阶段。
3. **每次开始工作时，先输出：** 当前阶段的任务清单、需要的输入（来自 A 的产物是否已就绪）、缺失信息。
4. **测试集封存：** 打 `g3-freeze` 之前，不读取任何 `preds/*/test/` 文件，不计算任何测试集指标。阈值、τ*、α* 只能在验证集上确定。
5. **代码要求：** 所有指标函数都要有单元测试（构造的小数组，答案可以手算）。所有结果都由脚本生成，不手工编辑 CSV 或图。
6. **诚实：** 不编造数字或结论。不显著的结果写为"未观察到差异"。不确定时直接说明。
7. **每完成一项交付，提醒 B：** 更新 `docs/EXPERIMENTS.md`、`logs/ai_log_B.md`，需要时写交接记录。

# 第一部分 · 共同约定 v1.0

> 本部分在 A、B 两份文档中**逐字相同**，是全组唯一口径。若需修改：在交接记录中提出 → 两人同意 → 版本号升级（v1.1…）→ 同时替换两份文档的第一部分 → 提交 git，提交信息写 `contract vX.Y`。

## 1.1 项目一句话

在 MSD 脑肿瘤数据上做 **T2w → FLAIR** 跨模态合成。训练一个保守回归模型 C（输出均值 μ 和逐体素不确定性 b）和一个 GAN 锐利模型 S（输出 x_S）。在推理时按不确定性逐体素混合两者：有把握的地方用 S 的细节，没把握的地方退回 μ（"宁可模糊，不可编造"）。核心检验：在**相同锐度**下，这种不确定性门控是否比 ESRGAN 式全局插值产生更少的病灶幻觉。

**题目（暂定）：** Sharp but Honest: Uncertainty-Gated Fusion for Hallucination-Suppressed T2w-to-FLAIR Synthesis

**创新性定位（对外表述统一用这句）：** 组成部分均有前人工作（ESRGAN/DNI 全局插值、FxSR/SROOE 空间控制图、UP-GAN 不确定性引导、Kendall & Gal 异方差不确定性）。本项目是组合与迁移层面的增量工作，贡献在于：病灶层面区分"虚假高信号"与"病灶漏失"；在匹配锐度下与全局插值做受控对比；分析不确定性"自信地出错"的失效情况。

## 1.2 研究问题与预注册假设

以下判定标准在 G3 冻结前不得修改。测试集上以受试者为单位做配对检验，三个主要终点做 Holm 校正。

| 编号 | 假设 | 主要终点与判定标准 |
|---|---|---|
| H1 | 对抗损失提高锐度，同时增加幻觉 | `FH_vol(S_w1) > FH_vol(C)`，Wilcoxon 单侧检验校正后 p < 0.05；且 S 的 `Sh_edge` 比 C 更接近 1 |
| H2 | 匹配锐度下，不确定性门控的幻觉少于全局插值 | 在验证集上选定使锐度保留率 `R = 0.70` 的参数。测试集上 `FH_vol(G-b) < FH_vol(Global)`，Wilcoxon 单侧检验校正后 p < 0.05；并且相对 S 的 FH 体积降低 ≥ 30% |
| H3 | 不确定性 b 能定位 S 的误差 | 以 b 检测 `\|x_S − x\| > 0.10` 体素，测试集平均 AUROC ≥ 0.80，且 95% CI 下限 > 0.70；并高于朴素信号 `\|∇μ\|` |

每条假设最终报告为"支持 / 部分支持 / 不支持"，阴性结果如实写入论文。

## 1.3 两人角色总览

| | 成员 A（持有 Colab 180 CU） | 成员 B（无付费 GPU） |
|---|---|---|
| 主责 | 模型代码、全部 GPU 训练与推理导出、MC-Dropout、DNI、分割器训练 | 数据下载与预处理、QC、划分、融合、全部评价与统计、图表、失败案例 |
| 拥有的代码 | `src/data/dataset.py`、`src/models/`、`src/train/`、`src/infer/` | `src/data/preprocess.py`、`src/data/split.py`、`src/fusion/`、`src/eval/` |
| 论文执笔 | Methods、Implementation、Introduction、Related Work、Abstract 初稿 | Data、Evaluation、Results、Failure Analysis、Discussion/Limitations、Conclusion 初稿 |
| 汇报 | 研究问题与方法（约 2.5 分钟） | 数据、结果与失败案例（约 2.5 分钟） |
| 交叉核查 | 用 B 的评价代码独立复算 5 例；核对论文中的公式、参数 | 核对论文中的全部数字与统计结论；核对 A 的导出格式 |

## 1.4 阶段与关口

```mermaid
flowchart LR
    P0["P0 启动"] --> G0{"G0"}
    G0 --> P1["P1 数据管线与接口联调"] --> G1{"G1"}
    G1 --> P2["P2 预实验"] --> G2{"G2 go / 调整 / 转向"}
    G2 --> P3["P3 正式训练与验证集冻结"] --> G3{"G3 冻结"}
    G3 --> P4["P4 测试集评估"] --> G4{"G4"}
    G4 --> P5["P5 成稿与交付"] --> G5{"G5"}
```

| 阶段 | 目标 | 主要负责 | 建议时间 | CU 上限 |
|---|---|---|---|---|
| P0 启动 | 仓库、环境、数据下载、划分 | A + B | 第 1 周前半 | 1 |
| P1 数据管线与接口联调 | 预处理、QC、dataset、伪预测全链路 | B 主、A 配合 | 第 1 周后半 | 3 |
| P2 预实验 | 50 例小规模检验核心假设是否可行、实测算力 | A 训练、B 评价 | 第 2 周 | 20 |
| P3 正式训练与验证集冻结 | 全量训练；在验证集定阈值与 τ*、α* | A 训练、B 评价 | 第 3 周至第 4 周初 | 70 |
| P4 测试集评估 | 一次性测试推理与评价 | A 导出、B 评价 | 第 4 周 | 10 |
| P5 成稿与交付 | 论文、复现包、汇报 | A + B | 第 5 周 | 5 |

> 时间按 5 周估计，如课程截止日期不同，按比例压缩，但关口顺序不变。

### G0 启动完成

- [ ] GitHub 私有仓库已建立，A、B 均可推送；`docs/CONTRACT.md`（即本部分）v1.0 已提交
- [ ] MSD Task01 已下载，B 记录 sha256，A 复核一致；共 484 例（已过滤 `._` 开头的文件）；`dataset.json` 通道顺序已记录
- [ ] B 已提交 `data/split.json`，A 重跑划分算法结果一致
- [ ] Drive 共享文件夹已建立，剩余空间 ≥ 20 GB
- [ ] A 已记录 GPU 类型、CU 消耗速率和 U-Net 吞吐（`logs/compute_log.csv`）

### G1 接口联调通过

- [ ] 484 例 `proc_v1` 全部生成，QC 报告中没有未解释的异常；`data/norm_params.csv` 已提交；A 端 `proc_v1.tar` 的 sha256 与 B 一致
- [ ] A 的 dataset 能读取数据，并在 2 例上过拟合（训练 loss 明显下降）
- [ ] 伪预测 `DUMMY_identity`（直接用 T2 当作预测）跑通"导出 → 融合 → 评价 → CSV"全链路
- [ ] 合理性检查：`DUMMY_identity` 的虚假高信号主要位于脑室和 CSF（T2 中 CSF 是亮的，必须被检测到）
- [ ] 实测单个预测文件大小，推算总存储不超过 Drive 剩余空间

### G2 预实验判定（在 pilot_val 的 10 例上）

| 编号 | 检查项 | 通过标准 | 不通过时 |
|---|---|---|---|
| C1 | GAN 是否带来更多幻觉 | S_w1 或 S_w3 的 FH 体积均值 ≥ 1.3 × C；且 ≥ 7/10 例 S > C | 将 w_adv 提高到 10，或改为 T1w → FLAIR，重做预实验（≤ 10 CU）；仍不通过 → 转向方案 Z |
| C2 | 不确定性能否定位 S 的误差 | AUROC(b) 均值 ≥ 0.70 | 检查 G-mc、G-dis，任一 ≥ 0.70 就改为主门控信号（约定升级 v1.1）；都不行 → 继续，但预期 H3 为阴性 |
| C3 | 门控是否不劣于全局插值 | 匹配锐度 R = 0.70 时，G-b 的 FH 体积均值 ≤ Global | 继续 P3，但论文主线改为"量化与评价"（RQ1 + RQ3），门控作为阴性结果报告 |
| C4 | Laplace 训练是否损害 μ | C 的 μ 的脑内 MAE ≤ 1.05 × L1 基线 | 延长 L1 预热到 10 轮，或改用 β-NLL（β = 0.5），重测 |
| C5 | 工程与算力 | 全链路跑通；按实测吞吐推算 P3 ≤ 70 CU | 按 1.11 的削减顺序缩减 |

**规则：** C1、C4、C5 必须通过才能进入 P3。C2、C3 不通过也可以进入 P3，但必须按表调整，并写入 `docs/decisions/G2.md`。

**方案 Z（转向）：** 如果 GAN 在任何设置下都不产生可测的幻觉，项目改为"T2w→FLAIR 合成中，常规指标与病灶层面指标的一致性评估"，沿用全部数据、模型和评价代码。

### G3 验证集冻结

- [ ] 全部正式权重训练完成，验证集预测已导出，`run_meta.json` 完整
- [ ] 分割器在真实 FLAIR 验证集上 Dice ≥ 0.80
- [ ] `configs/eval_frozen.yaml` 写定：全部阈值、τ*、α*、DNI α*、主要终点、统计方法、测试集 ID 列表的 sha256
- [ ] 两人在交接记录中签字确认，并打 git tag `g3-freeze`

### G4 测试结果可复算

- [ ] 测试集预测一次性导出，`run_meta.json` 中的时间晚于 `g3-freeze`
- [ ] 主表、图、失败案例全部由脚本生成；A 用同一代码对 5 例独立复算，结果一致
- [ ] 每条预注册假设给出"支持 / 部分支持 / 不支持"

### G5 交付

- [ ] 在干净环境克隆仓库，按 README 从预测文件复现主表；用权重对 3 例重新推理，最大差 ≤ 1e-3
- [ ] 论文中每个数字都能追溯到 `results/` 下的 CSV
- [ ] `logs/ai_log_A.md`、`logs/ai_log_B.md`、`docs/EXPERIMENTS.md`、`logs/compute_log.csv` 完整

## 1.5 数据与划分

- **数据集：** Medical Segmentation Decathlon Task01_BrainTumour（CC-BY-SA 4.0）。官网 http://medicaldecathlon.com/ ，直链 `https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar`（约 7 GB）。
- **只用 `imagesTr` / `labelsTr`（484 例）。** `imagesTs` 没有标注，不使用。压缩包中有 macOS 生成的 `._*.nii.gz` 隐藏文件，必须过滤掉。
- **通道：** 一般为 0 = FLAIR、1 = T1w、2 = T1gd、3 = T2w，**以 `dataset.json` 的 `modality` 字段为准**。标签：0 = 背景、1 = 水肿、2 = 非增强肿瘤、3 = 增强肿瘤。
- **划分算法（固定，不得改动）：**

```python
import numpy as np
ids = sorted(case_ids)                       # 'BRATS_001' ... 'BRATS_484'
rng = np.random.default_rng(42)
perm = [ids[i] for i in rng.permutation(len(ids))]
train, val, test = perm[:338], perm[338:411], perm[411:]   # 338 / 73 / 73
pilot_train, pilot_val = train[:40], val[:10]
val_monitor = val[:20]                       # 训练时每轮快速监控用
```

- `data/split.json` 的格式：`{"version": "v1.0", "seed": 42, "train": [...], "val": [...], "test": [...], "pilot_train": [...], "pilot_val": [...], "val_monitor": [...]}`
- 同一受试者只属于一个集合。每例只有一个时间点，按 case_id 划分即等于按受试者划分。

## 1.6 预处理规范（B 实现，版本 `proc_v1`）

1. 用 nibabel 读取，`nib.as_closest_canonical()` 转到 RAS。图像形状 (240, 240, 155, 4)，标签形状 (240, 240, 155)。
2. 轴顺序统一为 `(z, x, y)`：`np.transpose(vol3d, (2, 0, 1))`，得到 (155, 240, 240)。**全项目所有数组都用这个顺序。**
3. 脑掩膜：`brain = (FLAIR > 0) | (T1w > 0) | (T2w > 0)`，再做 3D 孔洞填充，存为 uint8。
4. 归一化：对 flair、t1、t2 分别取脑内体素的 P0.5 和 P99.5，记为 `lo`、`hi`；`x = clip((img − lo) / (hi − lo), 0, 1) * brain`，存为 float16。
5. 输出 `proc/<case_id>.npz`（`np.savez_compressed`），键为 `flair`、`t1`、`t2`（float16）、`label`、`brain`（uint8），形状均为 (155, 240, 240)。另存 `proc/meta/<case_id>.json`，包含 `affine_ras`、`spacing`、各模态的 `lo` / `hi`、`n_brain`、`n_lesion`、`preprocess_version: "proc_v1"`。
6. `data/norm_params.csv`（提交 git）：`case_id, flair_lo, flair_hi, t1_lo, t1_hi, t2_lo, t2_hi, n_brain, n_lesion`。
7. 打包为 `proc_v1.tar`，放到 Drive 共享文件夹，sha256 记入 `data/checksums.txt`。
8. **训练切片：** 只用脑区面积 ≥ 5% 的轴位切片。**评价：** 使用全部 155 层。

## 1.7 模型与训练规范（A 实现；B 需了解）

- **输入（2.5D）：** `[t2[z−1], t2[z], t2[z+1]]`，首尾层复制边界。变体 `t2t1` 再加 3 层 T1，共 6 通道。目标为 `flair[z]`。
- **骨干：** 2D U-Net，4 次下采样，通道数 (32, 64, 128, 256, 512)，GroupNorm(8) + SiLU，解码器 dropout p = 0.1，输出 2 通道。240 能被 16 整除，不需要补零。
- **C（保守模型）：** 通道 0 为 μ，通道 1 为 `s = log b`（截断到 [−7, 2]）。第 1–5 轮只用 L1(μ) 预热，之后用 Laplace NLL：`|x − μ| · exp(−s) + s`，只在脑内体素上计算，按 fp32 计算损失。
- **L1 基线（仅预实验用）：** 同一网络只用 L1 训练，用于检查 C4。
- **S（锐利模型）：** 从 C 的最优权重初始化，输出取通道 0（通道 1 保留但不用，以便做 DNI）。损失为 `100 · L1 + w_adv · LSGAN`，判别器为条件 PatchGAN（输入与输出拼接，3 层，70×70 感受野）。主设置 w_adv = 1，消融 w_adv ∈ {0.3, 3}。微调轮数事先写进配置，**一律使用最后一轮权重**，不按结果挑选。
- **SEG（分割器）：** 同一骨干，输入为真实 FLAIR 的 2.5D 切片，输出 1 个 logit，Dice + BCE 损失，目标为 `label > 0`。按验证集 Dice 选择权重。**只在训练集上训练。**
- **DNI：** `θ(α) = (1 − α) θ_C + α θ_S`（全部参数），取通道 0，α ∈ {0.2, 0.4, 0.6, 0.8}（α = 0 即 C，α = 1 即 S）。
- **MC-Dropout：** 对 C 在推理时开启 dropout，前向 20 次，`mc_var` 为 μ 的方差。
- **种子：** 训练种子统一为 42，写入 `run_meta.json`。
- **掩膜：** 所有预测在导出前乘以 `brain`。

## 1.8 预测导出格式（A 与 B 之间的核心接口）

路径：`preds/<run_id>/<split>/<case_id>.npz`（`np.savez_compressed`，float16，形状 (155, 240, 240)，已乘脑掩膜）。`split` 取 `pilot_val`、`val`、`test` 之一。

| run_id | 包含的键 | 阶段 |
|---|---|---|
| `DUMMY_identity` | `x`（= t2） | P1 |
| `L1_t2_s42` | `x` | P2 |
| `C_t2_s42` | `mu`、`b`（= exp(s)）、`mc_var` | P2、P3 |
| `S_t2_w1_s42` | `x` | P2、P3 |
| `S_t2_w3_s42` | `x` | P2、P3 |
| `S_t2_w0.3_s42` | `x` | P3 |
| `DNI_t2_w1_a0.2` … `a0.8` | `x` | P2、P3 |
| 可选：`C_t2t1_s42`、`S_t2t1_w1_s42` | 同上 | P3 |

每个 run 目录下有 `run_meta.json`：

```json
{"run_id": "", "contract_version": "v1.0", "git_commit": "", "config": "configs/xxx.yaml",
 "ckpt_path": "", "ckpt_sha256": "", "epoch": 0, "seed": 42, "gpu": "T4",
 "wall_time_h": 0.0, "cu_used": 0.0, "splits_exported": [], "created_at": "ISO8601"}
```

**分割器：** A 交付 `ckpt/SEG_flair_s42/best.pt`（可在 CPU 上加载的 state_dict）和 `src/infer/seg_infer.py`，由 B 在 CPU 上对真实图像和各合成图像运行。

## 1.9 融合方法定义（B 实现）

```
x_F = μ + g ⊙ (x_S − μ),   g = exp(−u / τ)
```

| 方法 ID | 门控信号或做法 |
|---|---|
| `G-b`（主方法） | u = b |
| `G-mc` | u = sqrt(mc_var) |
| `G-dis` | u = \|x_S − μ\| |
| `G-rand` | 取 G-b 在 τ* 下的 g，在每例脑内体素之间随机打乱（seed = 0）。g 的均值相同，但没有空间信息 |
| `Global` | g ≡ α（常数），即 ESRGAN 式图像插值 |
| `DNI` | 网络参数插值（由 A 导出） |

- **扫描：** τ 取对数均匀分布的 30 个值（范围在预实验中确定，需覆盖从 R ≈ 0 到 R ≈ 1）；α 从 0 到 1，步长 0.02。
- **锐度保留率：** `R(m) = (Sh(m) − Sh(C)) / (Sh(S) − Sh(C))`，Sh 取验证集均值的 `Sh_edge`。每种方法族选出验证集上 R = 0.70 的参数（网格上线性插值），记为 τ*、α*，在 G3 冻结。

## 1.10 评价指标与统计（B 实现）

所有指标逐受试者在 3D 上计算，体素为 1 mm³。x 为真实 FLAIR，x̂ 为合成 FLAIR。

| 维度 | 指标 | 定义 |
|---|---|---|
| 整体保真 | `MAE`、`PSNR`、`SSIM` | 脑掩膜内计算 |
| 病灶保真 | `MAE_lesion`、`CR_err` | 病灶（label > 0）内的 MAE；对比度比 CR = 病灶均值 / Ω_out 均值，报告 \|CR(x̂) − CR(x)\| / CR(x) |
| 锐度 | `Sh_edge`（主）、`Sh_brain` | 病灶边界 ±2 mm 带内的 mean\|∇x̂\| / mean\|∇x\|；`Sh_brain` 在腐蚀 2 mm 后的脑区内计算；越接近 1 越好 |
| 幻觉 | `FH_vol`（主）、`FH_count` | Ω_out = 脑掩膜腐蚀 2 mm 后，减去病灶膨胀 3 mm 的区域。体素满足 `x̂ > t_h`、`x ≤ t_h`、`x̂ − x ≥ δ`，取 26 邻接连通区，体积 ≥ `v_min` 才计入 |
| 边界幻觉（单独报告） | `FH_vol_rim` | 脑边界 2 mm 内的同一判据 |
| 病灶漏失 | `LMF`（主）、`LCM` | LMF = 病灶内 `x > t_h` 的体素中 `x̂ ≤ t_h` 的比例；LCM = 病灶连通区（≥ 10 体素）中检出 < 50% 的比例 |
| 下游任务 | `Dice`、`HD95` | 分割器在 x̂ 上的结果对比 GT，并与真实 x 上的结果对照 |
| 不确定性 | `AUROC`、`AUPRC`、`AUSE` | 体素级目标：`\|x_S − x\| > 0.10`（另报告以 S 的 FH 体素为目标的结果）；以及稀疏化曲线下面积 |

- **初始阈值（G3 前只能在验证集上调整）：** `t_h` = 验证集真实 FLAIR 在 Ω_out 内体素强度的合并 P99；`δ = 0.10`；`v_min = 10` 体素。
- **统计：** 以受试者为单位；配对 Wilcoxon 符号秩检验；配对差均值的 95% bootstrap CI（10,000 次受试者重采样，seed = 0）；三个主要终点做 Holm 校正，其余为描述性结果。
- **分层：** 按病灶体积三分位（切点由验证集确定）分组报告。

## 1.11 算力预算（只有 A 的 180 CU）

参考速率（以 Colab 资源面板显示为准，A 在 P0 实测记录）：T4 约 1.8–2 CU/h，L4 约 4.8 CU/h，A100 约 11–13 CU/h。**默认用 T4；T4 不可用时用 L4；不用 A100**（模型小，A100 不划算）。

| 阶段 | 内容 | 预计 T4 小时 | 预计 CU（按 2 CU/h） | 上限 |
|---|---|---|---|---|
| P0 | 吞吐冒烟测试 | 0.25 | 0.5 | 1 |
| P1 | 过拟合测试、接口联调 | 0.5 | 1 | 3 |
| P2 | L1、C、S×2、导出、调试 | 5 | 10 | 20（含一次重跑） |
| P3 | C 3 h、S 2.5 h、S 消融×2 共 5 h、SEG 1.5 h、验证集导出 + MC + DNI 1 h、中断重跑余量 4 h | 17 | 34 | 70 |
| P3（可选） | t2t1 变体 C + S | 5.5 | 11 | 仅当累计 ≤ 90 CU 时做 |
| P4 | 测试集导出、复现检查 | 1.5 | 3 | 10 |
| P5 | 干净环境复现 | 0.5 | 1 | 5 |
| **合计** | | **约 30** | **约 60** | **≤ 110，至少保留 70 CU 应急** |

- 时长是估算值，A 必须在 G2 用实测吞吐重新推算。
- **超预算时的削减顺序：** t2t1 变体 → S_w0.3 消融 → 正式训练轮数减少 25% → S_w3 消融。
- 每个关口记录累计 CU。累计超过 140 CU 时停止所有可选项。

## 1.12 存储与协作

- **代码：** GitHub 私有仓库 `mri-t2flair-gate`。分支命名 `a/<主题>`、`b/<主题>`，合并到 `main`；每个关口打 tag（`g0` … `g5`、`g3-freeze`）。git 中不放数据和权重。
- **仓库结构：**

```
mri-t2flair-gate/
  docs/      CONTRACT.md  EXPERIMENTS.md  decisions/
  handoff/   YYYYMMDD_A_to_B_<主题>.md / YYYYMMDD_B_to_A_<主题>.md
  configs/   data.yaml  train_C.yaml  train_S.yaml  train_seg.yaml  eval_frozen.yaml
  data/      split.json  norm_params.csv  checksums.txt
  src/data/  preprocess.py  split.py (B)   dataset.py (A)
  src/models/ unet.py  patchgan.py (A)
  src/train/  train_C.py  train_S.py  train_seg.py (A)
  src/infer/  export_preds.py  mc_dropout.py  dni.py  seg_infer.py (A)
  src/fusion/ fuse.py (B)
  src/eval/   metrics.py  hallucination.py  uncertainty.py  stats.py  figures.py  run_eval.py (B)
  notebooks/  colab_A.ipynb
  scripts/    reproduce_eval.sh  reproduce_infer.sh
  results/    qc/  pilot/  val/  test/
  logs/       ai_log_A.md  ai_log_B.md  compute_log.csv
  requirements.txt  requirements_eval.txt  README.md
```

- **Drive 共享文件夹（放在 A 的 Drive，给 B 编辑权限）：**

```
MRI_T2FLAIR_shared/
  raw/Task01_BrainTumour.tar   (可选)
  proc_v1.tar
  ckpt/<run_id>/  best.pt  last.pt  train_log.csv
  preds/<run_id>/<split>/<case_id>.npz  +  run_meta.json
```

- 空间估计：proc 约 8 GB，preds 约 6–8 GB，ckpt 约 1 GB，至少需要 20 GB。不够时 preds 改放到 B 的 Drive。

## 1.13 交接协议

每次交接在 `handoff/` 下新建一份文件，并通知对方。模板：

```markdown
# 交接：<A→B 或 B→A> · <主题> · <日期>
- 约定版本：v1.0          - 阶段/关口：P? / G?
- git commit：<hash>      - 累计 CU：<数值>（仅 A 填）
## 交付内容
| 产物 | 路径（git 或 Drive） | sha256 / 行数 | 说明 |
## 我做了哪些验证
## 已知问题与偏离约定之处
## 需要对方做的事（含截止时间）
## 对方确认（由接收方填写）：已复核 □  有问题 □ → 说明：
```

## 1.14 规则

1. **测试集封存：** 打 `g3-freeze` 之前，任何人不得运行测试集推理、读取测试集预测或计算测试集指标。冻结之后改动任何冻结参数，论文中必须标为事后分析（post hoc）。
2. **AI 诚实：** AI 不得编造数字、引文或运行结果。论文中的数字只能来自 `results/` 下的 CSV 或日志。AI 写的代码必须实际运行并核对。两人各自在 `logs/ai_log_X.md` 中记录：工具与任务 | AI 出错或局限 | 本人如何核查。
3. **实验记录：** `docs/EXPERIMENTS.md` 每行一个实验：日期 | run_id | 阶段 | 目的 | 配置 | 结果路径 | 结论 | 是否进入论文。
4. **偏离约定：** 先停下，写交接记录说明，双方同意并升级版本后才能执行。

---

# 第二部分 · 成员 B 的任务（按阶段）

## B 的职责边界

- **B 负责：** `src/data/preprocess.py`、`src/data/split.py`、`src/fusion/fuse.py`、`src/eval/*`、`configs/data.yaml`、`configs/eval_frozen.yaml`、`results/`、`scripts/reproduce_eval.sh`
- **B 从 A 接收：** 各阶段的预测文件（1.8 格式）、`run_meta.json`、分割器权重和 `seg_infer.py`、训练日志、CU 记录
- **B 交给 A：** `split.json`、`proc_v1.tar` 及 sha256、`norm_params.csv`、QC 报告、各关口的评价报告、`eval_frozen.yaml`、测试集结果

## 运行环境

- **首选：** 本地电脑，Python 3.11 虚拟环境，`requirements_eval.txt` 包括 numpy、scipy、nibabel、pandas、scikit-image、scikit-learn、matplotlib、pyyaml、tqdm、torch（CPU 版，用于运行分割器）；lpips 可选。
- **磁盘：** 原始数据约 7 GB，解压后约 7 GB，proc 约 8 GB，preds 约 6–8 GB，合计约 30 GB。
- **备选：** 本地空间或内存不足时，用免费 Colab 的 **CPU 运行时**挂载共享 Drive 运行（不消耗 A 的 CU）。
- **性能提示：** 逐例读取后缓存在内存，用 `multiprocessing` 按病例并行；`scipy.ndimage.label` 做 3D 连通区分析，每例约 0.1–0.5 秒；τ、α 扫描时对同一病例只读一次数据，在内存里循环。

---

## P0 启动

| 编号 | 任务 | 交付与验收 |
|---|---|---|
| B0.1 | 接受仓库邀请，搭建本地环境，提交 `requirements_eval.txt` | `python -c "import nibabel, scipy, skimage, torch"` 能运行 |
| B0.2 | 下载 MSD Task01，计算压缩包的 sha256，写入 `data/checksums.txt`；解压后过滤 `._*` 文件，确认 `imagesTr` 和 `labelsTr` 各 484 例；读取 `dataset.json`，记录 `modality` 和 `labels` 字段 | 交接记录中写明通道顺序 |
| B0.3 | `src/data/split.py`：严格按 1.5 的算法生成 `data/split.json` 并提交 | 338 / 73 / 73；三个集合没有交集；pilot 和 val_monitor 是对应集合的子集（写断言检查） |

**G0 交接（B→A）：** sha256、通道顺序、`split.json` 的 commit。

---

## P1 数据管线与接口联调

| 编号 | 任务 | 交付与验收 |
|---|---|---|
| B1.1 | `src/data/preprocess.py`：严格按 1.6 实现。命令行：`--raw <dir> --out <dir> --cases all|pilot|<id列表> --workers N`。断言所有输出形状为 (155, 240, 240)、dtype 正确、`hi > lo` | 先在 5 例上跑通 |
| B1.2 | **QC 报告**（`results/qc/qc_report.md` 和配图）：① 随机 5 例（seed = 0）的 FLAIR / T2 / T1 / 标签在轴位、矢状、冠状面的中间层拼图，用来确认方向正确，并确认 **FLAIR 中 CSF 暗、T2 中 CSF 亮**（这一点能验证通道没有读错）；② 各模态归一化后的脑内直方图（抽 20 例叠加）；③ `lo` / `hi` 的分布，标出离群病例；④ 各集合的病灶体积分布（中位数和四分位距）。划分不平衡也**不重新划分**，只如实报告 | 报告中没有未解释的异常 |
| B1.3 | 处理全部 484 例 → `proc_v1.tar` 上传到 Drive；提交 `data/norm_params.csv`；把 tar 的 sha256 写入 `checksums.txt` | A 端 sha256 一致 |
| B1.4 | `src/eval/metrics.py`、`hallucination.py`、`run_eval.py` 第一版：实现 1.10 中除下游分割和不确定性以外的全部指标。命令行：`--pred_root --run_id --key --split --config --out_csv`。每个指标都写单元测试（例如人为放置一个 20 体素的亮块，FH_vol 应为 20） | `pytest` 全部通过 |
| B1.5 | `src/fusion/fuse.py`：实现 1.9 的全部方法族。单元测试：τ→0 时输出等于 μ；τ→∞ 时等于 x_S；G-rand 打乱后 g 的均值不变；Global α = 0.3 的结果等于手算值 | `pytest` 通过 |
| B1.6 | **全链路测试：** 读取 A 交付的 `DUMMY_identity`（3 例）→ 运行融合（用 identity 同时充当 μ 和 x_S，只测代码通路）→ 评价 → 输出 CSV | 生成 CSV |
| B1.7 | **合理性检查：** `DUMMY_identity`（即 T2）的 FH 应该集中在脑室和 CSF。画出 FH 连通区叠加在真实 FLAIR 上的图 | 图中可见脑室区域被标为 FH。如果没有，说明 FH 实现或阈值有误，必须先修复 |

**G1 交接（B→A）：** proc 的 sha256、QC 报告、全链路 CSV、合理性检查图。两人签字确认 G1。

---

## P2 预实验评价（在 pilot_val 的 10 例上）

收到 A 的预实验预测后：

| 编号 | 任务 |
|---|---|
| B2.1 | 对 L1、C（μ）、S_w1、S_w3 计算 1.10 的全部指标（分割器还没训练，下游指标暂时跳过） |
| B2.2 | **初定阈值：** 按 1.10 由 pilot_val 计算 `t_h`（这只是临时值，正式值在 P3 用全部 val 重新计算）。人工检查 5 例中 S_w1 的 FH 连通区叠加图：是真的"多出来的高信号"，还是 CSF 边缘或配准问题？记录观察 |
| B2.3 | **扫描：** 对 G-b、G-mc、G-dis、Global 扫描 τ / α，并读入 DNI 的 4 个点。计算每个点的 `R` 和 `FH_vol`；确定 τ 的扫描范围（要覆盖 R 从约 0 到约 1） |
| B2.4 | 计算 AUROC：分别以 b、sqrt(mc_var)、\|x_S − μ\|、\|∇μ\| 为信号，检测 S_w1 的误差 `\|x_S − x\| > 0.10` |
| B2.5 | 写 `docs/decisions/G2_report.md`：逐条给出 C1–C4 的数值和判定（C5 由 A 提供）；附图包括 ①锐度–幻觉曲线（横轴 R 或 Sh_edge，纵轴 FH_vol，每个方法族一条线，C 和 S 为端点）、②3 例代表性对比图、③AUROC 表、④L1 与 C 的 μ 的 MAE 对比 |

**G2 交接（B→A）：** `G2_report.md`。两人一起判定，A 把结论写入 `docs/decisions/G2.md`，B 复核。

> 预实验只有 10 例，**只看趋势，不做显著性结论**；G2 报告里要写明这一点。

---

## P3 验证集评价与冻结

收到 A 的全部 val 预测后：

| 编号 | 任务 | 交付与验收 |
|---|---|---|
| B3.1 | **最终确定阈值：** 用全部 73 例 val 重新计算 `t_h`。人工检查 20 例 val（固定为 val 列表的前 20 例，即 val_monitor）中 S_w1 的 FH 连通区，判断 δ 和 v_min 是否合理。只允许在 val 上调整，每次调整记录原因 | `results/val/threshold_review.md` |
| B3.2 | **阈值敏感性：** `t_h` 和 δ 各取 ±20%，看 C 与 S、G-b 与 Global 的排序是否改变 | 表格 |
| B3.3 | **下游分割：** 在 CPU 上用 `seg_infer.py` 对 val 的真实 FLAIR 运行，确认 Dice ≥ 0.80；再对 C、S、各融合方法在冻结参数下的合成图运行 | Dice、HD95 的 CSV |
| B3.4 | **匹配锐度选参：** 对 G-b、G-mc、G-dis、Global、DNI 各自求 val 上 R = 0.70 的参数（τ*、α*、DNI 的 α*）；同时记录 G-rand 使用 G-b 的 τ* | 选参曲线图 |
| B3.5 | 用 val 的病灶体积确定三分位切点 | 写入配置 |
| B3.6 | 写 `configs/eval_frozen.yaml`，内容包括：`contract_version`；`t_h`、`delta`、`v_min`、各带宽；`R_target: 0.70`；每种方法的 τ* 或 α*；三分位切点；主要终点（H1–H3，与 1.2 一致）；统计设置（Wilcoxon 单侧、bootstrap 10000 次、seed 0、Holm）；`test_ids_sha256`（对排序后的测试集 ID 列表以逗号连接后计算）；冻结日期 | 提交到 git，写 G3 交接记录，请 A 复核签字 |
| B3.7 | 写 `scripts/reproduce_eval.sh`：读取 `eval_frozen.yaml` 和预测文件，一条命令生成全部表和图（先在 val 上跑通） | 能一键运行 |

**G3：** A 复核签字后，由 A 打 `g3-freeze` tag。**在此之前不得读取任何 test 预测。**

---

## P4 测试集评价

收到 A 的 test 预测后，**只用 `reproduce_eval.sh` 和 `eval_frozen.yaml` 运行一次**。之后发现 bug 可以修复后重跑，但必须在 `docs/EXPERIMENTS.md` 中记录 bug、修复内容和前后差异。

| 编号 | 任务 |
|---|---|
| B4.1 | 生成 `results/test/metrics_per_case.csv`（每行一个病例 × 一种方法）和 `summary.csv`（均值、标准差、中位数） |
| B4.2 | **主要终点检验：** H1、H2、H3 分别给出配对差、95% bootstrap CI、Wilcoxon p 值、Holm 校正后的 p 值，以及"支持 / 部分支持 / 不支持"的判定 → `results/test/primary_endpoints.md` |
| B4.3 | **图：** ①测试集上的锐度–幻觉曲线，标出 val 上冻结的工作点；②H2 的配对差森林图；③代表性病例图：取 G-b 相对 Global 的 FH 降幅为中位数的病例，并排展示 T2 / 真实 FLAIR / C / S / Global / G-b / b 图 / 误差图，加局部放大和穿过病灶边缘的强度剖面；④按病灶体积分层的结果 |
| B4.4 | **失败案例（按规则选取，不凭主观挑选）：** F1 = G-b 在 τ* 下 FH_vol 最大的 3 例；F2 = G-b 的 LMF 最大的 3 例；F3 "自信地出错" = 满足 `\|x̂ − x\| > 0.2` 且 b 处于该例最低 20% 的体素数最多的病例；F4 脑室周围假高信号 = 在近似 CSF 掩膜（`t2 > 该例脑内 P90` 且 `flair < 该例脑内 P20`）外扩 5 mm 范围内 FH 最多的病例。每个失败案例配图并写 2–3 句机制分析 |
| B4.5 | 将结果交给 A 交叉复算 5 例 |

**G4 交接（B→A）：** 结果目录、主要终点判定、失败案例。A 复算一致后，两人签字确认 G4。

---

## P5 成稿与交付

| 编号 | 任务 |
|---|---|
| B5.1 | 执笔 **Data**：数据集、预处理、划分、防泄漏措施 |
| B5.2 | 执笔 **Evaluation**：全部指标定义、阈值的确定过程与敏感性、统计方法、预注册与冻结流程 |
| B5.3 | 执笔 **Results** 和 **Failure Analysis**：主表、核心图、主要终点判定、分层结果、失败案例；每个数字标注其来源 CSV |
| B5.4 | 执笔 **Discussion / Limitations**（例如：2D 模型、单一数据集、FH 定义依赖阈值、阴性结果的含义）和 **Conclusion** 初稿 |
| B5.5 | 写 README 中数据、预处理、评价部分；在干净环境克隆仓库，运行 `reproduce_eval.sh`，从预测文件复现主表（G5） |
| B5.6 | 交叉核查 A 执笔章节和 Abstract 中的全部数字 |
| B5.7 | 汇报：数据、主要结果、一个失败案例，约 2.5 分钟 |

---

## B 的自检清单（每个关口前过一遍）

- [ ] 第一部分有没有被我无意中违反（轴顺序、归一化、指标定义、统计方法）？
- [ ] 所有指标函数是否有单元测试并通过？
- [ ] 是否在 g3-freeze 之前读过任何 test 预测？
- [ ] 所有图表是否都由脚本生成？脚本对应的 git commit 是否已推送？
- [ ] `EXPERIMENTS.md`、`ai_log_B.md`、交接记录是否已写？
