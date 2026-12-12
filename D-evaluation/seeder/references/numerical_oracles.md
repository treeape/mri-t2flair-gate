# 可复算的医学论文指标证据

这些程序核查给定数据与明确数学定义的关系，不判断研究是否真实，也不代替语义审题。不得从论文片段猜测标签、阈值、样本权重、阳性类别或分析单位。程序输出及正确数值只留在 D 的 QA 区；被测模型只拿原始允许证据。

## 二分类排序指标

`scripts/ranking_oracle.py <packet.json> <new-result.json>` 接受 `analysis_unit`、`positive_label`、`higher_scores_positive`、等长 `labels/scores`、可选 `weights`；可选 `claims` 每项明确 `metric/value/absolute_tolerance`。它区分非插值 AP、梯形 PR 面积、ROC AUC，并按相同分数成组处理。缺少阳性类别时 AP 为未知，缺少任一类别时 ROC AUC 为未知；这是本工具的保守规则，不宣称所有库采用相同退化约定。数字必须有限，权重非负，不补缺失值。

借鉴的是 [scikit-learn 的 AP 定义与插值区别](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)，实现为本项目原创。核验记录包含本机比较库版本及随机种子；不把在线 stable 文档版本当成本机版本。不要将不同指标的差异判成错误，先看文中实际声明的定义。

案例金标准需另做核验：先用母稿声称的数值做检查，再放入一个错误数值作负对照；两者都通过或都失败不能证明检查器有效。比较浮点数时使用题目合理的明确舍入容差。数字核验通过后仍要检查分析单位、适用人群、阈值选择、临床结论和所有联动位置。

## 体素与物理坐标

`scripts/geometry_oracle.py <packet.json> <new-result.json>` 要求明确的 `voxel_to_world` 4×4 仿射矩阵、`coordinate_frame` 和 `index_convention=zero_based_voxel_centers`。`world_unit` 支持 mm、m、micron；未知单位不默认 mm。可给 `foreground_voxels`、`voxel_points`、按点序号的 `distance_pairs`。体素体积使用线性部分行列式绝对值；含剪切时不能用三个轴步长的乘积替代。掩膜体积基于完整二值体素计数，不推断部分容积。

依据 [NiBabel 坐标说明](https://nipy.org/nibabel/coordinate_systems.html)、[仿射轴步长说明](https://nipy.org/nibabel/reference/nibabel.affines.html) 及 [NIfTI 原始头文件规范](https://github.com/nipy/nibabel/blob/master/doc/source/external/nifti1.h)。程序不替作者选择冲突的 qform/sform，不从方向符号猜测解剖左右，也不把点间距离说成分割表面 HD95。

## 重建误差与 PSNR 汇总

`scripts/psnr_oracle.py <packet.json> <new-result.json>` 的 images 每行必须给 image_id、patient_id、evaluation_region、evaluated_elements、squared_error_sum，以及已知 data_range 或 null。分别计算等图像均值、先按患者平均再等患者平均、合并平方误差后的 PSNR；它们不是同一个估计量。未知范围不由样本最大最小值猜测；不同范围不生成伪共同范围。零误差用明确的正无穷状态保存，负 PSNR 不自动判错。不能从均值 PSNR 反推唯一的合并 MSE。

公式和范围语义参照 [scikit-image 指标文档](https://scikit-image.org/docs/stable/api/skimage.metrics.html)，聚合定义由每道题明确给定。独立核验使用实际合成图像数组及本机 scikit-image；不据 PSNR 推断 SSIM、病灶保真或临床获益。

## 数据划分与拟合来源

`scripts/split_oracle.py <packet.json> <new-result.json>` 接受 records（sample_id、split、可选 patient_id/site_id），以及明确的 declared_disjoint_by。它报告实际交集与声明是否一致；缺少患者 ID 时不能称患者互斥。共享站点本身不等于违反患者互斥。fit_operations 明确给操作名、fit_sample_ids 和 allowed_splits；不把在测试集上执行 transform 误称为用测试集拟合。最终在 train+validation 上重拟合可按明确协议检查，不擅自认作错误。

方法依据 [scikit-learn 数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html) 和 [组别交叉验证说明](https://scikit-learn.org/stable/modules/cross_validation.html)。工具只审查已给记录；不能靠改论文、改患者编号或重新标注 split 修复已经执行的泄漏，也不替 A/B 宣称本组真实数据划分已经核验。

## 二值分割重叠与空掩膜

`scripts/segmentation_oracle.py <packet.json> <new-result.json>` 明确 counting_unit=voxel、foreground_definition；images 每行给 TP/FP/FN、image_id、patient_id、evaluation_region。both_empty_policy 可声明 one、zero、exclude；缺省 unknown。不得为了提高均值擅自去掉空掩膜；排除时报告图像和患者分母。分别保留等图像、等患者与合并体素统计，均值 IoU 不能直接非线性转换为均值 Dice。

这些是本项目原创的定义检查；指标选择与聚合注意事项参考 [Metrics Reloaded 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11182665/)。工具不将体素重叠当成病灶检出、边界距离或临床收益，也不强制所有研究采用同一空掩膜约定。

## 统一入口与新增医学证据类型

`python scripts/medical_qa.py <oracle> <packet.json> <全新结果.json>` 提供统一入口。所有结果只说明给定数据与给定定义的关系；原始证据可进入允许输入，答案侧结果不能进入纠错实例。字段定义见同名脚本及 `test_*.py` 中可执行的正负例。本地标准库实现不要求安装 SciPy；D 的独立交叉核验另使用 NumPy、SciPy、statsmodels、scikit-learn，实际版本保存在逐轮 receipt。

| 类型 | 核验内容与边界 |
|---|---|
| diagnostic | 明确 TP/FP/TN/FN、分析单位与抽样设计；Wilson 区间仅在独立单位已明确时计算，样本 PPV 不直接外推目标人群。 |
| paired | 按 unit_id 配对，明确缺失配对政策；精确 McNemar 只用不一致配对，不用两个独立比例替代。 |
| multiplicity | family_ids 必须与全部检验匹配；Holm 与 BH 分开，依赖假设和预先选择情况保持明确。 |
| calibration | 原始概率与标签计算 Brier、未截断 log loss、明确分箱的 ECE；概率为零且实际有事件时保存正无穷状态，不悄悄裁剪。 |
| survival | 单事件右删失 KM，明确事件与时间单位；同刻删失仍在该刻事件的风险集中，不推断竞争风险或延迟入组。 |
| agreement | A−B 方向、单位和一人一对记录；均值标准误不是个体差异 SD，LoA 不是均值 CI，临床可接受性仍待依据。 |
| decision_curve | 阈值概率和代价比计算样本 net benefit，同时保留 treat-all/treat-none；不宣称已经验证临床效用。 |
| flow | 扫描级排除原因取并集，区分唯一患者、扫描和已知结局；缺失结局不填阴性。 |
| effects | 风险差、百分点、相对变化与 odds ratio 分开；零分母未知，不擅加连续性校正。 |
| latency | 明确 warmup/measurement、批大小、完成数、时间单位和计时范围；失败耗时保留，只有顺序不重叠窗口可汇总吞吐量。 |
| noninferiority | 必须 effect_scale=additive_difference，明确效应方向、预设界值、CI 类型和水平；比值尺度不支持，严格边界、等效与非劣分开，不从“不显著”推导等效。 |
| surface | 明确共同物理坐标系与点采样；对称 Hausdorff、合并点 HD95、两个方向分位数最大值分别报告，空点集保留未知。 |
| multiclass | 真值行/预测列、完整类别序列和零分母规则；macro、micro、support-weighted 分开，不能把宏 precision/recall 的调和均值当宏 F1。 |

原始定义与对照实现参见 [statsmodels 比例区间](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html)、[多重检验](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)、[SciPy 点集 Hausdorff](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.directed_hausdorff.html) 和 [scikit-learn 多分类汇总](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)。网页 stable 版本不代表本机核验库版本；具体版本以 receipt 为准。

## 从数值程序绑定到稿件

`evidence_bundle.py CASE SPEC NEW_RESULT` 要求 packet_file 真正在 solver_files 中，并逐个检查指定原稿/母稿数值的锚点、出现次数、结果路径与明确容差。一个位置改对而另一处仍错必须失败。检查是选定数字的 QA，不是全篇语义批准；正负变体和正确对照都应保留。

`rounding_oracle.py` 对显式舍入规则求可能的整数分子范围；多个可行分子时不能猜唯一人数。`evidence_authority.py` 使用明确的来源用途和 supersedes 关系，拒绝循环权威，不把方案中的计划值当执行事实，也不靠多数票解决草稿冲突。

`root_mutator.py` 从同一冻结母稿同时注入根错误的全部关联位置；先验证锚点次数、写入范围和非重叠性，再生成副本。它不改证据，不自动审定科学合理性，也不创建新的独立家族。私有变异记录与正确母稿不得随 solver 输入导出。
