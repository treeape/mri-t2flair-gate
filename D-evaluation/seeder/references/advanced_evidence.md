# Structured evidence extensions — second public development batch

These helpers accept explicit evidence packets. They do not parse a manuscript automatically or establish scientific truth. The D manager validates generated raw facts; a solver may use them only on its allowlisted evidence. No hidden oracle output is sent to the solver.

Run `python scripts/medical_qa.py <name> <packet.json> <new-output.json>` in the seeding package, or `scripts/medical_evidence/medical_qa.py` in the correction package. Missing required definitions are a reason to request evidence, not to choose convenient defaults.

The original 96-row error catalog is unchanged; these are executable sub-capabilities, not 50 newly independent taxonomy categories.

|Entry|Evidence question|
|---|---|
|`volume_overlap_bounds`|掩膜体积与空间重叠的可行范围|
|`match_packet`|病灶检测的一对一最大匹配|
|`froc`|含阴性影像的 FROC 分母|
|`paired_sign_test`|连续配对符号检验与零差值|
|`paired_signflip`|保持配对的精确符号置换|
|`monte_carlo_p`|有限随机置换的非零 P 值|
|`simultaneous_normal_ci`|完整检验族的同时置信区间|
|`ratio_equivalence`|比值尺度等效性界值|
|`endpoint_chronology`|终点变更与结果接触时间|
|`validation_provenance`|地理外部验证与时间验证分离|
|`target_net_benefit`|患病率迁移后的净获益算术|
|`modality_rescale`|影像模态缩放与重复应用保护|
|`coordinate_convention`|RAS/LPS 坐标约定转换|
|`grid_extent`|体素支撑范围与中心间距|
|`resample_origin`|重采样网格中心与原点对齐|
|`crop_coordinates`|裁剪后的物理坐标保持|
|`dicom_window`|DICOM 显示窗与物理值分离|
|`acquisition_acceleration`|含校准线的真实采集加速比|
|`denormalize_error`|共享归一化下的误差单位还原|
|`global_ssim`|全局 SSIM 与局部窗口定义|
|`normalized_rmse`|NRMSE 分母约定与退化输入|
|`competing_incidence`|竞争事件累积发生率|
|`delayed_entry_km`|延迟入组风险集与生存估计|
|`risk_table`|风险人数表的时点前后约定|
|`reverse_km`|反向 Kaplan-Meier 随访时间|
|`conditional_survival`|地标条件生存与尾部外推限制|
|`one_way_icc`|重复测量 ICC 模型与负估计|
|`hedges_g`|独立组标准化效应与小样本校正|
|`combine_summary`|分组汇总的组内及组间方差|
|`cluster_design_effect`|聚类相关下的设计效应|
|`attrition_inflation`|失访膨胀样本量与向上取整|
|`log_ratio_interval`|对数效应区间反变换|
|`mean_normal_interval`|均值区间与已声明近似假设|
|`fisher_correlation`|相关系数区间与独立样本边界|
|`fixed_meta`|共同效应合并与异质性分离|
|`random_meta_dl`|随机效应方差与非负截断|
|`person_time_rate`|人时事件率与累计风险分离|
|`verification_bounds`|缺失参考标准的诊断性能界限|
|`missing_risk_bounds`|缺失二元终点的组间最坏界限|
|`restricted_mean_survival`|限定随访期内的限制平均生存时间|
|`likelihood_transport`|患病率迁移与诊断似然比|
|`binary_association`|不平衡诊断一致性与退化矩阵|
|`threshold_confusion`|分数方向与阈值相等时的分类|
|`partial_roc`|限制假阳性区域与标准化部分 AUC|
|`top_k`|多类别 top-k 与并列分数|
|`ordinal_kappa`|有序类别加权一致性|
|`multiclass_probability`|多类别概率评分的尺度|
|`multilabel_metrics`|多标签整例正确与标签错误率|
|`weighted_effective_n`|权重集中度与有效样本量边界|
|`fold_aggregation`|不等大验证折的汇总与不当标准误|

Input fields and boundary checks are explicit in each small `*_extensions.py` module. Use the public numerical fixture manifest for runnable packets, when supplied with the release. Scope/assumption output must travel with any recomputed number.

Validation: independent NumPy/SciPy/statsmodels/scikit-learn/scikit-image checks plus analytical controls. Libraries are test dependencies only; the tools use the Python standard library. This is not evidence of a correction-model accuracy improvement.
