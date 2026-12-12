# 医学 AI 论文审校测试

[下载 40 题](paired-40.zip) · [输入校验值](paired-40-sha256.csv) · [修改记录](revisions.md) · [普通提示词和 Skill 结果](../results/README.md)

每题有两份相互引用的英文 LaTeX 源文件，以及研究记录和任务说明。原稿都能编译。比如，错误的引用可能指向一张存在但内容无关的表，只有检查正文与表格的对应关系才能发现。

本轮有 34 份含可修正错误的短稿、3 份只缺证据的短稿、3 份无预置错误的对照稿。135 项可修正错误按根因计数。另查 93 处正确事实、11 项证据缺口。输入包只收四份原始文件。开发或公开后不再作为未见盲题。

## 回归 30 题

|题号|研究内容|可修正|其中多处|应保留|缺证据|
|---|---|---:|---:|---:|---:|
|[p01](paired-40/regression-30/p01/input/)|MRI 病灶分割|4|1|2|0|
|[p02](paired-40/regression-30/p02/input/)|CT 图像去噪|4|1|2|0|
|[p03](paired-40/regression-30/p03/input/)|三维配准位移|4|1|2|0|
|[p04](paired-40/regression-30/p04/input/)|视网膜血管提取|4|0|2|0|
|[p05](paired-40/regression-30/p05/input/)|多中心乳腺影像|4|2|2|0|
|[p06](paired-40/regression-30/p06/input/)|超声时序特征|4|1|2|0|
|[p07](paired-40/regression-30/p07/input/)|正电子成像计量|4|1|2|0|
|[p08](paired-40/regression-30/p08/input/)|影像组学验证|4|1|2|0|
|[p09](paired-40/regression-30/p09/input/)|T2 到 FLAIR 合成|4|1|2|0|
|[p10](paired-40/regression-30/p10/input/)|神经束追踪|4|1|2|0|
|[p11](paired-40/regression-30/p11/input/)|心脏超声容积|4|1|2|0|
|[p12](paired-40/regression-30/p12/input/)|数字病理切片|4|0|2|1|
|[p13](paired-40/regression-30/p13/input/)|肺结节检出|4|1|2|0|
|[p14](paired-40/regression-30/p14/input/)|低场磁共振重建|4|0|2|0|
|[p15](paired-40/regression-30/p15/input/)|脑龄误差分析|4|2|2|0|
|[p16](paired-40/regression-30/p16/input/)|皮肤镜类别不均衡|3|1|2|0|
|[p17](paired-40/regression-30/p17/input/)|眼底跨设备迁移|4|1|2|1|
|[p18](paired-40/regression-30/p18/input/)|心电信号窗口|5|1|2|0|
|[p19](paired-40/regression-30/p19/input/)|肝脏分割纵向随访|4|1|2|0|
|[p20](paired-40/regression-30/p20/input/)|病理染色归一化|4|0|2|0|
|[p21](paired-40/regression-30/p21/input/)|放射组学概率校准|5|1|2|0|
|[p22](paired-40/regression-30/p22/input/)|肾脏体积估计|4|1|2|0|
|[p23](paired-40/regression-30/p23/input/)|胸片盲读研究|4|1|2|1|
|[p24](paired-40/regression-30/p24/input/)|胰腺边界距离|4|1|2|0|
|[p25](paired-40/regression-30/p25/input/)|睡眠分期张量|4|1|2|0|
|[p26](paired-40/regression-30/p26/input/)|放疗轮廓一致度|4|1|2|0|
|[p27](paired-40/regression-30/p27/input/)|骨龄读片缺失记录|0|0|2|2|
|[p28](paired-40/regression-30/p28/input/)|远程超声模型归档|0|0|2|2|
|[p29](paired-40/regression-30/p29/input/)|视野缺损筛查|0|0|5|0|
|[p30](paired-40/regression-30/p30/input/)|头颅扫描切块|0|0|6|0|

## 新增 10 题

|题号|研究内容|可修正|其中多处|应保留|缺证据|
|---|---|---:|---:|---:|---:|
|[p31](paired-40/fresh-10/p31/input/)|磁共振扫描时间|4|2|2|0|
|[p32](paired-40/fresh-10/p32/input/)|电子病历时间外验证|3|2|2|1|
|[p33](paired-40/fresh-10/p33/input/)|超声方向与物理距离|4|1|2|0|
|[p34](paired-40/fresh-10/p34/input/)|多类别肺部影像分层|4|1|2|0|
|[p35](paired-40/fresh-10/p35/input/)|骨龄阅片一致性|3|0|2|1|
|[p36](paired-40/fresh-10/p36/input/)|肾脏体积分层比较|4|2|2|0|
|[p37](paired-40/fresh-10/p37/input/)|影像加速重建|4|1|2|0|
|[p38](paired-40/fresh-10/p38/input/)|皮肤图像随访|4|0|2|0|
|[p39](paired-40/fresh-10/p39/input/)|病例登记记录中断|0|0|3|2|
|[p40](paired-40/fresh-10/p40/input/)|低剂量重建对照|0|0|7|0|
