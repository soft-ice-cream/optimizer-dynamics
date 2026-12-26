# 如何复算和理解原始结果

所有命令从仓库根目录执行。读取已发布结果只需要 Python 3.12 标准库，既不下载数据也不训练模型。

```bash
python -B -m phase3.verify --check
```

脚本会验证平台和起点，独立正交化每条记录，枚举配对自助重采样，在临时目录重建结果表和图，与仓库中的文件比对。`--write` 用于明确重新生成本阶段的派生结果文件。神经网络求导、两种刚度的例子和训练需要 PyTorch 与 torchvision。原始 [GitHub CPU 工作流](https://github.com/soft-ice-cream/optimizer-dynamics/blob/6cc2e8e7751686f11dd99165f70fa1ecf09b90d3/.github/workflows/vit-transfer.yml)锁定 Python 3.12、PyTorch 2.8.0 CPU、torchvision 0.23.0 与 NumPy 2.2.6。

```bash
python -B -m phase3.check
python -B -m phase3.example
python -B -m phase3.feedback
python -B -m phase3.run --smoke --arm R --time-batches 18
```

[完整方案](PLAN.md)中的单个真实训练任务可用 `python -B -m phase3.run --arm W --seed 6701` 执行。它需要 CIFAR-10，默认下载至当前目录的 data，也可指定已有的 CIFAR_HOME。输出会写到当前目录，复跑前应保留上一次的同名文件。完整工作流可在 GitHub Actions 的 ViT constrained direction transfer 页面手动触发。GPU 版依照[计算平台说明](BACKEND.md)使用已有数据。对单个起点提供原始 `time_batches` 可复现等时对照使用的批数，重新按时间运行会有浮动。CUDA 与 CPU、PyTorch 版本、底层浮点归约不同都可能影响训练轨迹。时间对照按实现测量，前 17 批复用缓存，继续扩充的批次含额外增强和搬运，最后一批若超时则不计入决策。

## 文件与字段

|文件|内容|
|---|---|
|`selection.json`|主平台及各平台已归档的任务数。主平台只取完整的 18 个任务|
|`cpu/choose-*.json`、`cuda/choose-*.json`|单个优化器和种子的训练摘要。只含 14 维方向、约束、指标、校验摘要和计时|
|`results/TABLES.md`|主平台所有对比、种子胜负、方向迁移和实际成本|
|`results/paired.csv`|各对照的配对差、胜负、双侧符号检验、自助均值区间和逐个去掉一个种子后的均值范围|
|`results/methods.csv`|第 33、48 步的平均交叉熵、准确率和相对原步改善|
|`results/seeds.csv`|每条记录的几何、灵敏度、选择成本和交叉检验|
|`results/SENSITIVITY.md`、`probe_parts.csv` 与 `probe_stability.csv`|每次删去一批评价图片的敏感性分析，不改变主终点|
|`results/sources.csv`|对应 JSON 原始字节的 SHA-256、初始参数和样本排列哈希|
|`replication/`|另一平台独立结果及 `hardware.csv` 跨平台核对。两平台重复使用相同种子，不能叠加为更多独立起点|

### 单次任务

- `init` 和 `order` 分别是初始化与 45000 个训练样本索引排列的哈希。两者相同是配对的必要核验，不能据此推出所有浮点状态完全相同。
- `w, a, t, c2` 是原始块长度、当前梯度投影、衰减投影、固定衰减的平方范数。`b` 保存每种选向方式给出的未做约束投影的块代价梯度。`norms` 是投影后的范数，`x` 是选中的块长度。`oracle` 是所有决策都已锁定后计算的真实后缀导数。
- `eval` 内 `ce33` 为第 33 步 B 损失，`ce, acc, parts` 为第 48 步 B 损失、准确率和 5 个分批损失。`norm` 是总步长相对误差，`slope` 以当前批梯度范数乘原总步长为分母，`dist` 是距原步的绝对范数，`offset_err` 为写回偏差范数除以原总步长。
- `cross` 中 VA、VB、RA、RB 的首字母分别指虚拟或真实后缀，第二个字母指选向或评价图片。`seconds.full` 等于虚拟预演及终端 A 梯度加完整反扫。`seconds.external_only` 仅含删反馈反扫。`total` 含所有评价与后验诊断。
- 保留了系数向量和 FP32 残差读数。独立程序可以从头核算系数约束和记录之间的一致性。若要逐参数重算实际写回误差，需重跑对应训练。

### 派生表

- CSV 中交叉熵的单位是每样本自然对数单位。准确率为 0 至 1 的比例。Markdown 中差值放大一百万倍，绝对损失保留原单位。
- `diff_k` 为方法 k 的损失减完整法损失，`gain_k` 为原步损失减方法 k 的损失。`T_*`、`C_*`、`net_*` 分别为半差、偶部、净收益。`cost_pool` 和 `cost_now` 是完整法相对两种静态法的计时倍数。
- `cos_B_k` 表示方法 k 与真实后缀投影导数的余弦，`best_B` 为同角度下一阶奇部的球面上界。`percentile_k` 为一阶球面百分位的小数，要求整个 11 维切空间单位球面可行。它是后验读数。
- `virtual_k + transfer_k + finite_resid_k = diff_k`。三项是预演一阶优势、替换成真实目标的改变量和剩余项。`linear_k` 是前两项之和。`turn_new_k` 和 `turn_cost_k` 分别表示完整法相对 k 的额外方向贡献与转离原方向的影响。二者之差等于 `linear_k`，退化时留空。
- `win_above_1em7` 等列是对小差值的补充读数，表示配对差严格超过十的负七次方的起点数。主计数始终按严格大于零判断。`hardware.csv` 的 `bias_k` 是 CPU 配对差减 CUDA 配对差。跨平台方向余弦比较的是相应的 14 个块系数，无法据此推断所有参数向量的相似性。
