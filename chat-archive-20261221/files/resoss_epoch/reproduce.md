# 复现顺序与数据索引

本目录的输出均为可重算的本地文件。使用 PowerShell，在 `resoss_epoch` 下运行。`python` 为具有 NumPy、SciPy、pandas、scikit-learn、Matplotlib 的解释器。`$gpu` 为具有 NumPy 和 PyTorch 的解释器，本次用 RTX 5060。两者分开是为了复用本地已安装环境。绘图使用微软雅黑。依赖上一阶段 [resoss_function](../resoss_function/) 的 `probe.py`、`train.py` 和 `spectrum.py`，没有修改那些文件。以下命令会重新生成当前目录内的相应输出。

```powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
python -B -W error check_affine.py
python -B data.py
& $gpu -B branches.py 420 428
& $gpu -B experiment.py
& $gpu -B tangent.py
& $gpu -B mixture.py
python -B -W error audit.py
python -B -W error precision.py
& $gpu -B verify.py
python -B -W error results.py
python -B -W error figure.py
python -B early_check.py data
& $gpu -B early_check.py run
python -B -W error early_check.py report
```

若只重算统计和绘图，运行 results.py、figure.py 与 early_check.py report。最后三行是[九轮补充实验](early_plan.md)，用新划分 r=600…619 额外训练 600 条轨迹。其[独立双精度复核](out/earlycpu.csv)覆盖全部固定步长下的单轮平均和末步结果。切换 NumPy、PyTorch、GPU 型号或线性代数库可能改变高学习率下个别轨迹，见下方精度复核。

## 数据与训练

- [data.py](data.py) 生成 sklearn 内置 Digits、Breast Cancer Wisconsin Diagnostic 和 Diabetes 的样本索引、预处理数据与初始化。任务编号分别为 0、1、2。训练集大小分别为 1072、336、256。除 Digits 按固定范围缩放，其余标准化只用训练集。回归目标也按训练集标准化。分类分层切分，余下数据平分给验证和测试。
- [common.py](common.py) 实现等长批次、重球更新及读出。每批 16，动量 0.9。RR 每轮独立打乱一次，IID 每批独立、批内无重复。输入层与输出层均含偏置，单隐层 16 单元 tanh。多分类和二分类采用交叉熵，回归采用一半均方误差。`metric` 为准确率或标准化 RMSE。
- [branches.py](branches.py) 对 `r=420…427` 的每个起点先用 RR 训练 8 轮，固定该点训练集平均广义 Gauss–Newton 矩阵的前四个特征方向，然后每种抽样各续训 64 条路径、40 轮。训练步长分别为 0.06、0.03、0.003。`out/branch_*.npz` 保存状态、投影与分支指标，`out/trace_*.csv` 保存分解，汇总见[原量](out/mechanism.csv)与[方差比](out/ratios.csv)。`center` 是平均参数处的损失，不能用来代替平均预测处的损失。
- [tangent.py](tangent.py) 使用同一重排和起点，恢复逐样本广义 Gauss–Newton 矩阵。两个版本分别只保留中心化激励、恢复起点平均梯度和动量。核对 24 个起点的显式雅可比乘积。[mixture.py](mixture.py) 重放实际网络，双精度重算预测和平均预测的损失。它们属于事后机制分析。
- [experiment.py](experiment.py) 用 `r=500…519` 重新从头训练 32 轮。原始步长分别搜索 {0.01, 0.03, 0.06, 0.12, 0.18}、{0.001, 0.003, 0.01, 0.03, 0.09}、{0.0003, 0.001, 0.003, 0.01, 0.03}，每个有恒定及余弦降至 1% 两种日程。九种读出共 25 个配置，使用相同梯度序列和超参数的候选共享训练轨迹。2 个初始化的验证损失取均值，先选后测。为便于并行，测试初始化也训练全部 10 个超参数，但只对已选模型计算测试指标。合计 3600 条训练轨迹，未计机制实验与复核。`out/tune_*.npz` 保存验证值与选择，`out/test_*.csv` 保存选中候选的测试指标。

## 读出名称

| 字段 | 使用的参数 |
|---|---|
| last | 第 32 轮最后一次更新后 |
| end | 最后 K 轮的轮末位置等权 |
| mean | 最后 K 轮所有更新前位置等权 |
| kay、hann、ramp | 轮内等权，轮间按抛物线、Hann、线性递增加权 |
| ema | 由初始参数开始，每次更新前取新样本权重 $2/(Km+1)$，稳态平均滞后与均匀窗相同 |
| iidlag、rrlag | 以最后一轮中心为时间原点，约束权重和为一、时间一阶矩为零，分别最小化权重或其补零差分的平方和，允许负权重 |
| 后缀 _same | 固定常数步长，用 mean 在 K=8 选出的步长评估各方法，末步用 K=1，其他均用 K=8 |

## 数值复核

1. [check_affine.py](check_affine.py) 枚举所有 6 个轮排列。用稳态矩与正向递推核对 [64 组协方差](affine.csv)，K 不超过 4 时再枚举全部 $6^K$ 条路径并积分初态二阶矩。两种核验的最大相对误差约 $1.33\times10^{-8}$ 和 $6.87\times10^{-15}$。
2. [audit.py](audit.py) 独立检查 120 组验证网格，60,000 条验证值及 2,160 条选中测试记录的参数一致。再用 NumPy 双精度训练全部入选配置对应的 654 条轨迹。每条读出比较两次验证和一次测试的损失，任一差达到 $10^{-4}$ 即标记。首次仅抽查 r=500 时通过，扩大至所有划分后有 35 条超限，见[逐项记录](out/audit.csv)。保留标记及原始数据。审计脚本会在此前范围以外出现超限时中止。
3. [verify.py](verify.py) 对三个敏感划分做[同精度重放](out/replay_flags.csv)。三个初始化合计 105 个被核对的单精度读出与原值完全一致。双精度 CPU 和 GPU 各自独立训练仍有 63 个读出损失差达到 $10^{-6}$，最大约 0.0291。把 GPU 每一步的初始状态交给 NumPy 计算相同的下一步，[19,296 个一步对照](out/one_step.csv)的最大坐标差为 $8.88\times10^{-16}$。这一结果支持误差累积放大的解释，无法保证每条长轨迹在不同平台一致。
4. [precision.py](precision.py) 在两个抽样模式、全部 20 个 Digits 划分上，从双精度训练重新做验证和测试，保留[重新选择结果](out/reselect.csv)。额外只把初始参数舍入到单精度再转回双精度，其余运算不变，查看[初值扰动结果](out/perturb.csv)。[results.py](results.py) 给出[敏感性汇总](out/sensitivity.csv)、[预定检验](out/primary.csv)和[全方法指标](out/performance.csv)。[figure.py](figure.py) 从汇总数据生成[机制图](out/summary.png)。
