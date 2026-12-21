# 错误频率与平均严重程度的联合检验

先读[实验报告](实验报告.md)与[两工况对照图](联合风险对照.png)。最终双工况模型从 [broad.py](broad.py) 的 apply_broad 进入。完整输出在 [wide_summary.csv](results/wide_summary.csv)，分位置结果见 [wide_groups.csv](results/wide_groups.csv)，另有[单点与前缀诊断](results/time_metrics.csv)。[实测分支](real/README.md)单独使用局部 FIR 组合。

## 无需联网或训练

在本目录执行。检查环境为 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0、threadpoolctl 3.5.0。重画图需要 Matplotlib 3.10.0 和中文字体。

~~~powershell
python verify.py
python physics/verify.py
python real/verify.py
python chart.py
~~~

第一项使用独立数值积分计算高斯余项，逐步复算固定顺序检验、各风险阈值、尾部平均、保存的实际预测与截断前缀。第二项核对物理滤波原始样例及不同投影参照。第三项用误差矩阵验证试次隔离、组合权重、校准和各实测汇总。包中不包含原始实测时序、训练数据缓存或编译缓存。

~~~python
import numpy as np
from broad import apply_broad
with np.load("results/wide_example0.npz") as f:
    z = apply_broad(f["a"][:, :128], f["pre"], f["pos"])
    np.testing.assert_allclose(z, (f["b"] + 0.207*f["u"])[:, :32], atol=4e-6)
print(z.shape)
~~~

输入为辅助通道 [B,96+t]、可见目标历史 [B,96]、六个名义位置之一或 [B] 数组。1 ≤ t ≤ 96，返回 [B,t]。输入单位、采样率与测点系数应符合模拟模型。函数对每次传入的前缀重算，无需未来信号。严格条件保证针对完整 96 步缺口和已校准的两个总体，不能保证较短缺口、每个位置或单个时刻的表现。代码可用于研究，未针对现场量纲与真实设备做工程标定。

## 保存的分支

- [predict.py](predict.py) 的 reconstruct 用于初始 3 种旧网络和新联合网络的复现。默认 joint273、both 是先检验两个阈值再限制经验尾均值。single 只校准 0.02，double 校准两档，robust 同时使用两总体的经验限制。certified 是带能量约束、以总体为分母的单工况版本。
- [trigger.py](trigger.py) 的 triggered 是原工况网络首次越界触发后，按实际更新缺口校准的策略。其首次失败和后续修正分开保留。[首次失败记录](results/initial/steps_conditional.csv)与[修改说明](trigger_revision.md)。
- [broad.py](broad.py) 的 apply_broad 是最终双工况方案。网络训练与校准阶段有两类记录，推断时无需真实工况或切换标签。0 为原工况，1 为偏移工况。wide 是联合校准的策略，unscaled 使用同一网络与触发且不缩放，earlier 仅用原工况的旧触发策略。
- [结果总表](results/summary.csv)中的 gain 为百分数，worse、moderate、severe 等事件率为小数。cvar 按最大 1% 的概率质量计算。cal、altcal、test、shift 的压缩统计矩阵各方法按列存 A、B、基准 MSE，测试额外包含无噪目标对应的 B 和基准 MSE。trigger 和 wide 系列的统计前五列为 A、B、基准 MSE、更新时刻比例、位置，wide 测试的后五列为对应的原网络对照。
- [实测报告](real/README.md)同时报告最差向上取整样本数的均值与精确到 1% 概率质量的 CVaR。主报告使用后者。实测样本在之前轮次中已使用，此处仅为回顾性分析。

## 从保存的权重开始完整复现

以下脚本会重写同名评分和中间文件，建议在另一个解压目录运行。模拟与校准会生成大量独立记录，耗时明显长于离线核验。

~~~powershell
python simulate.py
python predict.py
python physics/baseline.py
python certificate.py
python analysis_joint.py
python trigger_dev.py
python trigger.py --initial
python trigger.py
python broad.py
python instant.py
python verify.py
python physics/verify.py
python real/verify.py
python chart.py
~~~

实测分支若需要重拟合权重，请依次运行 python real/joint.py 和 python real/stress.py，再运行 python real/verify.py。它使用包中已有的历史候选误差 Gram 矩阵。

## 可选重训

使用 Python 3.13.7、PyTorch 2.9.0.dev20250909+cu128、NumPy 2.3.4、RTX 5060 Laptop GPU 训练。主环境执行 simulate.py 后、predict.py 前可插入下列步骤。若解释器位置不同，替换训练解释器路径即可。train.py --controls 用于从头重训上一轮已冻结的三个对照，默认复现无需执行。不同硬件或库版本可能改变训练结果，重训后应重新执行校准、测试，不能套用原系数。

~~~powershell
python -c "from data import fit_base; fit_base()"
$trainPython = "C:\Users\Laplace\.conda\envs\laplace01\python.exe"
& $trainPython train.py --controls
& $trainPython train.py
python broad_train.py --generate
& $trainPython broad_train.py
~~~

所有评分文件生成后，可用训练解释器运行 torch_check.py，对照 NumPy 与 PyTorch 的冻结模型输出。python package.py 在上级目录创建 resoss_joint.zip，并在临时解压目录核查本地链接、核验程序与示例。
