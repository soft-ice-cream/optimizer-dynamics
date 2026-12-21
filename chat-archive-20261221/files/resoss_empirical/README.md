# 从完整记录学习跨测点校正

先读[实验报告](实验报告.md)、[实测分支](real/README.md)与[物理参照](physics/README.md)。本目录包含主模型和补充模型的权重、离线检查样例、逐轨迹风险统计量以及完整复现脚本。提供的推断函数不依赖精确动力学参数或条件均值。

## 离线核查

在本目录执行下列命令。验证使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0、threadpoolctl 3.5.0。重画图形使用 Matplotlib 3.10.0 和中文字体。

~~~powershell
python verify.py
python physics/verify.py
python real/verify.py
python chart.py
~~~

第一项用二分法独立复算允许幅度，对照程序中求根公式。检查保存的分组及总体得分、无噪与带噪差值、因果前缀与两总体补充试验。物理核验使用前代保存的样例，实测核验使用候选误差的 Gram 矩阵，均无需访问原始实测记录。恢复完整仿真与真实记录需另外执行下文脚本。

## 直接运行保存的模型

~~~python
import numpy as np
from predict import reconstruct
with np.load("results/sample.npz") as s:
    estimate = reconstruct(s["a"][:, :116], s["pre"], s["pos"],
                           method="tail273", policy="global")
print(estimate.shape)
assert estimate.shape == (12, 20)
~~~

输入为辅助读数 [B,96+t]、目标可见历史 [B,96]、位置标量或 [B]。输出对应 1 至 t 的估计，1 ≤ t ≤ 96。推断基于当前前缀重新计算，尚未实现缓存隐藏状态的实时服务。采样率、测量通道、单位和模拟分布均以实验报告为准。请勿直接将模拟系数作为现场保证。

- history 为共同历史岭回归，fir 为全局 32 抽头校正。mse273 为普通训练，tail273 为含超限惩罚的网络。另有种子 419 和 991。square273 等为平方惩罚补充实验。
- full 不缩放。global 为总体校准。group 为分位置校准，要求六个已知位置之一。noise_global 与 noise_group 将测量目标超限率收紧到 2.5%。
- original 与 both 仅用于补充实验的网络，分别对应新同分布校准集、两总体取较小值。square 系列只能使用 full、original 或 both。主试验与补充试验的校准集和评价记录不同。
- [评分表](results/summary.csv)中 gain 为百分数，violation 为 0 到 1 的比例。bank、point、mid 表示以学习历史为缩放中心的三种物理输出。phys_ 前缀表示采用物理历史参照。phistory 是将物理历史估计自身作为对学习历史的建议。分位置策略的 scale 列是当批轨迹系数的均值，具体各位置系数见[校准表](results/calibration.csv)。
- scores_*.npz 每个方法依次保存每条记录的 A、B、历史参照 MSE。测试文件另有基于干净目标的 B 和参照 MSE 两列。repeat_*.npz 是补充试验的同类统计，方法顺序见 severity.py。训练、评分和部署脚本分别为 [train.py](train.py)、[score.py](score.py)、[predict.py](predict.py)。

## 从头复现

在工作目录保留写入空间，脚本会重写同名权重或结果。默认环境用于模拟、基线和评分，另一个安装 PyTorch 的环境用于训练。这里的训练环境为 Python 3.13.7、PyTorch 2.9.0.dev20250909+cu128、NumPy 2.3.4，使用 NVIDIA RTX 5060 Laptop GPU。其他环境可修改解释器路径，若同一环境满足所有依赖，可将训练命令也改用 python。跨设备重训不要求权重逐位相同。

~~~powershell
python simulate.py
python -c "from data import fit_base; fit_base()"
$trainPython = "C:\Users\Laplace\.conda\envs\laplace01\python.exe"
& $trainPython train.py
& $trainPython train.py --square
python predict.py
python physics/baseline.py
python score.py
python severity.py
python uncertainty.py
python verify.py
& $trainPython check_torch.py
python physics/verify.py
python physics/timing.py
python real/verify.py
python chart.py
~~~

若使用打包好的权重复算仿真，可省略 fit_base 和两次训练。check_torch.py 另用 PyTorch CPU 核对 NumPy 推断并计时。原始实测重新读取与训练见[实测说明](real/README.md)。压缩包不含 work、原始实测缓存或编译缓存。运行 python package.py 会在上级目录创建压缩包，并在临时解压目录执行离线测试。
