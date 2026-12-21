# 复查与重跑

当前目录为 resoss_stability。[主报告](README.md)解释实验设计和局限。默认 Python 3.13.5，NumPy 2.1.3，SciPy 1.15.3，pandas 2.2.3，matplotlib 3.10.0。矩阵与续训在 laplace01 使用 PyTorch 2.9.0.dev20250909+cu128 和 RTX 5060 Laptop GPU。程序采用 MKL 顺序模式，避免多个 OpenMP 运行库同时初始化。大矩阵计算在无 CUDA 时自动用 CPU。机器精度、求解器版本和并行顺序会影响接近简并的子空间。

直接检查已有输出，以下命令不需重跑训练。

~~~powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
python -X utf8 -B -W error check_detuning.py
python -X utf8 -B -W error check_limit.py
& $gpu -B verify_operator.py
python -X utf8 -B -W error audit.py
~~~

完整重跑会覆盖当前目录 out 中的同名表与逐条路径。需保留同级 [resoss_function](../resoss_function/README.md) 的 train.py、spectrum.py、probe.py 与该目录 out 下的 spectrum.csv、s_ 和 probe_ 开头的 36 对检查点文件。脚本用相对于源码的路径。请在复现副本中运行。

~~~powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
& $gpu -B boundary.py 0 36
& $gpu -B check_boundary.py
& $gpu -B replay.py 0 36
python -B report.py
python -B prefix.py
& $gpu -B subspace.py states sparse
& $gpu -B control.py 100 112
python -B control_report.py
& $gpu -B sensitivity.py
python -B plot.py
python -X utf8 -B -W error audit.py
~~~

- [boundary.py](boundary.py) 使用完整广义 Gauss–Newton 谱，矩阵作用通过逐样本的输出因子完成。输出 b_0 至 b_35。full 为估算的临界原始步长，res 为临界算子特征向量的相对残差，gap 为能量模型与完整模型的相对边界差。[check_boundary.py](check_boundary.py) 对同一有限谱另求反馈最大特征值，[verify_operator.py](verify_operator.py) 用独立构造的小型增广矩阵验证。
- [replay.py](replay.py) 保存配对路径和随机抽样索引。[report.py](report.py) 按训练状态所属划分整体留出，matched.csv 的 capped 是每个起点触顶路径数的组内均值。任务 0、1、2 依次为 Digits、Wisconsin、Diabetes。
- [prefix.py](prefix.py) 生成新划分的训练前缀。[subspace.py](subspace.py) 在原中期起点做 5% 模态对消融，在新起点只读训练数据构造投影。
- [control.py](control.py) 候选顺序由 configs 确定。每个 paths 文件保留训练批次序号、验证路径损失、验证选择的行号和独立测试路径损失。[control_report.py](control_report.py) 产生测试均值和多重比较校正。shared 在计算时传入联合子空间的占位矩阵，两个投影系数为零，故 shared 行的 overlap 列没有方向选择意义。
- [sensitivity.py](sensitivity.py) 单独保存扩展候选、选参和测试，sensitivity.csv 的 test 是不含暂停选项的结果，chosen 允许依据验证损失直接停在当前状态。[plot.py](plot.py) 从结果生成主图。[audit.py](audit.py) 独立复算选择、符号检验及部分路径。
