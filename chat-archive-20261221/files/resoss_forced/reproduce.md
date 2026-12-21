# 计算与复查

从 resoss_forced 目录运行。父目录的 [resoss_function](../resoss_function/train.py) 提供数据和网络，[spectrum.py](../resoss_function/spectrum.py) 提供逐样本输出因子，[probe.py](../resoss_function/probe.py) 提供 GPU 基本运算。[前缀实现](../resoss_stability/prefix.py)经 prefix.py 加载后，把本轮输出目录定到当前 out。无需覆盖前阶段的数据和记录。

默认 Python 3.13.5，NumPy 2.1.3，SciPy 1.15.3，pandas 2.2.3，scikit-learn 1.6.1，matplotlib 3.10.0。PyTorch 在 laplace01 环境中运行。没有 CUDA 时会转至 CPU，运行较慢。矩阵乘法未启用 TF32。大矩阵主计算对 Digits 使用单精度，其余两任务双精度，真实网络批量续训使用单精度。子空间若有近简并，设备或库版本可能改变细微数值。

### 仅核验现有结果

~~~powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
& $gpu -B verify.py
& $gpu -B check_bellman.py
python -X utf8 -B -W error audit.py
~~~

### 从前缀重新计算

下列命令会覆盖本目录 out 的同名结果。复现实验建议在副本中运行。

~~~powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
python -B prefix.py
& $gpu -B forecast.py 220 236
& $gpu -B rollout.py 220 236
python -B results.py
& $gpu -B switches.py
& $gpu -B bellman.py 320 336
& $gpu -B cv.py 320 336
python -B cv_report.py
& $gpu -B value.py
python -B plot.py
python -X utf8 -B -W error audit.py
~~~

### 路径与字段

- [第一轮预测](forecast.py)仅使用训练输入、标签、参数和速度。pred 文件中的 values 为相对初始训练损失的估计改变量，按列为 det、add、drive、energy、indep、full。两组 action 各五行，内外步长比按 .05、.1、.2、.4、1 递增。[续训](rollout.py)以 choice 文件先存选择，run 文件 obs 的维度依次为第 8 或 32 步、训练或测试集、动作、轨迹。最后两种动作为双组验证和统一方向验证。off 仅含主设置第 8 步。
- [首轮汇总](results.py)生成按任务与阶段拆分的表格。task 为 0、1、2，依次指 Digits、Wisconsin、Diabetes。phase 为 0、1，对应初始与训练中期。arm 为 0、1，对应固定外部步长与匹配初始梯度均方长度。编号 r 不是倍率。switches 表里 full 与 alt 是从 0 起的动作编号。[异议重放](switches.py)对全部 9 个不一致的起点和尺度组合重新抽批。robust 表等于均值路径规则减去完整规则的损失，正数表示完整规则更好。
- [控制求解](bellman.py)生成仿射系数的参数坐标表示，[真实训练](cv.py)根据当前位移使用这些系数。cv 文件有测试结果、训练结果、实际系数、批次和策略名。[第二轮汇总](cv_report.py)输出检验，单位为比例。[理论损失差](value.py)直接计算简化控制律沿自身轨迹的加权平方误差，未四舍五入成百分数。
- [理论核验](verify.py)、[控制核验](check_bellman.py)、[CPU 复算](audit.py)和[绘图](plot.py)各自独立执行。
