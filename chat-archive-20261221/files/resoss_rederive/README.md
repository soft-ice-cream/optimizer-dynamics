# 共振随机响应与训练风险

建议先读[研究结论](研究结论.md)。本目录为独立的再推导与数值复验，读取快照即可运行，不会改写原研究目录。预置的 results 文件可直接检查，重跑对应脚本会覆盖该脚本的同名实验记录，请在副本中复跑。

## 推导顺序

1. [离散共振与训练风险](离散共振与训练风险.md)从原 32 子步递推得到不同时刻激励的响应，构造时间桥、反射校正和块内配对，证明有限扰动均值恒等式和固定周期下的首项。
2. [慢时间定理](慢时间定理.md)证明先固定慢时长取多周期极限时，实用版的剩余条件方差从三阶降到至多五阶。[相量阶次核对](mechanics/相量阶次核对.md)使用生成元残差独立验证。
3. [有限周期的反例](review/有限周期的反例.md)解释为什么不能把实用版的改善推广到所有有限周期与所有梯度方向。[风险传递](learning/风险传递.md)讨论有限步 SGD、训练时复用标签及非线性优化。
4. [慢角谐波校正](慢角谐波校正.md)为事后扩展，给出按谐波传播修正时钟衰减的计算式。
5. [共振能量与随机响应](mechanics/共振能量与随机响应.md)和[终点桥校正](mechanics/任意终点的桥校正.md)是连续平均系统上的独立能量例子，任务与相量监督不同。[先例与证明边界](review/先例与证明边界.md)列出相关原始论文。

## 环境与快速核验

主实验使用 Windows 上的 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3，单线程 CPU。绘图另用 Matplotlib 3.10.0 和中文字体。只有独立神经网络梯度对照需要 PyTorch，支持用单独的解释器路径运行。所有命令从本目录执行。每条命令可单独运行。没有下载或训练额外模型的步骤。

~~~powershell
python -B audit.py
python -B -c "import validate; validate.check()"
python -B check_readout.py
python -B draw.py
~~~

若 Torch 在另一个环境，在 check_readout.py 后加上该环境的 python.exe 绝对路径。核验会以独立 CPU 进程运行 torch_check.py，避免不同数值库的 OpenMP 冲突。audit.py 用随包数据、冻结权重和种子重建测试设计，逐项核对 396 行结果与汇总。原核验记录见 [readout.json](results/readout.json) 和 [identities.json](results/identities.json)。

## 主实验复算

~~~powershell
python -B validate.py
python -B scaling.py
python -B confirm.py
python -B slow.py
python -B cost.py
python -B ablate.py
python -B harmonic.py
python -B audit.py
python -B draw.py
~~~

- [bridge.py](bridge.py) 包含相量矩、方向导数、白化与校正公式。方法名 step、anti、paired、bridge 依次代表主对照、正负反射、块内时间配对、解析时间桥。[cost.py](cost.py) 复用轨道前缀，提供可直接计算的 fast 函数。将 fast 的输出加在已积分的真实三矩上即可。前提是传入真实未来起点、参数和用于生成该段真实未来的同一随机种子，样本顺序、步数、周期及随机数抽取顺序全部相同。
- [readout.py](readout.py) 实现冻结 GRU 的双精度前向、全参数梯度 Gram 矩阵、读出训练和独立测试评分。[confirm.py](confirm.py) 生成主实验。每个 block 文件包含每个起点的矩方差、梯度方差、每次拟合的两个复残差头和直接测试误差。原始轨迹按种子重新生成。
- [plan.md](plan.md)、[confirmation.md](confirmation.md)、[harmonic_plan.md](harmonic_plan.md) 说明探索与复验的区别。后两轮消融属于事后研究。散列只用于检查内容一致性。results/fixed.json 记录主实验设置和代码，results/reference.json 记录从旧归档逐字节复制的依赖子集。reference 仅供导入，此处没有打包旧工程全部训练脚本和私有工作目录。
- [blocks.csv](results/blocks.csv) 和 [summary.csv](results/summary.csv) 中 m 表示各查询三个复矩的平均方差，grad 为条件梯度方差迹，noise 为训练未来噪声传到读出的测试 MSE 分量，risk 为直接测试 MSE。gain 是相对主对照的降幅，drop 是绝对下降，lo、hi 是绝对下降的块级区间，wins 为改善块数。0 表示标准组，1 表示压力组。[comparisons.csv](results/comparisons.csv) 还提供各消融组内指定基线的结果。计时不应跨机器直接比较。

## 独立数学核验

~~~powershell
python -B review/check_direction.py
python -B learning/check.py
python -B mechanics/check_fifth.py
python -B mechanics/check_energy.py
python -B mechanics/check_energy.py --refine
python -B mechanics/check_terminal.py
~~~

能量例子的加密网格耗时较长，不影响主实验复现。模拟器的有限能量断言只用来诊断数值发散，没有对轨迹按阈值筛选。
