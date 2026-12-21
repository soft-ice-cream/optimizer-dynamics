# 缺失测点的可靠在线状态估计

请先读[实验报告](实验报告.md)和[四层试验结构实测说明](real/README.md)。本目录可以独立使用。结果、训练权重和绘图数据均在包内，无需 ResOSS 旧版本。

## 不训练、不联网即可检查结果

在本目录用 Python、NumPy、SciPy 运行以下命令。图形复现还需 Matplotlib 与中文字体。

~~~powershell
python verify.py
python real/verify.py
python demo.py
python chart.py
python example.py
~~~

verify.py 用独立的矩阵指数与批量高斯条件化对照滤波递推，检查禁止回看、消去起点相关性的对照、配对统计与跨系统重采样。real/verify.py 从逐段平方误差恢复真实试次结果。demo.py 核对 NumPy GRU 和 CPU PyTorch 输出、CUDA 记录损失及短前缀一致性，并更新本机计时。首次实验中 CPU 与 PyTorch CPU 最大输出差约 0.0000013，CPU 与 GPU 记录的单条 MSE 最大差约 0.00063。表中神经网络成绩以 GPU 评估为准。

## 对一段输入做重建

~~~python
from physics import drivers, observations
from demo import reconstruct

data = drivers(194630, 4, "nominal")
a, history, truth = observations(data, 0.25)
estimate = reconstruct(a.T, history.T, 0.25, method="evidence")
print(estimate.shape, ((estimate-truth.T)**2).mean())
~~~

例子生成 4 对记录。输入形状为 [批数,96+缺口长度] 的辅助位移和 [批数,96] 的转动测量历史，缺口长度 1 至 96。返回每个缺口时间点的重建。raw、candidate、evidence 使用跨系统实验的首个训练种子 273。mix50 使用双工况滤波，grid 使用九组频率和两种相关符号。此处传入仿真定义的无量纲测点位置，不能把实际加速度直接代入。重建计算逐步使用观测，批量接口每次调用从历史起点重新计算。

## 重跑全部仿真

本次环境为 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Matplotlib 3.10 和独立的 PyTorch 2.9.0.dev20250909+cu128 环境。以下脚本会覆盖本目录内的对应结果，并在 work 生成约 710 MB 中间数据。不需要网络或外部数据。PyTorch 解释器可替换为本机安装路径。不同版本或设备上的训练结果可能有小幅差异。

~~~powershell
$torchPython = "C:\Users\Laplace\.conda\envs\laplace01\python.exe"
python physics.py
& $torchPython neural.py
python compare.py
python mismatch.py
python transfer_data.py
& $torchPython learn.py
python transfer_score.py
& $torchPython export.py
python verify.py
python demo.py
python chart.py
python example.py
~~~

真实加速度下载与复核见 [real/README.md](real/README.md)。包内保留数据范围、校验值与逐段统计，未附原始测量缓存。

## 训练和比较口径

- [第一轮](protocol.md)原始 GRU 与双输出 GRU 在固定参数系统的独立训练集训练。每位置训练 1,536 对，验证 256 对，两个测试面板各 1,024 对。双输出版本在训练时根据真实符号只监督对应头，推断时用双工况滤波似然或开环投影组合，不把它当作无工况监督的对照。固定参数训练集的 6 个位置独立生成，测试在位置间共享轨迹。
- [模型失配补充](followup.md)重用基础驱动隔离三种因素。工况已知对照 oracle 只知道符号，物理参数可能失配。true_parameters 知道真实连续参数，但不知缺口两种符号中的哪一种。两者的信息条件不同。
- [第二轮](transfer_plan.md)训练和测试均随机化物理参数。24 组训练、6 组验证、12 组独立测试，每组各 64、48、128 对轨迹。same 是单独的标称参数测试。状态估计和似然由固定标称参数计算。网格使用标称值的 0.92、1、1.08 倍组成的 9 种频率组合。因子和符号均等先验，先用共同历史给频率赋权，再用逐步创新更新。
- 两轮网络分别训练。隐藏维度 48，32 维 SiLU 读出，AdamW、初始学习率 0.004、余弦衰减、28 轮、批数 256，按验证集误差选轮次。训练种子为 273、419、991。对重复种子平均平方误差，不集成输出。
- 主仿真区间用基础驱动对进行 2,000 次配对 bootstrap。跨参数测试先平均同一组中的所有轨迹、两种工况和六个测点，再对 12 组系统参数做 5,000 次配对 bootstrap。两种口径均未对多重比较做校正。真实试次仅做描述性统计。
- 若希望仅在新目录重算经典主对照，先运行 physics.py，再运行 compare.py --kf-only。该命令生成不含 GRU 的子表，会覆盖原主对照表。完整重现请使用上列命令。

## 结果索引

| 数据 | 内容 |
|---|---|
| [metrics.csv](results/metrics.csv)、[comparisons.csv](results/comparisons.csv) | 固定参数主试验，保持、反转、末端、加权与最坏风险及区间 |
| [diagnostics.csv](results/diagnostics.csv)、[identities.csv](results/identities.csv) | 工况识别率、模型计算的风险分解、蒙特卡洛残差。shift 的理论列基于错误物理假设，不能作为真值 |
| [cue.csv](results/cue.csv)、[coverage.csv](results/coverage.csv) | 受控信息量及预测区间覆盖 |
| [mismatch.csv](results/mismatch.csv) | 单因素及三组新系统的网格实验 |
| [systems.csv](results/systems.csv)、[transfer.csv](results/transfer.csv) | 神经网络复核的物理参数、随机种子和评分 |
| [transfer_pairs.csv](results/transfer_pairs.csv)、[transfer_by_system.csv](results/transfer_by_system.csv) | 12 组参数的成对比较与分组结果 |
| [实测逐段结果](real/segments.csv) | 4 个测试试次、三个缺口长度 |
| [时刻曲线](results/time.csv)、[校验记录](results/checks.json) | 逐步目标 MSE 和实现审计 |

results/paired_loss.npz 维度为位置、保持或反转、轨迹对。results/transfer_losses.npz 在其前增加参数组维度。各模型误差已经在缺口 96 步内平均。时间统计单位为毫秒。
