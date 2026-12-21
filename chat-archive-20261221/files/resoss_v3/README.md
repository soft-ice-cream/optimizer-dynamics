# ResOSS 3.0 研究原型

先读[实验报告](实验报告.md)，再看[理论说明](theory/相干度与离散化.md)和[真实数据筛查](real/README.md)。所有结果都已生成。直接核对结果只需 NumPy 与 Numba，不需要真实音频、PyTorch 或 GPU。

## 快速核验与使用

保持解压后的三个目录并列。进入 resoss_v3 后运行下列命令。第一条用打包的逐记录预测复算表格，与若干条独立生成的预测比对。第二条对比完整矩阵递推、独立粒子滤波回放和遮挡尾部无泄漏。第一次调用 Numba 需要编译。

~~~powershell
python verify.py
python check_filters.py
~~~

示例中每行输入包含 512 个双频历史样点，后面只含可见支与观测噪声。h 指定末端位置，超出部分不访问。缺失二倍频时 band=2，反向为 1。结果是缺口最后一个时刻的复相量。信号按双分量各单位幅度、前缀 0 dB 构建。输入若为真实音频，需要重新估计尺度、信噪比与频率范围。

~~~python
from data import generate
from predict import predict

d = generate("diffusion", 2, "test", offset=90000)
x, h = d["x"][:12], d["h"][:12]
estimate = predict(x, h, band=2, seed=161)
reference = predict(x, h, band=2, method="bank")
print(estimate[:3], reference[:3])
~~~

训练种子可选 161、271、389、491、593。上例只使用第一组权重，表中网络指标是五组平方损失的平均。CPU 前端只遍历每个候选一次，保留分段对数似然快照。[导出脚本](export.py)将权重转换为 NumPy 格式。[推理脚本](predict.py)逐记录输出单 EKF、EKF 组或风险校准后的完整神经网络预测。用于复核的轻量版本不依赖 2.0 文件，完整训练复现需要其模型和读出代码。

## 完整重跑

本机 CPU 环境为 Python 3.13.5、NumPy 2.1.3、Numba 0.61.0 和 Matplotlib 3.10。原模型复算所用 PyTorch 2.9.0.dev20250909+cu128 与 CUDA 环境另列，原模型半角读出依赖设备随机流。只有 CPU 时可更换为已安装 PyTorch 的解释器，原训练随机数据可能变化。用兼容中文的系统字体绘图。运行会重新生成本目录的 work 中间文件和 results 结果，原 2.0 权重不参与更新。

~~~powershell
$torchPython = "C:\Users\Laplace\.conda\envs\laplace01\python.exe"
python data.py
python track.py
python particle.py
& $torchPython v2.py
python experts.py
& $torchPython gate.py
& $torchPython ablation.py
& $torchPython export.py
python summarize.py
python predict.py
python check_filters.py
python theory/check_phase.py
python chart.py
python verify.py
~~~

[真实音频重跑](real/README.md)采用不同协议，需要另外取得公开数据前缀。压缩包没有原始音频或 work 缓存。只需重绘图形时，直接运行 chart.py 即可，它读取已有 CSV 与 JSON。

## 合成实验设置

- [数据生成](data.py)固定每个方向、场景和批次的随机种子。验证每方向每场景 192 条，训练、首批测试、独立复核、强噪声各 1,152 条，按三种时长和两种关联状态等分。训练、复核、强噪声在首批测试种子上分别偏移 17,000、36,000、51,000。初始频率或确定性调频中心在 0.04–0.10 周/点取样。高斯白噪声标准差 1，两个直接相位扰动的标准差为 0.04 和 0.08 弧度。独立组仍共享载波，独立性只指直接相位增量。
- 稳频、线性漂移 ±0.005 周/点每 512 步、正弦调频幅值 0.003 周/点及周期 180–380 步、频率布朗扩散步标准差 0.00015 周/点、边界前 60–160 步跳变 ±0.006 周/点、幅度 0.75 扫频干扰穿过基频、频率扩散叠加边界前 48–128 步锁相状态反转。切换组按缺口处状态划分。不可见失锁对照只在缺口本应保持锁定时有意义。强噪声批次信噪比 −3 dB，直接相位标准差增至 0.05 和 0.10，适用场景中的频漂标准差增至 0.000225，估计器假设不变。
- [跟踪器](track.py)以前 128 点的 4,096 点补零频谱谐波功率和估计初始频率与两相位。起始协方差对角为 0.10、0.18、0.0001，后续从第 129 点开始，不重复利用初始段。单路参数在 4 个扩散标准差 0、0.00005、0.00015、0.0004 周/点与 3 个直接相位相关系数 0、0.6、1 的笛卡尔积上选择。组内 12 路等先验，似然温度在 1、2、4、8、16、32 中验证。反向 EKF 组取 2，正向取 1。频率诊断只用前缀证据。单路 EKF、UKF、GM 的两方向均选中 0.00015 与 0.6。
- [粒子滤波](particle.py)用相同初始化，按精确协方差传播，ESS 小于粒子数一半时系统重采样。每个方向以每场景前 48 条平衡验证记录选参数。主测试 256 粒子，另取每场景前 192 条同记录增加至 1,024 粒子。验证选中正向 0.00015、反向 0.0004，相关均为 0.6。与高斯跟踪器所用的验证样本数不同。
- [旧版复算](v2.py)沿用原训练读出和 0.05 风险档，扫频阈值 1.5545861721038818。半角版按旧训练随机流重新拟合读出和分档标量。真载波仅作诊断。该读出与稳频载波数值等价的自检已通过。
- [专家特征](experts.py)基于同一批候选的相量，用四路独立相位假设模型组的输出方向作为公共参考。26 维基础特征包含 12 个候选的实部与虚部、参照幅度和时长。完整输入再加全程、末端 96 点、缺口三组似然权重和 12 个 log(1+相对相位方差)，合计 74 维。原型用于训练的三次递推和导出后的单次递推数值相符。神经门由一个 SiLU 隐层和 13 路 softmax 组成。五个种子共用训练记录，改变初始化和样本顺序。AdamW 训练 32 轮，按验证 MSE 选轮数和校准比例。见[实现](gate.py)、[追加判据](extension.md)和[事后消融](ablation.py)。
- [统计脚本](summarize.py)在每个方向内按场景、时距和关联状态分层。对同记录两种损失 $A_i,B_i$，用 $r=\bar A/\bar B$ 和残差 $(A_i-rB_i)/\bar B$，各层样本方差乘以该层样本数后求和，再除以总样本数平方，得到比值方差的 Delta 法估计。降幅为 $100(1-r)$。报告双侧 95% 正态近似区间。区间只刻画给定训练结果的记录抽样不确定性，未计训练随机性、模型选择和多重比较。NSynth 用乐器配对 bootstrap，详情见其单独报告。

## 文件与口径

| 路径 | 说明 |
|---|---|
| [metrics.csv](results/metrics.csv) | 各场景、遮挡长度、关联状态与不可见失锁的 MSE，test、fresh、stress 分别为首批、独立复核、强噪声 |
| [paired.csv](results/paired.csv) | 方法相对 reference 的误差比、95% 上端、相对降幅及区间，正降幅表示改善 |
| [seeds.csv](results/seeds.csv) | 各训练种子的平均损失 |
| [frequency.csv](results/frequency.csv) | 历史末点频率 MAE 和 RMSE，单位周/点 |
| [pf_subset.csv](results/pf_subset.csv) | 1,024 粒子子集上的配对比较 |
| [跟踪器校验](results/check_filters.json) | 三类更新各 30 项独立矩阵校验、粒子回放、尾部不变性 |
| results/paired_方向_批次.npz | 每条记录的目标、时距、场景编号、锁相标记和复预测，二维预测按列存放五个种子。broken 只对 linked 为真者使用 |
| results/gate_*.pt、cpu_*.npz | 各种神经门权重，以及主门无需 PyTorch 的部署格式 |

safe_ 前缀表示做了验证风险校准，不保证所有分组都通过。likelihood 指 EKF 组，augmented 使用全部输入，small、wide 只看候选、参照幅度和时长，global 加入全程似然，evidence 加入全程和分段似然，variance 仅在基础特征上加入相对相位方差。首批中的 exp 和 bygap 只变化 GM 组输出的幅度。
