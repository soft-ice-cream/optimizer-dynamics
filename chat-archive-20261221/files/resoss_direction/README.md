# 随机振动缺测估计的方向实验

[研究主线审查](研究主线审查.md) · [理论与配对核验](可辨识性与覆盖上界.md) · [预先约定](protocol.md) · [物理对照](physics/README.md)

## 从存档复核

在本目录运行。复核使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3 和 Numba 0.61.0，绘图另需 Matplotlib 和中文字体。压缩包不需要联网，不包含 work 原始模拟缓存。前三项无需 PyTorch。

~~~powershell
python verify.py
python physics/verify.py
python chart.py
python verify.py --torch
~~~

第一项核对冻结清单、真实预测和 95 个前缀、两项能量预算、3,632 条校准检验记录、两种尾均值算法、配对显著性与区间、物理配对和协方差。第二项独立重算物理样例和同一批行号。第四项可选，验证全部方向权重从 PyTorch 到 NumPy 的数值一致性，以及训练时并行实现的预算与部署时逐步递推是否一致。

~~~python
import numpy as np
from starts import reconstruct
with np.load('results/samples.npz') as f:
    out = reconstruct(f['a'], f['h'], f['p'], method='both273', calibrated=True, details=True)
print(out['pred'].shape, (out['start'] < 96).sum())
~~~

reconstruct 是本次的推断入口，输入依次为辅助读数 [B,96+t]、目标历史 [B,96] 与名义位置 [B]，允许 1 ≤ t ≤ 96。start 从 0 计数，96 表示仍未启动。方法名 old 是旧修正，mse273、tail273、angle273、both273 分别为四种损失。默认 calibrated=False 是机制实验统一缩放，只有 main 规则可选 calibrated=True。输出始终相对旧历史参照。示例用于研究复核，不建议把本轮网络直接用于真实结构。

## 计算设置和数据

原工况与偏移工况都采用两模态线性随机振动。频率基准 1.15、1.61 Hz，频率乘子分别在 [0.92,1.08]、[0.83,1.17] 内均匀抽取。原阻尼比为 0.045、0.065，偏移工况乘 1.55。激励相关系数取 [0.65,0.95] 或 [0.35,0.90]，噪声倍率取 [0.8,1.5] 或 [1.1,1.9]。辅助通道为 $z\pm p r$ 加测量噪声，目标为 $r$ 加测量噪声。时长与测点分布详见 [simulate.py](simulate.py)。反相测试仅将偏移分布从缺口开始的整个辅助通道乘以 −1。训练和校准不使用真实动力参数、切换路径、无噪目标或反相样本。

使用旧项目的 history.npy、wide273.npz 和 v273.npz。各个新 GRU 均以 wide273 的 24 维输入、64 维隐藏状态、32 维 SiLU 读出及全部权重初始化。AdamW 学习率从 0.00035 余弦下降至 0.00004，批量 256，10 轮，梯度范数上限 1。冻结的启动网络始终使用旧建议，不受微调影响。训练图上先算累计正能量预算的投影，再算平方范数预算。后者第一次截断后剩余范数预算为零，从而后一投影对前面能量递推的影响仅出现在不再产生非零动作的位置。检验文件对两种实现做了独立数值比较。

全部结果由 [results](results) 目录中的 CSV 和 NPZ 保存。test*.npz 存有相同轨迹的起点、历史损失、位置及不同方法的五列充分统计，依次为 A、B、相对于联合历史参照的 B、无噪目标下的 B、非零修正点数。cal*.npz 只存主启动对应的 A、B。summary.csv 中组别 0、1、2 对应原工况、偏移和额外极性反转，fixed 与 cal 区分统一幅度及两组独立数据校准后的通用幅度。floor 和 wrong 是比例，gain_pct 为百分数，paired.csv 中 pp 是百分点。三组测试轨迹总数为 122,880。

## 校准检验

[校准单步公式](calibrate.py)沿用上一轮。令 $U$ 表示实际非零更新。对每个冻结方向及每个已见工况，检验 $P(\Delta>0\mid U)\le0.05$，并检验 $E[(\Delta-0.02)_+]\le0.0008P(U)$。第二项足以使最差 1% 已更新缺口的平均增量不超过 0.10。频率采用精确二项左尾。已知噪声模型下，目标逐时为条件零均值高斯，方差不超过 $1+(0.12\times1.9)^2$。预算限制 $\|d\|/\sqrt H\le0.5$ 和 $\sum(2b_td_t+d_t^2)_+/H\le0.4$ 给出 $\Delta_\gamma\le\gamma(0.4+\|y\|/\sqrt H)$。利用 $(s-K)_+\le(s^2-K^2)_+/(2K)$，取 $K=4.2$，可得 $E[(\Delta_\gamma-4.6\gamma)_+]\le r_\gamma\approx1.0081\times10^{-5}\gamma$。该余项为未条件化的尾部积分。

取 $L=(4.6\gamma-0.02)_+$，$W=\min((\Delta_\gamma-0.02)_+,L)+r_\gamma-0.0008U$，$M=\max(0.0008,L+r_\gamma)$。若尾部充分条件不成立，则 $E W\ge0$，非负乘积 $\prod_i(1-0.95W_i/M)$ 在独立同分布轨迹下期望不超过 1。按[有界均值检验](https://arxiv.org/abs/2010.09686)构造检验，要求乘积对数至少为 $\log80$，同时二项概率不超过 0.0125。对两组各两项作并集控制，按 [Learn then Test](https://arxiv.org/abs/2110.01052) 的固定顺序思路，从 0.001 每次增加 0.001，在首次失败处停止。单次事先冻结方向的联合校准置信水平至少为 95%，依赖仿真假设和独立完整记录。该水平不同时覆盖全部方向，不能对照表中选优再沿用，不能推到特定测点、新参照、未见反相或真实现场。

## 从旧权重重建

请在副本中执行，重跑会重写相应结果。训练使用 [runtime.json](results/runtime.json) 中的 CUDA 环境，其余程序使用 CPU 环境。使用装有 PyTorch 的解释器运行 train_direction.py，脚本自动优先 CUDA。硬件与随机数实现可能改变重训结果。旧权重与本次实验结果均已保留。继承的 policy、vpolicy、score、calibrate 仅复用其中的函数，本轮命令以此处为准。

~~~powershell
python make_data.py
python starts.py
python history_control.py
python train_direction.py
python freeze.py
python evaluate.py cal
python evaluate.py test
python report.py
python physics/compare.py
python pair_bound.py
python chart.py
python verify.py --make
python physics/verify.py
~~~

方向训练只用 learn 的已启动记录，dev 选轮次。评估的逐轨迹建议使用 NumPy 批推断以匹配上轮上线实现。重训时应沿用事先固定的评估指标，并把与本次存档不一致的结果按新实验报告。
