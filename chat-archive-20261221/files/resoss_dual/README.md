# 双测点下的随机振动因果重建

[实验报告](实验报告.md) · [预先约定](protocol.md) · [选型流程](selection.md) · [数据与切分](data_note.md) · [理想参照](ideal/README.md) · [工况辨识](probe/README.md)

本目录可离线复核。原始波形和中间缓存位于 work，未收入压缩包。包中有推断权重、示例、校准和测试的逐轨迹充分统计量。原工况与参数偏移工况均已参与训练、开发和校准，极性反转仅作压力测试。请勿将权重直接用于真实结构的安全决策。

## 直接复核

在包含本文件的目录运行。前三项无需 PyTorch。

~~~powershell
python verify.py
python ideal/verify.py
python probe/verify.py
python verify.py --torch
~~~

第一项检查冻结文件、15 种方法的归档样例、主方法的全部 95 个非完整前缀、12,868 行校准检验记录、配对统计与重抽样区间、能量及精确尾均值。第二项针对固定节点和理想物理参照。第三项使用已存的逐条秩核对 AUC 和配对差。第四项可选，比较 10 个新 GRU 的 PyTorch 与 NumPy 实现。

~~~python
import numpy as np
from model import estimate
with np.load('results/sample.npz') as f:
    out = estimate(f['a'], f['pre'], f['pos'], f['w'], method='two273', details=True)
print(out['pred'].shape, (out['start'] < 96).sum())
~~~

[estimate](model.py) 按可见前缀重新计算。B 为批量大小，1 ≤ t ≤ 96 为已经到达的缺口点数。a 为 B×(96+t)，pre 为 B×96 的目标历史，pos 是标量或长度 B 的名义参与系数。额外输入只含缺口已到达的 B×t 个采样。尚未启动的输出等于历史估计。用完整缺口运行时，每个输出也只依赖当时已到达的输入。

| method | a 的缺口部分 | extra | 用途 |
|---|---|---|---|
| two273 | 原辅助 | w | 主方法 |
| one273 | 原辅助 | 省略 | 单测点 |
| repeat273 | 原辅助 | dup | 同位重测 |
| second273 | w | 省略 | 只替换缺口读数，a 的前 96 点仍是原辅助历史 |
| difference | 原辅助 | w | 直接几何差分，再启动、限幅和校准 |

details=True 返回 pred、base、start、raw 和 direction。start 从 0 计，96 表示没有执行启动。raw 是限幅前网络建议或差分建议，direction 是已应用启动、内部增益和预算的修正。最终 pred = base + γ × direction。外部幅度见 [scales.json](results/scales.json)。不要给估计器传入样例中的 y，也不要将 w 与 dup 同时输入。

## 结果文件

- [summary.csv](results/summary.csv) 中 domain 为 0、1、2，依次表示原工况、偏移工况、偏移且反相。effective、material 和 wrong 为比例，gain_pct 为百分数。cvar 是有符号的最差 1% 平均损失增量，边界记录按剩余概率质量计入。未更新时条件量无定义。
- [paired.csv](results/paired.csv) 给出主方法减去对照的差异。mse_diff 为负表示主方法误差更低，pp 表示百分点。[intervals.csv](results/intervals.csv) 是固定策略的整轨迹重抽样区间。接近全成功时以 summary 中的精确二项区间评估比例不确定性。
- [position.csv](results/position.csv) 和 [regime.csv](results/regime.csv) 给出分组诊断。[matched.csv](results/matched.csv) 是固定幅度、统一启动规则的补充对照。统一启动取自旧辅助通道，因此该表的 common 结果即便对 second 也使用了原通道的启动信息。
- results/cal0.npz、cal1.npz 为各方法校准用的 A 和 B。test0.npz 至 test2.npz 的方法矩阵五列为 A、B、启动时刻、无噪目标计算的 B、实际修正点数。其中 A = mean(d²)，B = mean(d × (y−b))，损失增量为 γ(γA−2B)。common_ 前缀表示统一启动与内部增益。legacy 原样保留上一轮的参照和幅度，其他方法用 pooled。
- [开发集](results/development.csv)、[冻结参数](results/frozen.json)、[逐步校准](results/steps.csv)、[运行环境](results/runtime.json) 记录选型过程。校验清单用于发现文件变化，不能替代独立复现实验。

## 在副本中重建

离线复核环境使用 NumPy 2.1.3、SciPy 1.15.3 和 Numba 0.61.0。绘图另需 Matplotlib 和中文字体。训练使用 NVIDIA RTX 5060 Laptop GPU、PyTorch 2.9.0.dev20250909+cu128。训练脚本自动选择 CUDA 或 CPU。复核及统计可使用另一套 CPU 环境。数值库、设备或版本变化可能导致训练结果略有差异。

以下命令会覆盖副本中的同名结果。请保留包内既有的初始化权重、历史模型与旧门控权重。按顺序执行，work 约占 6.4 GB。只想用现有权重重新评分时可跳过训练。仅检查存档时无需执行本节。

~~~powershell
python make_data.py
python train.py
python cache.py
python choose.py
python evaluate.py all
python score.py
python chart.py
python verify.py --make
python verify.py --torch
python ideal/node.py freeze
python ideal/node.py cal
python ideal/node.py test
python ideal/verify.py
python probe/probe.py train
python probe/probe.py test
python probe/verify.py
~~~

[package.py](package.py) 在上一级生成压缩包，再解压到临时目录，运行三项离线复核并执行上面的推断示例。
