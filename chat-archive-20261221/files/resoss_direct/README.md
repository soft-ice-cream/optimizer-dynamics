# 双约束决策网络

先读[实验报告](实验报告.md)、[推导](方法与推导.md)与[实测结果](real/README.md)。第二轮主模型为 [vpolicy.py](vpolicy.py) 的 update，第一轮是 [policy.py](policy.py) 的 reconstruct。两者都可以只用 NumPy、SciPy 和打包权重推断。不需要联网。

## 离线复核

在本目录运行以下命令。默认环境为 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0、threadpoolctl 3.5.0。绘图使用 Matplotlib 和中文字体，图已保存。生成和训练用的 work 目录不在压缩包内。以下检查不依赖该目录。

~~~powershell
python generate.py --stage verify
python verify.py
python verify_inference.py
python verify_vpolicy.py
python real/verify.py
~~~

verify.py 逐步重算两轮独立校准，在逐轨迹统计上核对 MSE、成功和错误次数、精确尾均值及配对差值，还核对主方法与常幅对照的一致性。verify_inference.py 和 verify_vpolicy.py 用保留的开发小样本检查动作损失、能量限制和前缀因果性。第二轮加 --all 可检查全部方法，两个脚本各加 --torch 可检查 CPU PyTorch 与 NumPy 导出的对应。

~~~python
import numpy as np
from vpolicy import update
with np.load('controls/inference.npz') as f:
    out = update(f['a'], f['pre'], f['pos'], details=True)
used = (out['start'] < 96) & (out['scale'] > 0)
print(out['prediction'].shape, used.sum(), out['gain'][used][:5])
~~~

a 为批量辅助通道 [B,96+t]，pre 是 [B,96] 的目标历史，pos 是 [B] 名义测点系数，允许 1 ≤ t ≤ 96。prediction 和 baseline 只返回已观察到相应辅助样本的长度。start 从 0 计数，96 表示未启动，scale 为实际预算后系数。未启动时 gain 是未执行的候选，分析时按上述 used 过滤。参考实现按传入前缀重算，无增量状态缓存。跨 BLAS 实现的浮点边界可能影响极少量硬决策。输入的尺度和采样假设见[说明](方法与推导.md)，新工程数据不能直接套用仿真的风险上界。

## 从已有轨迹统计重画图和重算区间

~~~powershell
python score.py
python veval.py score
python diagnose.py
python chart.py
~~~

两轮结果分别用不带前缀和带 v 前缀的文件名保存在 results。frozen.json 和 calibrated.json 为部署选择。cal0/1.npz 对每个方法保存两列 A、B。test0/1.npz 的同名数组依次为 A、B、起点、相对幅度、无噪 B、修正点数、校准后错误点数和校准前错误点数。另存公共参照误差、位置与隐藏条件供分组诊断。第二轮额外保存 k_ 开头的预算前增益。未校准时以该方法的 cap 为系数。legacy 的 cal 行保留上一轮系数，raw 行是未乘该系数的方向。summary.csv 中 gain_pct 是百分数，其他比率用 0 到 1 的数值，paired.csv 的 pp 表示百分点。重抽样只针对整条记录。

## 从冻结的历史参照和 GRU 重训两轮决策网络

在副本中重跑。下列命令会更新同名权重、锁定文件及表。运行从原项目冻结的 history.npy 和 wide273.npz 起步。两者哈希由 generate.py 核验。全部 work 缓存约需 2.4 GB。训练使用 Python 3.13.7、NumPy 2.3.4 及 PyTorch 2.9.0.dev20250909+cu128，在 RTX 5060 上完成。torch 可回退到 CPU，不保证随机序列和 GPU 相同。示例假定 python 可用上述 CPU 工具，训练命令需换用装有 PyTorch 的解释器。

~~~powershell
python gate_data.py
python generate.py
python cache.py
python offline.py
python train.py
python train.py --split
python choose.py
python collect.py cal
python calibrate.py
python collect.py test
python score.py
python fresh.py
python voffline.py
python vtrain.py
python vchoose.py
python veval.py cal
python veval.py test
python diagnose.py
python chart.py
~~~

[第一轮数据说明](data_note.md)与[第二轮生成器](fresh.py)记录了两轮的种子和抽样分块。硬件、库版本和训练随机性可能改变选择和结果。verify.py 中常幅相同的断言用于检查本次存档的特定现象，重训出不同策略时该现象不一定成立。实测分支独立，使用原工程已提取的误差矩阵，不含原始实测波形。
