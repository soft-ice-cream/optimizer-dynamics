# 辅助测点更新的风险与校准

从[中文实验报告](实验报告.md)开始。主结果见[同参照对照](results/tradeoff.csv)、[逐位置结果](results/anchor.csv)和[对照图](对照结果.png)。本目录可独立使用。包含冻结的两组 GRU 权重和逐轨迹模拟评分，实测数据仅附逐窗指标、来源、字节范围与哈希。

## 直接复核

以下命令均在本目录执行。验证环境为 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0、Matplotlib 3.10.0、threadpoolctl 3.5.0。重画需要中文字体。首次运行 Numba 会编译。

~~~powershell
python verify.py
python real/verify.py
python chart.py
~~~

首项交叉检查保存的样例、独立矩阵 Kalman 滤波结果、截短输入时的因果性、模拟评分、校准秩和分组。第二项从逐段结果离线复算实测统计，原始实测复现步骤见[实测目录](real/README.md)。

## 运行最新的逐步保护

~~~python
import csv
import numpy as np
from anchor import reconstruct
with open("results/anchor.csv", encoding="utf8") as stream:
    row = next(r for r in csv.DictReader(stream)
               if r["method"]=="point_history" and r["group"]=="all")
with np.load("results/case_continuous_4.npz") as sample:
    # λ = 0.5。只读取 96 步共同历史和随后 20 步的辅助观测。
    out = reconstruct(sample["aux"][:,:116], sample["pre"], 0.5,
                      method="point_history", scale=float(row["scale"]))
print(out.shape)   # (4, 20)
~~~

输入为二维批量数组，同批名义测点位置相同。辅助通道为 [B, 96+t]，目标历史为 [B, 96]，返回 [B, t]，1 ≤ t ≤ 96。只适用报告中的观测模型、单位与采样率。函数对尾部补零并只返回已经观察到的前缀，每次重算历史，未做有状态流式加速。默认 scale 为 1，运行已校准策略时显式读取表中的系数。模型在筛选假设时不读取缺口目标、真实动力学参数、换侧标记和真实切换时刻。不要将本模拟系数直接用于现场。

## 从生成数据开始复现

以下命令重写对应的结果文件。模拟和权重推断不需要外部服务。权重从上一轮 resoss_reliability 的部署种子 273 复制，本实验不训练网络。三个模拟入口分别对应初始 144 条路径、扩充后的 288 条路径、历史开环作为参照的 288 条路径。

~~~powershell
python trials.py
python calibrate.py
python replicate.py
python summary.py
python stability.py
python diagnose.py
python anchor.py
python tradeoff.py
python verify.py
python real/verify.py
python chart.py
~~~

| 阶段 | 入口 | 主要结果 |
|---|---|---|
| 144 路模型与失配压力测试 | [试验](trials.py)、[基础更新](update.py) | [总体结果](results/summary.csv)、[分组结果](results/subgroups.csv) |
| 增加换侧路径、秩校准 | [校准](calibrate.py)、[复核](replicate.py) | [首次](results/calibration.csv)、[复核区间](results/replication_ci.csv) |
| 重复校准、网络投影 | [保护](protected.py)、[重复抽样](stability.py)、[诊断](diagnose.py) | [逐次结果](results/stability.csv)、[事后分组](results/diagnostics.csv) |
| 改用历史辨识开环 | [主实验和推断](anchor.py)、[补充尾部分析](tradeoff.py) | [新试验](results/anchor.csv)、[配对区间](results/anchor_pairs.csv) |

初始表中 fail 是每条轨迹是否曾有累积条件风险超限，worse 是不设 0.02 容差的整段实际变差，rarely 是实际 MSE 正超额的均值。后续表中 gain 为百分数，harm、fail、either 等比例为 0 到 1 之间的小数。anchor.npz 中各策略数组的七列依次为 MSE、相对标称开环的实际超限、条件超限、联合超限、相对多模型历史开环的实际超限、条件超限、联合超限。

运行 python package.py 会在上级目录生成压缩包，并在临时解压目录做离线复核。包内不含现场原始数据缓存和编译缓存。
