# 六个初始化的复现与审计

[中文初稿](随机重排与参数平均_联合研究初稿.md) · [分析前计划](confirm_plan.md) · [理论核查](confirm_theory.md)

## 如何只复核现有结果

从项目根目录运行。CPU 环境需要 NumPy、SciPy、pandas、Matplotlib。以下命令只重算结果表与图。训练模型和验证预测不变。

```powershell
python -B -W error resoss_drift/confirm_theory.py
python -B -W error resoss_drift/confirm_report.py
python -B -W error resoss_drift/confirm_audit.py
python -B -W error resoss_drift/confirm_compare.py
python -B -W error resoss_drift/confirm_figure.py
```

[统计脚本](confirm_report.py)使用双精度 logsumexp 计算交叉熵的分量。[独立脚本](confirm_audit.py)不读取主结果表，用直接概率平均及中心化指数差分复核。脚本重建抽样索引、核对配置与源码的关键操作，并读取已保存检查点的张量大小与字节。它不能单凭预测还原每一次 GPU 调用。[交叉核查](confirm_compare.py)比对两个版本的结果并汇总事后控制。[绘图脚本](confirm_figure.py)从 CSV 读取点估计和区间。

## 如何复现实验

```powershell
$gpu = 'C:\Users\Laplace\.conda\envs\laplace01\python.exe'
& $gpu -B -u resoss_drift/confirm.py
& $gpu -B -u resoss_drift/confirm_frozen_control.py
```

[训练脚本](confirm.py)使用原本地 CIFAR-10 数据目录、[原训练与验证划分](out/cifar_ids.npz)、[网络结构](pilot.py)和[配对排列生成器](pool_resnet.py)。可用 `CIFAR_HOME` 指向 `cifar-10-batches-py` 的父目录。脚本按配置恢复已落盘的分支。若需从头重训，使用没有 `resoss_drift/out/confirm` 子目录的独立工作副本，保留 `cifar_ids.npz`。完成后再运行上面的 CPU 命令。运行中断后复用同一工作副本可续跑。未强制 GPU 逐位确定性，重新训练可能产生数值变化。

- 使用 RTX 5060 Laptop GPU，PyTorch 2.9.0.dev20250909+cu128。关闭 TF32。相对早期试验，本次额外使用双精度参数主副本累加位移，前向、反向和速度仍为单精度。预更新位置求和与窗口平均为双精度。网络评估前转回单精度。
- 训练前用独立的未捕获手写参考步骤复核速度，最大坐标误差低于 $10^{-9}$。逐步检查双精度主位置、前向权重、30 步更新前位置和以及速度清零。见[配置与核验记录](out/confirm/config.json)。
- 主实验共 144 条平均窗口路径、18 条历史路径以及六个八轮前缀。主运行计时约 750 秒，不含加载与建图。冻结响应追加核查约 175 秒。所有预测均为固定验证集，不使用测试标签。主配置的原始快照位于 `out/confirm/protocol.md`，与[前置计划](confirm_plan.md)逐字节比对。
- 每个 `out/confirm/1002` 至 `1007` 子目录内的 `root.pt` 包含第 8 轮参数与速度。A 每次恢复后清零速度。`history0.pt` 至 `history2.pt` 为第 32 轮状态，B 恢复参数和速度。`A0.npz` 至 `A3.npz` 的 `logp` 维度依次为三种抽样、两个窗口、2000 个样本、10 类。`B0.npz` 至 `B3.npz` 为三条历史、五个读出、2000 个样本、10 类。前两种读出为 U 与 Kay，其余为窗口第 1–4、7–10、13–16 轮的四轮均匀参数平均。编号相同的 B 文件表示三个历史共用同一未来顺序。

## 统计口径

按起点和配置，先在每条路径上形成单一网络，再对输出的真实类别概率作路径平均。B 的三个历史在每列使用共同的未来随机数，不能独立重抽 12 条路径。对任意分量 $T$，令 $T_{(-j)}$ 为同步删去一个未来顺序后重新计算的分量。给定 $P=4$，

$$
T_{\rm jack}=PT-(P-1)P^{-1}\sum_j T_{(-j)} .
$$

两个窗口先分别修正再作比值。此项只作敏感性核查。B 的额外二次对照使用全类别概率向量 $X_{hj}$，令 $D_{hj}=X_{hj}-\overline X_{\cdot j}$。组内平方距离用各历史的样本方差迹再平均。组间平方距离用 $D_{hj}$ 在不同未来列的交叉内积，

$$
\frac{1}{H P(P-1)}\sum_{h=1}^H\sum_{j\ne k}\langle D_{hj},D_{hk}\rangle .
$$

对每个样本取此值，再跨样本平均。不同列相互独立，故条件于给定的三个历史，此式无偏估计它们的平均概率向量之间的均方离差。该对照不是交叉熵的无偏估计。种子层面的双侧区间使用 $t_{0.975,5}$，在预设方向上验证时用 $t_{0.95,5}$ 的单侧界。比值取对数后汇总再指数化，$J$ 和绝对差直接在原尺度汇总。符号检验为预设方向的单侧精确二项检验。

[事后冻结响应对照](confirm_frozen_control.py)从同一 A 检查点出发，复用相同批次顺序，求冻结梯度对窗口输出的线性响应。反向传播得到批梯度后，用自动微分的前向雅可比向量积将方向映射到真类对数概率，并用反向梯度点积交叉核对一批样本。不再训练或选择新步长。每个种子的 `frozen_control.npz` 保存梯度响应导数。分析代码比较路径中心化后的响应能量与方向。`scale_U`、`scale_W` 为实际与冻结二阶项的比值，`cos_U`、`cos_W` 为中心化响应向量的余弦相似度均值。

[逐种子结果](out/confirm/seeds.csv) · [统计汇总](out/confirm/summary.csv) · [全部配置](out/confirm/details.csv) · [独立审计](out/confirm_audit.csv) · [事后冻结对照](out/confirm/frozen_summary.csv)
