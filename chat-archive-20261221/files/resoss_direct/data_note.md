# 配对数据与冻结对照

[生成脚本](generate.py)用当前目录中的 [随机振动生成器](simulate.py) 和 [冻结模型推断](predict.py)，仅需 CPU。工况索引 0 和 1 分别表示原工况与偏移工况。开发集供模型选择，校准集和测试集用新的随机流。冻结对照和待评估方法都按相同行号使用同一条轨迹。训练数据由 [gate_data.py](gate_data.py) 另外生成。

| 用途 | 每个工况的轨迹数 | 原工况种子 | 偏移工况种子 | 切分方式 |
|---|---:|---|---|---|
| 开发 | 4,800 | 205085 | 205086 | 各一次整批抽样 |
| 测试 | 12,000 | 205083 | 205084 | 各一次整批抽样 |
| 校准 | 65,536 | [205081, j] | [205082, j] | NumPy SeedSequence，j 从 0 至 31，每块 2,048 条 |

各份 work 文件包含 float64 数组 a、pre、pos、y。通道 a 是全部 192 点的辅助观测，pre 是 96 点目标历史，pos 是名义测点系数，y 是遮挡的 96 点带噪目标读数。完整目标只用于离线训练或评分。缺口内微调、选择触发或传播状态时均不能读取 y。仅测试集另存 truth0 与 truth1，其字段 clean、mirror、cut 和 par 供最后诊断。开发和校准不保存真值。文件通过临时文件原子替换。相同种子若改变整批抽样大小，会改变随机数排列。

**冻结对照**沿用历史岭回归与 wide273。第一个使 GRU 原始建议绝对值严格大于 0.60 的时刻起允许更新，之前不改写预测，随后沿用累计能量限制。令 $b$ 为历史估计，$u$ 为触发和限幅之后、全局缩放之前的方向。controls 内 dev0、dev1、test0、test1、cal0、cal1 均用数组 v 保存逐轨迹五列

$$
A=\overline{u^2},\quad B=\overline{u(y-b)},\quad L_0=\overline{(y-b)^2},\quad f=\overline{\mathbf 1_{u\ne0}},\quad \lambda=\mathrm{pos}.
$$

其中横线表示对 96 个缺口采样点的平均。固定旧策略取 $\gamma=0.207$。该策略整段损失为 $L_0+\gamma^2A-2\gamma B$。若重新校准，需单独注明新系数。冻结模型与上一轮的权重哈希一致。使用 controls/previous_examples.npz 留存的两组各 10 条前代样例复算，全部点的限幅方向最大绝对差为零，最终预测的最大绝对差约为 $4.44\times10^{-16}$。截短缺口观察到第 1、8、23、50、90 点重算，方向的最大绝对差约为 $2.39\times10^{-7}$，符合单精度 GRU 的计算差异。

## 复现

仅执行最后一行即可离线核查权重、旧样例的预测与前缀、各分割的统计量形状、限幅及 Cauchy–Schwarz 不等式。其余两行分别重建原始记录和冻结对照统计。也可执行 python generate.py 一次生成两者，现有同名文件会被覆盖。

~~~powershell
python generate.py --stage data
python generate.py --stage control
python generate.py --stage verify
~~~
