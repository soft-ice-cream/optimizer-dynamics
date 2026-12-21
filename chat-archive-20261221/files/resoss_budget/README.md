# 共振随机平均与两层梯度实验

先看[本轮结论](本轮结论.md)。前序目录 resoss_rederive 应与本目录并列。压缩包保留了这种布局。所有新输出写在本目录及 results 中，未改写早期归档。以下命令从本目录执行。若要保留现有实验记录，先在解压副本里重跑。计时、按秒训练的模型和配对结果会随机器及负载变化。

## 阅读路线

- [上一轮后发现的方差瓶颈](下一步判断.md)及 [decompose.py](decompose.py)。
- [历史与未来的强耦合证明](theory/快慢系统的强耦合.md)和[整数预算与学习误差](theory/学习误差与样本分配.md)。
- [何时值得校正偏差](theory/何时值得校正偏差.md)及[偏差核验](results/bias.csv)是根据小训练结果追加的理论和事后诊断。
- [相关工作与比较边界](theory/相关工作与比较边界.md)，[主计划](plan.md)，[固定参数验证安排](protocol.md)，[追加训练安排](train_plan.md)。
- [配对和轨道实现](levels.py)与[7,044 参数网络](network.py)。模型参数使用旧 GRU 文件，激活和前反向均用 NumPy，输入特征沿用原始单精度转换。只计算原网络实际读取的历史和时长分支。梯度是四个查询取平均的未截幅平方误差梯度。

## 核对已有输出

测试环境为 Windows、Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3，绘图用 Matplotlib 3.10.0 及中文字体。单线程 CPU。可在 PowerShell 逐行运行。

~~~powershell
python -B theory/check_allocation.py
python -B theory/check_whitening.py
python -B -c "import check; check.test()"
python -B audit.py
~~~

audit.py 读取已存的批梯度、分配表、训练模型和测试种子，用平方损失三矩展开重新打分。它不依靠从头训练的时钟复现。已有数据中的检查见 [audit.json](results/audit.json) 与 [checks.json](results/checks.json)。

## 从头复算

~~~powershell
python -B make_states.py
python -B check.py
python -B experiment.py
python -B repeat.py
python -B train_small.py
python -B bias.py
python -B followup.py
python -B audit.py
python -B plot.py
~~~

各阶段应串行执行，计时期间尽量减少其他负载。experiment.py 先计时并确定样本数和系数，再在独立样本上计算方差。repeat.py 运行新的实际批梯度。train_small.py 是按秒数训练的独立小验证，更新序列使用新随机流，每个方法均从相同初始化重新开始。控制量的生成、网络正反向与参数更新都计入预算，测试、归档和一次校准另计。若把梯度估计器放入别的优化器，要核查目标函数和参数顺序是否一致。

## 输出字典

- [计时](results/times.csv)、[校准块](results/pilot.csv)、[固定分配](results/plan.csv)。nlow 为额外廉价样本数，npair 为配对样本数，单层时则为单层样本数。weight 为 single、unit 或 fit。fit 的系数仅用校准数据。
- [独立方差评估](results/evaluation.csv)及 eval_old、eval_init、eval_mid、eval_late 分块表。h、l、k 是高低保真方差迹和交叉协方差迹，delta 为系数 1 时的配对差方差迹。ratio 为相对单层 step 的估计梯度均方误差，越小越好。drop 为 step 减当前方法。init、mid、late 是另一次普通训练的三个参数点，和主网络 old 不在同一条训练轨迹。
- [重复估计](results/repeat.csv)、[逐批时间](results/repeat_times.csv)和[对不同基准的比值](results/ratios.csv)。重复估计比较的是样本方差迹乘时间中位数，区间为对整组重复抽样的描述性配对 bootstrap，固定时间中位数。repeat0/1.npz 保留每个估计器全部 40 个梯度向量。
- [收敛诊断](results/scaling.csv)和[小扰动拟合](results/slopes.csv)。nonlinear 为 1 表示有耦合，0 表示无耦合。统一用 32 子步真值。梯度对数首项不一定足以在这些扰动下被识别。
- [完整训练汇总](results/training.csv)、[逐种子测试](results/train_mse.csv)、[每步耗时](results/train_cost.csv)。wall 为 3 秒以内最后完成的更新，fix 为第 40 步。diff_to_avg 为该行 MSE 减两层共振平均 MSE，正值有利于共振平均。压力测试是标准训练后迁移。每个 learner 文件保留一组模型参数，便于独立重放。
