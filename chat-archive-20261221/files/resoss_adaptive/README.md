# 随机平均与模拟推断实验

先读[本轮结论](本轮结论.md)和[长期记录](../研究主线与长期记录.md)。近期的完整试验包括[隐角密度网络](非高斯响应与神经密度选择.md)、[内共振与神经计算分配](旋回坐标与角网格计算分配.md)、[谐波核](共振谐波核与推断精度.md)、[节点选择](相位选点与确定性监督复验.md)和[连续工况确认](连续设计与重新训练.md)。所有路径以当前文件所在的 `resoss_adaptive` 为起点，源码依赖旁边的 `resoss_budget` 等前期目录，解压时请保留相对层级。

## 1　直接运行

以下命令在 Windows PowerShell 下使用。默认环境是 64 位 Python 3.13.5，数值栈见 [CPU 版本清单](requirements-cpu.txt)。如果已有这些库，可以跳过安装。训练原门网络时另用 PyTorch 2.9.0.dev20250909+cu128 及 RTX 5060 Laptop。近期角网格变分、MLPRegressor、树模型、统计检验和以下演示均用 CPU，不需要 CUDA。

```powershell
Set-Location -LiteralPath .\resoss_adaptive
python -m pip install -r requirements-cpu.txt
python -X utf8 -B audit.py
python -X utf8 -B demo.py selected
python -X utf8 -B demo.py transition
python -X utf8 -B demo.py posterior
```

- [audit.py](audit.py) 直接从 CSV 复算逐批配对差、逐项区间、精确符号检验、两套 Holm 校正、决策方向及若干预算与部署检查。它不导入实验脚本，不能替代对模拟器物理正确性的独立审查。请勿使用 `python -O` 跑研究脚本，程序内有数值断言。
- [demo.py](demo.py) 的 selected 使用两列各 512 个可见条件，先建表，再产生或读取终点。默认 B5 混叠设计，单个 field 网络初值 0，11 点档做积分方差选点，21 点档等距，二者共用未知均值的核回归。总求解数为 21504。用 `--kind kernel` 可调用先前的等距谐波核。用 `--kind tilt` 可试非均匀点位，支持 `--policy field`、`real`、`first`、`raw`、`tree`、`n21` 及 `n11`。用 `--policy real --kind kernel` 更换监督。用 `--policy rough --kind kernel` 调用非神经规则。候选先验相等。默认另付完整计算的前 16 行校验成本，`--check 0` 关闭，`--check 512` 全部校验。演示的固定样本不能代替正式表格。
- transition 演示单候选的已归一化转移模型，默认 A2，输出带尾部保护的对数密度。可用 `--policy n21 --kind local`、`--policy slow --kind kernel`、`--policy exact`。全角基准每批为 164352 次求解。`posterior` 使用[公开振子重建任务](公开随机振子基准与相位响应.md)的已有网络和连续独立提议 Metropolis 校正，支持 `--steps 1`、`--steps 10` 或 `--steps 100`，`--model N`、`O`、`P` 或 `I`。后验样本是数值近似，同一物理模型的两个参数存在符号对称。
- 三个入口均支持 `--seed`、`--input 文件.csv`、`--output 新文件.csv`。输入为无标题、逗号分隔的有限实数矩阵。输出有列名，已有文件不会被覆盖。首次执行含 Numba 编译成本。默认输入是新模拟条件，未使用正式测试表。

|命令|输入尺寸|列顺序|
|---|---|---|
|selected|512 × 12|初态两模态的实、虚部各一对，第一候选两增益，第二候选两增益，终态两模态的实、虚部各一对|
|transition|512 × 10|同上，去掉第二候选两增益|
|posterior|至少 2 × 2|每行一个二维状态，包含初态，按观测时序排列|

输入只适用于给定动力学、变换 `z=(q−ip)/√2` 及指定设计。两模态主试验的初始模方范围 [.45,1.85]，两增益各在 [−.8,.8]，测量端没有叠加未知的仪器噪声。批内各输入的成本互相影响，不能用此演示给一般传感器文件做盲推断。

## 2　核对已有实验

主包包含完整的近三轮单条件响应误差、双候选输入、逐档误差、模型参数和统计表。以下命令会重写**同名汇总表**，复算时可在单独解压目录运行。先检查 SHA-256，再开始重算。要核查神经输出不需要重新训练。

```powershell
python -X utf8 -B curve_cost_report.py
python -X utf8 -B curve_teach_report.py
python -X utf8 -B wave_report.py
python -X utf8 -B wave_serve.py full
python -X utf8 -B knots_report.py
python -X utf8 -B knots_effects.py
python -X utf8 -B knots_serve.py
python -X utf8 -B retrain_report.py
python -X utf8 -B mixed_report.py
python -X utf8 -B mixed_replay.py
python -X utf8 -B mixed_tail.py
python -X utf8 -B tilt_check.py
python -X utf8 -B mixed_replay.py --tilt
python -X utf8 -B research_plots.py
python -X utf8 -B rotorx_light_audit.py
python -X utf8 -B ends_geo_verify.py demo
```

计时另用 `python -X utf8 -B knots_serve.py timing`，包含 CPU 预热。机器、电源模式、进程负载及编译缓存会影响结果。独立的[台架复核](台架迁移再检验.md)和[隐藏工况复现入口](ends_geo_复现实验.md)列有各自的适用范围。

## 3　从生成或训练开始

生成器采用已完成文件跳过机制，中间结果为 NPZ。重做某阶段时可在空白副本只放源码、依赖目录及前序输入，或把旧输出保留在另一副本中。请勿在原始档案上混用不同版本的模型。以下按单进程写，带 `0 1` 的命令最后两个数字分别是零起工作进程编号和总数。只有同一命令不同编号才适合并行。先完成上一阶段才开始下一阶段。

|阶段|程序及依赖|
|---|---|
|A、B、C 独立数据|从 `wave_data.py 0 1`、`knots_data.py 0 1`、`mixed_data.py 0 1` 生成。各自读取已冻结的 `wave_dev_selection.csv`。全量变分求解比直接汇总耗时得多|
|I 至 N 与 Q 至 V|使用附加证据包的 `gateform_data`、`gatetrans_data`。先跑 `curve_data.py dev 0 1`、`curve_data.py test 0 1`、`curve_learning.py`，再跑 `curve_refined.py dev 0 1`、`curve_refined.py test 0 1` 和 `curve_cost.py`|
|确定性标签和 MLP|依次 `curve_teacher.py check`、`curve_teacher.py dev 0 1`、`curve_teacher.py test 0 1`、`curve_teach_fit.py 0 1`。使用开发与测试文件后可复算 [110 次拟合](results/curve_teach_models.csv)|
|核开发和树|先 `wave_kernel.py tune 0 1`，再 `wave_kernel.py report`。非神经对照见[复算说明](等五档的非神经分配对照.md)。冻结设置后跑上方第 2 节的结果程序|
|独立重训|用 `retrain_batch.py 0 1` 从 I 至 N 原数据产生 120 个训练子批和 80 个 MLP。每个 r 对应一组冻住的模型。C 组报告也需要这些模型|
|理论例子|依次 `curve_limit.py`、`curve_fourier.py limit`、`knots_select.py`、`knots_data.py design`。分布界见[单独推导和复查](门密度的全局误差界.md)|
|公开振子|附加包合并后可执行 `markov_report.py refined`。如需从源生成，按 `markov_study.py 0 1`、`markov_rescore.py 0 1`、`markov_report.py refined` 顺序|
|逐角门和迁移|附加包合并后可执行 `gate_report.py`、`gate_transfer_report.py`。训练还需重建缓存，相关协议见 [gate_protocol.md](gate_protocol.md) 和 [gate_transfer_protocol.md](gate_transfer_protocol.md)|

## 4　档案范围

- 主包 `resoss_adaptive.zip` 含长期记录、研究报告、脚本、主要 CSV 和 JSON、上述演示权重、近几轮角网格的批次与误差、前期项目的依赖源码和部分旧结果。归档时顶层保留多个目录。
- 附加包 `resoss_adaptive_evidence.zip` 含 2851 个 NPZ，主要是原角混合及迁移的数据、预测和权重，公开随机振子的细网格结果和抽样，以及部分相位、图和增益实验。按相同根路径解压即可补齐这些文件。用 [release.py](release.py) 中的 HEAVY 和 LIGHT 查看确切目录。
- 两包各带外部 `.sha256`，内部 `INDEX_main.json` 或 `INDEX_evidence.json` 记录每个内容文件的长度和 SHA-256。在包含未重命名压缩包的根目录下用 `Get-FileHash -LiteralPath .\resoss_adaptive.zip -Algorithm SHA256` 对照，或从本目录运行 `python -B release.py main --verify`。附加包用 `evidence --verify`。
- 不包括所有历史缓存、原始台架及乐音文件、外部论文和 CUDA 环境。部分历史脚本引用原机器路径。直接复算批次统计与把全部历史项目从原始资料重跑是两种不同的工作量。所有分支都保留正负结果，不将多个家族的比较数相加解释成独立发现数。

## 5　区分确认性分析和补验

[重新抽训练批次](retrain_protocol.md)是看过 B 组后的敏感性分析。[连续设计](mixed_protocol.md)是在新 C 组生成前写下的方案。[尾部诊断](mixed_tail.py)和[统一非均匀节点](tilt_check.py)均追加于 C 组结果之后。后者用同一批输入再比较，保留独立的 48 项检验，不能作为新样本复验。复算图表请用 [research_plots.py](research_plots.py)，原图使用 Windows 的微软雅黑。若本机缺少中文字形，可直接看[收敛与混叠](figures/mechanism.png)和[连续设计结果](figures/continuous.png)。
