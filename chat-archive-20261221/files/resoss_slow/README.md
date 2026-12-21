# 随机振动慢角与神经网络训练

[实验报告](实验报告.md) · [数学推导](理论推导.md) · [首轮记录](主线判断与首轮独立结果.md) · [相关论文与贡献边界](audit_literature/相关工作与定位.md)

本目录有两条独立的实验链。第一条用已知随机激励的振子模拟器，修改训练标签以降低梯度噪声。第二条只读可观测的历史和查询，比较慢角表示、读出方式及从录音迁移到转子台架的精度。两条链可以分别运行。四个间隔上的目标都是缺失分量的复单位相量，部署时已有对应时刻的参考分量。

## 1　用归档直接核对

将压缩包解压，进入其中的 resoss_slow 目录。下列命令的 python 指带有 NumPy、SciPy、Requests 和 PyTorch 的解释器。画图还用 Matplotlib 和中文字体。核查脚本无需 GPU、网络、原始录音或台架原始文件。请保留 Python 断言功能。

~~~powershell
python verify_release.py
python inference.py
~~~

本机在 PowerShell 中可用以下命令直接选取训练环境。

~~~powershell
& 'C:\Users\Laplace\.conda\envs\laplace01\python.exe' -B verify_release.py
~~~

[离线检查](verify_release.py)核对归档清单、8 份冻结记录、文档的本地链接、数据划分、逐轨迹损失、分组权重、每个查询间隔的误差、独立复验区间和 9 组模型与数据的 CPU 输出。它不会重训。SHA256SUMS.txt 位于压缩包内，覆盖清单以外的交付文件。冻结记录是本地文件的完整性证据，时间来自本机，不能当作第三方预注册。

仿真训练评分采用 CUDA。首次复核时，用于同设备重放的逐条绝对容差 0.00005 未通过跨设备比较。保留旧评分，单独检查部署接口与 CPU 直接前向，绝对容差为 0.000002。对 CPU 与 CUDA 的比较扩大到三份权重的全部 16,384 条标准测试轨迹，按核查结果将跨设备容差明确设为逐条最大差小于 0.001、总体 MSE 差小于 0.000005。支持 CUDA 的本机可运行 python replay_precision.py，分别查看原 GPU 重放、CPU 前向和临时停用 cuDNN TF32 的差异。详见[报告末节](实验报告.md)。

[打包脚本](package.py)按白名单保留模拟数据和模型输入，排除原始下载目录、颤音复频点缓存与临时文件。原始工作目录的上一级若存有 resoss_slow.zip，可运行下一条命令。脚本校验 ZIP，临时解压到独立目录，复核冻结记录并把重新汇总的 11 个表与工作副本逐格比较。已有同名归档时打包程序不会覆盖它。

~~~powershell
python package.py --check
~~~

[训练环境记录](results/hardware.json)为 Windows、Python 3.13.7、PyTorch 2.9.0.dev20250909+cu128、CUDA 12.8、NumPy 2.3.4、SciPy 1.16.3、Requests 2.32.5，硬件为 RTX 5060 Laptop GPU。部分数值模拟、汇总、图表在 CPU 环境执行，使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3。成本复核脚本另需 threadpoolctl。设备差异会影响最后几位数和耗时，训练重放也可能选到不同轮次。

## 2　两种部署调用

输入 history 是形状为 [批量, 12, 2] 的复数组，最后一维依次为参考和目标。visible 是 [批量, 4]，依次对应历史终点之后 1、2、4、8 帧的参考值。每一列只能使用自己的查询。输出是复单位圆盘中的预测向量，保留长度反映不确定性。评估直接使用复平方距离。对录音中恰为零的观测，单位相量约定为零。

~~~python
from features import input_arrays
from audio_data import read
from inference import PhaseMemory
from physics.generate import read_phys
from physics.learn import predict as predict_control

# 录音模型，默认二次谐波。也可用 model='blend' 或 'selection'。
history, visible = input_arrays(read('dev2'))
model = PhaseMemory(model='proj', seed=273, device='cpu')
print(model(history[:2], visible[:2]))

# 仿真控制变量实验的 64 轮预算模型。只向网络传入允许的两个观测数组。
past, reference = input_arrays(read_phys('dev'))
print(predict_control(past[:2], reference[:2], arch='affine',
                      method='orbit', n=256, rep=0, device='cpu'))
~~~

第一种接口使用 [inference.py](inference.py)，可传 gaps 与 k。第二种使用 [physics/learn.py](physics/learn.py) 的默认控制实验目录，固定二次谐波和四个查询间隔。训练校正才需要模拟器的参数、起点潜在状态和随机激励。音频训练的投影模型与仿真训练的仿射 GRU 彼此独立。

## 3　如何查原始数值

| 文件 | 内容与读法 |
|---|---|
| [training_main_summary.csv](results/training_main_summary.csv) | 原始 64 轮预算。tag 区分标准与压力测试，n 是每个训练块的轨迹数。gain 为普通训练 MSE 减该行 MSE |
| [training_extended_summary.csv](results/training_extended_summary.csv) | 原有训练块的 192 轮预算敏感性。相同测试集，不算新的独立重复 |
| [training_large_summary.csv](results/training_large_summary.csv) | 原始 8,192 条训练轨迹，5 个初始化共用同一训练集 |
| [replica_summary.csv](results/replica_summary.csv) | 独立样本量复验。gain 改为该行对照 MSE 减 orbit_1024 的 MSE，正值有利于校正训练 |
| [replica_runs.csv](results/replica_runs.csv) | 每个训练块的初始化、最佳步、开发误差、耗时和留出误差。两个测试组复用同一份训练 |
| [metrics.csv](results/metrics.csv) | 音频、物理系统表示对照和台架。物理 test 与 stress 表内，phys_ 前缀表示仿真拟合，其余神经网络为音频权重迁移。此表不包含三矩校正训练比较 |
| [confirm.csv](results/confirm.csv) 与 [paired.csv](results/paired.csv) | TinySOL 预定九项检验和其余配对结果。pct 为相对 ref_method 的误差降幅。台架只列描述统计 |
| [instrument.csv](results/instrument.csv) 与 [subgroups.csv](results/subgroups.csv) | 每个乐器或工况的主评分与诊断分组。台架 eligible 按历史双频幅值筛选 |
| [rotor_pass.csv](results/rotor_pass.csv) | 台架各转速和工况的合格通道数与至少有一条合格通道的记录数 |
| [gain.csv](results/gain.csv) 与 [articulation.csv](results/articulation.csv) | decile=0 为全体基准。预测收益及实际改善均对种子平均。后表为同来源、同音高下的颤音配对 |
| [scores](results/scores) | 逐方法、逐种子、逐样本、逐间隔的平方损失。extra 后缀是后完成的附加对照，bin 和 gaps 是预定敏感性检验 |
| [weights](weights) | 顶层为录音和物理表示实验，control、control192 和 replica 分别对应 64 轮、192 轮和独立复验。每个模型配有 JSON 记录和 NPZ 权重 |

results 下的 control_ 开头的测试 NPZ 和 replica_test.npz、replica_stress.npz 已在同一条轨迹内平均四个间隔。训练与测试是交叉配对，不能把矩阵内每个数都算作独立试次。其他统计细节见[训练复核](audit_math/统计复核.md)和[确认设计](confirmation.md)。

在单独的工作副本中，下列命令只从已有损失汇总结果。它们会重写派生表格和图，所以先在原始解压目录核验清单。复验表直接由 verify_release.py 从损失校验，不要求重写。

~~~powershell
python analyze.py
python physics/evaluate_control.py main large extended --stats-only
python figures.py
~~~

## 4　从头重放仿真训练

为了保留已核验的归档，重新训练可在新目录中复制项目的 Python 与 Markdown 源文件，保持 physics 和各 audit_ 子目录结构，准备空的 results、work、weights。若也要复现录音实验，复制 data。下列命令可在支持 CUDA 的环境中运行。训练程序自动选择可用设备，显式写出的 cuda 在纯 CPU 机器上改为 cpu。已有模拟缓存与归档权重时可以跳过生成和拟合。

~~~powershell
python physics/generate.py develop
python physics/averaging.py
python physics/control.py
python physics/orbit.py --labels --tests
python physics/step_control.py
python physics/learn.py affine plain cv clock linear mean marg cross twice --n 256 --reps 24 --resume
python physics/learn.py nonlinear plain cv clock --n 256 --reps 24 --resume
python physics/learn.py stats plain cv clock --n 256 --reps 24 --resume
python physics/learn.py affine plain cv clock twice --n 1024 --reps 8 --resume
python physics/learn.py affine orbit orbitmean cart flow step fullstep linstep --n 256 --reps 24 --resume
python physics/learn.py nonlinear orbit cart --n 256 --reps 24 --resume
python physics/learn.py affine orbit cart --n 1024 --reps 8 --resume
python physics/learn.py affine plain cv orbit cart --n 8192 --reps 5 --resume
python physics/learn.py affine plain cv clock orbit cart flow step three four fullstep mean twice --epochs 192 --n 256 --reps 24 --resume
python physics/generate.py holdout
python physics/evaluate_control.py main large extended --lock --device cuda
python physics/stats_dev.py
~~~

[独立复验](physics/replication.md)使用全新的训练、开发、标准测试与压力测试随机流。运行以下两条命令时，依次拟合、冻结、生成留出和评分。归档已有 work/replica 和权重时，只重放评分可用第二条中的 evaluate 阶段。

~~~powershell
python physics/replica_data.py learn
python physics/replica_fit.py fit freeze holdout evaluate --device cuda --resume
~~~

[数学检查](audit_math/数学审查.md)、[参数梯度与求积检查](audit_math/梯度方差与快角混叠.md)、[原坐标对照](audit_control/原坐标控制变量审查.md)、[开销和失效记录](audit_control/成本与可靠性说明.md)均附单独复算说明。开发过程中试过的单种子权重只供追溯，正式比较以冻结记录为准。

## 5　重放录音、台架与物理表示对照

若只重放已有归档的打分，可跳过训练和重新冻结。缺少颤音原始数据时，按照下方列出的 --only 参数选择其余录音，保留已归档的颤音损失。所有命令以项目目录为当前目录，重写操作在单独的副本中进行。

~~~powershell
python baselines.py
python train.py proj projlinear projfree projonly projpure projflat projnodrift projdirect projgru projlinoss selection blend self relative jointgru raw aligned linoss tcn attention projwrong projphase --resume
python train_cuts.py factor factoronly noqstats fixedq fixedy fixedx staticq noref --resume
python train_frames.py aligned proj raw --frames shared separate --seeds 273 419 991 1357 2371 --resume
python train.py grublend linblend projtcn projattention --resume
python train.py raw aligned linoss tcn attention --width 32 --prefix small_ --resume
python physics/fit.py proj aligned blend projwrong projfree projgru selection self projnodrift raw jointgru joint linoss projlinoss grublend --resume
python train_cuts.py factor factoronly noqstats fixedq fixedy noref --physics --resume
python study.py physics audio rotor extra
python evaluate.py physics rotor --device cpu
python evaluate.py audio extra --device cpu --only sol2 electronic2 synthetic2 revisited2 sol3 sol4 electronic3 electronic4 synthetic3 synthetic4 revisited3 revisited4 valid3 hann2 blind2
python analyze.py
~~~

physics/fit.py 需要第 4 节的 develop 文件，物理表示评分需要 holdout。若已在本机准备了颤音数据，先运行 python vibrato.py，再运行 python evaluate.py audio extra --device cpu --only vibrato2，最后重新汇总。要重算相位分支的开发集诊断，用 python audit_audio/stable.py。其余检查见[音频审查](audit_audio/音频审查.md)。

## 6　原始数据和署名

压缩包不收录原始音频、台架波形、原始下载缓存或颤音复系数。NSynth、TinySOL 与台架的归档数据为按本项目规则计算的有限频点、索引、标签及统计量，保留原始开发者署名，依原数据的 [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)使用。颤音资料只归档评分、计数和诊断。下载原文件请遵守各来源附带的条件。

- Google Magenta、Jesse Engel 等的 [NSynth](https://magenta.tensorflow.org/datasets/nsynth)。训练归档仅截取前 2,140,000,000 字节内的完整录音，验证集取完整归档。已用过的 25 个乐器 ID 和 411 个音符名称保存在 data 下。首轮的 retrospective.py 另依赖早期 resoss_v3 工程，仅为回顾，当前训练和评分无需它。
- Carmine Emanuele Cella 等的 [TinySOL](https://zenodo.org/records/3685367)。按录音原采样率取频点，并按乐器类型汇总。音高估计和 Hann 窗另列。
- Amanda Lucatto Marra 与 Claudio Garcia 的 [Vibration signals of different fault conditions in a generic rotating machine](https://zenodo.org/records/14388093)。在 work/downloads 放置六个 ZIP，名称与校验值见 [rotor.py](rotor.py)。依标称转速从四路加速度提取阶次系数，详见[台架协议](rotor.md)。
- [Vibrato Dataset](https://zenodo.org/records/1016050)，使用 Carlos Vaquero 与 MTG 的有音高标注子集。若需重放，原始 ZIP 存为 work/downloads/vibrato.zip。程序校验 MD5 值 9df3bb9a3253ad68fc3cdd5283ad7b8a。原始资料包含非商业使用限制，详见[颤音分组说明](vibrato.md)。

完整重建频点前保留 data/previous_ids.txt 和 data/previous_notes.txt。新目录中，前五项录音下载由 get_audio.py 完成。最后两行需要自行配置的来源 ZIP。打开包含原始下载缓存的已有工作区时不要重复下载。

~~~powershell
python get_audio.py train more valid csv sol
python audio_data.py train valid sol
python extra_ns.py
python front_end.py
python vibrato.py
python rotor.py --resume --join
~~~

原始协议与调整分别见[主协议](protocol.md)、[补充协议](extension.md)、[前端](front_end.md)、[仿真](physics/plan.md)、[损失](physics/control_plan.md)、[训练块](physics/learn_plan.md)、[稳定性](stability.md)。历史文件保留撰写时的时态与判断。最终结论以[实验报告](实验报告.md)为准。
