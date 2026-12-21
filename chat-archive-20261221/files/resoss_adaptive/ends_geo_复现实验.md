# 端点条件桥及隐工况神经读出的复现入口

[条件桥](ends_geo_条件桥传输.md)描述如何用真实模拟生成可校正的训练标签，以及如何用多候选估计界。[隐工况压缩](ends_geo_隐工况精度压缩.md)说明可以怎样减少部署时的求积，哪些结论只适用于冻结模型。先前的[端点似然](ends_geo_端点局部几何.md)和[信息界](ends_geo_端点信息界.md)分别给出对应的计算约定与早期版本。[分类指标界](ends_geo_分类指标界.md)及[任意先验附录](ends_geo_任意先验排序界.md)讨论用已知模型的对数损失上界限制下游指标。

## 1. 环境与结果

从本项目的 **resoss_adaptive** 目录运行。保留上级目录中同项目的 **resoss_budget** 等前期代码。[通用载入](common.py)设置 CPU 库为单线程，并从前期模块载入物理与统计函数。当前复现环境使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0、llvmlite 0.44.0。神经训练调用 PyTorch 2.9.0.dev20250909+cu128 的 CPU 实现，脚本会设置 CPU 线程数为 1。若当前 Python 已能导入 PyTorch，不用设置额外的路径。不同环境前缀下使用兼容版本时，可用环境变量 **ENDPOINT_TORCH_SITE** 指定额外的包目录。

各命令会直接写入当前目录下的 **results**，重复运行将覆盖同名结果。保留原件时应在独立的项目副本中执行。主计算不依赖整批路径缓存，首次运行需为 Numba 编译预留时间。开发数据与已登记的独立结果分开。抽样种子、模型数、拟合与测试条数、独立单位和多重检验组均以本页链接的协议为准。

## 2. 先核对数值实现

以下命令运行变换、密度、矩阵、导数与特征检查。最后两项附有小样本训练检查。

~~~powershell
python -X utf8 -B ends_geo_pf_check.py
python -X utf8 -B ends_geo_pf_map_check.py
python -X utf8 -B ends_geo_pf_static_check.py
python -X utf8 -B ends_geo_pf_smooth_check.py
python -X utf8 -B ends_geo_pf_basis_check.py
python -X utf8 -B ends_geo_pf_basis_scaling.py
python -X utf8 -B ends_geo_pf_laplace_check.py
python -X utf8 -B ends_geo_pf_adjoint_check.py
python -X utf8 -B ends_geo_pf_local_check.py
python -X utf8 -B ends_geo_slots_moment_check.py
python -X utf8 -B ends_geo_slots_law_check.py
python -X utf8 -B ends_geo_slots_check.py
python -X utf8 -B ends_geo_slots_tensor_check.py
python -X utf8 -B ends_geo_slots_transfer_check.py
python -X utf8 -B ends_geo_pf_decision_check.py
python -X utf8 -B ends_geo_pf_rank_prior_check.py
python -X utf8 -B ends_geo_pf_action_check.py
python -X utf8 -B ends_geo_pf_neural.py check
python -X utf8 -B ends_geo_slots_bridge.py check
~~~

其中神经节点和矩阵的导数检查会使用 PyTorch。最后两项还会对少量训练记录执行各个模型的小规模拟合。结果见同前缀 CSV 或命令窗口输出。程序用断言和有限性检查标出超过设定容差的结果。套件只覆盖当前设计中的有限参数值。

## 3. 重算已有表格

已有逐次样本结果及保存的模型时，可以不重跑训练。下列命令依次重算各项汇总，并执行对应种子、规模和一致性检查。每次汇总写出同名的估计与检验表。

~~~powershell
python -X utf8 -B ends_geo_pf_readout.py report
python -X utf8 -B ends_geo_pf_basis_study.py report
python -X utf8 -B ends_geo_pf_certificate.py report
python -X utf8 -B ends_geo_pf_neural.py report
python -X utf8 -B ends_geo_slots_bridge.py report
python -X utf8 -B ends_geo_pf_neural_cost.py report
python -X utf8 -B ends_geo_slots_frozen.py report
python -X utf8 -B ends_geo_slots_frozen_train.py report
python -X utf8 -B ends_geo_slots_projection.py report
python -X utf8 -B ends_geo_slots_transfer_study.py report
python -X utf8 -B ends_geo_pf_decision.py report
python -X utf8 -B ends_geo_pf_action.py
python -X utf8 -B ends_geo_pf_action_student.py report
~~~

## 4. 从随机数开始重做确认

需要完整重算时，再执行以下命令。条件桥的三个基础研究各使用独立确认数据，见[五特征读出](results/ends_geo_pf_readout_protocol.md)、[方向机制](results/ends_geo_pf_basis_protocol.md)和[多候选界](results/ends_geo_pf_certificate_protocol.md)。三者的检查子命令为 check，完整运行为 run。

~~~powershell
python -X utf8 -B -u ends_geo_pf_readout.py run
python -X utf8 -B -u ends_geo_pf_basis_study.py run
python -X utf8 -B -u ends_geo_pf_certificate.py run
~~~

[原始 MLP](results/ends_geo_pf_neural_protocol.md)和[增量节点网络](results/ends_geo_slots_bridge_protocol.md)在同一批样本上成对研究。**ends_geo_slots_bridge.py run** 会同时重做前者与后者。单独运行 **ends_geo_pf_neural.py run** 只完成前者。如有完整原始 MLP 表，可用 **ends_geo_slots_bridge.py replay** 重新生成物理测量与配对标签，再训练后者。各档编号为 0 至 17，顺序见 [DESIGN](ends_geo_dev.py)。运行时若在 run 后指定若干档号，仅生成这些档的逐次结果，全档齐备后还需执行上一节对应的两个 report。

~~~powershell
python -X utf8 -B -u ends_geo_slots_bridge.py run
python -X utf8 -B -u ends_geo_pf_neural_cost.py run
python -X utf8 -B ends_geo_pf_student_check.py
python -X utf8 -B ends_geo_slots_student.py
~~~

以下四组是单独的问题。[冻结先验下的压缩](results/ends_geo_slots_frozen_protocol.md)、[在相同设定中训练](results/ends_geo_slots_frozen_learn_protocol.md)、[对局部求积后验进行压缩](results/ends_geo_slots_projection_protocol.md)、[跨设计测试](results/ends_geo_slots_transfer_protocol.md)的目标不同。例如第二项对精确已知的冻结后验评价，第三项的参考仍是局部旋转高斯模型，不能据此声称真实端点分类改善。

~~~powershell
python -X utf8 -B -u ends_geo_slots_frozen.py run
python -X utf8 -B -u ends_geo_slots_frozen_train.py run
python -X utf8 -B -u ends_geo_slots_projection.py run
python -X utf8 -B -u ends_geo_slots_transfer_study.py run
~~~

迁移研究只在一次训练完成后测试全部设计。其 run 后若提供数字，含义为重复编号 0 至 23。不同测试设计使用相同的已训练网络。

## 5. 从信息量换算为分类指标与选择性更新

[二次分析](results/ends_geo_pf_decision_design.md)依赖第 4 节完整的证书逐次记录。**actions** 同时恢复证书参考分数的分布和选择政策的原始统计。若只需 AUC、准确率与 Brier 的对偶界，可改用 **run**。学生部分使用独立于已有记录的新评估样本，候选和阈值见[独立确认](results/ends_geo_pf_action_student_protocol.md)。学生评估脚本先从第零次训练记录复原原模型，检查此前测试得分，再产生新的确认数据，因而需要原来的配对训练记录、网络文件和 PyTorch。

~~~powershell
python -X utf8 -B -u ends_geo_pf_decision.py actions
python -X utf8 -B -u ends_geo_pf_action_student.py run
~~~

单独计算任意先验上限时无需生成模拟记录。下面只比较先验均分、给定预算 .001 的两种不同命题。

~~~python
from ends_geo_pf_rank_prior import bounds

result = bounds(.5, .001)
max_auc_regret_if_log_regret_bounded = result["regret"]
max_auc_if_mutual_information_bounded = result["ceiling"]
~~~

## 6. 训练数据与部署接口

完整物理观测的标定幅值 \(A=.8\)，先验端点为 \(\theta=\pm A\)，等概率。所有预测程序返回半对数几率 \(f\)。模型对应的正类概率为 \((1+\tanh f)/2\)。输入为形状 \([n,K,2]\) 的复数数组，每行是一条测量。振子阶次 \(m\) 和采样设计 \(\tau=\lambda/K\) 已知。

~~~python
import numpy as np
from common import ROOT
from period_core import draws
from ends_geo_dev import DESIGN
from ends_geo_pf_smooth import labels
from ends_geo_pf_neural import deploy
import ends_geo_slots_student as small
import ends_geo_slots_transfer as transfer

i = 3
m, K, lam = DESIGN[i]
tau = lam / K
physical = draws(64, K, m, seed=3012500000)
Y, mass, target = labels(
    physical, m, tau, seed=3012500001,
    sweeps=2, local=True, chunk=64
)
assert np.allclose(mass, 1.)
assert np.max(abs(target)) <= 1. + 1e-10

f1 = deploy(Y, ROOT / f"ends_geo_pf_student_{i}.npz")
package = small.load(small.file(i), "joint_smooth")
f2 = small.deploy(Y, package)
shared = transfer.net.load(ROOT / "ends_geo_slots_transfer_student.npz")
f3 = transfer.deploy(Y, m, tau, shared)
p_plus = (1. + np.tanh(f1)) / 2.
~~~

这里给网络的训练目标是有符号的 target。普通概率 BCE 使用 \((1+\mathrm{target})/2\) 和完整对数几率 \(2f\)。这段示例选择当前研究中的先验单锚点方案，质量为 1。改变为非先验提议时应另检查质量与加权目标约定。测试时只把 **Y** 交给预测程序。不得直接用要求真实隐变量的训练标签程序作部署预测。

每档原始 MLP 和压缩节点文件均来自预先规定的第零次完整训练。节点文件另有 **precision**、**matrix_norm_smooth** 两个名称可选。共享迁移学生训练时没有使用任何 \(m=2\) 设计。名义标定模型或物理先验变化后，需要单独检验迁移误差。单个示例仅展示接口，不是独立评价。

## 7. 较早的观测推断与信息界

第 4 节的主要结果不需要先训练这两版旧方法。若要核对时间顺序及有限窗偏差的来历，参照[观测确认设计](results/ends_geo_protocol.md)与[早期信息界设计](results/ends_geo_bound_protocol.md)。下列命令依次复核旧方法的求积、时域似然、隐变量映射和矩估计，再生成两批独立确认数据。两条 report 命令均可单独基于已有结果运行。最后一项使用另一批独立初态重算反馈权重，核对其分布偏斜和符号检验。

~~~powershell
python -X utf8 -B ends_geo_check.py
python -X utf8 -B -c "from ends_geo_spectral_dev import check; check()"
python -X utf8 -B ends_geo_wick_check.py
python -X utf8 -B ends_geo_study.py check
python -X utf8 -B -u ends_geo_study.py run
python -X utf8 -B ends_geo_study.py report
python -X utf8 -B ends_geo_bound_check.py
python -X utf8 -B ends_geo_bound_flow_check.py
python -X utf8 -B ends_geo_bound_tangent_check.py
python -X utf8 -B ends_geo_bound_hermite_check.py
python -X utf8 -B ends_geo_bound_study.py check
python -X utf8 -B -u ends_geo_bound_study.py run
python -X utf8 -B ends_geo_bound_study.py report
python -X utf8 -B ends_geo_bound_weights.py
~~~

### 7.1 开发与敏感性表格

本节是开发阶段另存的诊断，已有证书和主要神经比较不依赖这些 CSV。只有在复算开发表本身时才需运行。部分脚本耗时较长。第一批是有限窗与旧教师的模型检查。

~~~powershell
python -X utf8 -B -u ends_geo_dev.py
python -X utf8 -B -u ends_geo_grid.py
python -X utf8 -B -u ends_geo_linear_dev.py
python -X utf8 -B -u ends_geo_quad_dev.py
python -X utf8 -B -u ends_geo_spectral_dev.py
python -X utf8 -B -u ends_geo_alias_dev.py
python -X utf8 -B -u ends_geo_wick_dev.py
python -X utf8 -B -u ends_geo_bound_dev.py
python -X utf8 -B -u ends_geo_bound_moments_dev.py
~~~

第二批是条件桥、方向数和筛选读出。较早的交互计算整理在[开发重放](ends_geo_pf_dev_replay.py)。可按需将末尾参数单独传给该脚本。其余每个程序对应同名或相近名称的结果。

~~~powershell
foreach ($step in @('pfpilot','mappilot','mapverify','pfspilot','routepilot','smopilot','staticNpilot','smoNpilot','locpilot','lapdev','lapdev2','adjpilot')) {
    python -X utf8 -B -u ends_geo_pf_dev_replay.py $step
    if ($LASTEXITCODE -ne 0) { throw "Check failed for $step" }
}
python -X utf8 -B -u ends_geo_pf_basis_dev.py
python -X utf8 -B -u ends_geo_pf_gate_dev.py
python -X utf8 -B -u ends_geo_pf_laplace_grid.py
python -X utf8 -B -u ends_geo_pf_readout_dev.py
python -X utf8 -B -u ends_geo_pf_twist_dev.py
python -X utf8 -B -u ends_geo_slots_frozen_learn.py 0 3 9 12
python -X utf8 -B -u ends_geo_slots_transfer_study.py dev
~~~

较早选择性动作的有界变量复算另可单独调用 **python -X utf8 -B ends_geo_pf_action_finite.py**。前提是第 5 节 actions 已产生旧评估记录的各个累计量。此命令也由 **ends_geo_pf_action.py** 内部调用。两种方式给出同一组表。

## 8. 无需重新训练的独立审计

用[只读复核程序](ends_geo_verify.py)检查各文件及主要统计报告。第一行仅用 Python 标准库，可在保留完整目录结构的副本中运行。第二行需要本页第 1 节所列模拟器依赖及三种已拟合的模型，重跑第 6 节示例，并检查 64 条记录的输出维数与数值。程序依赖断言，勿使用 **-O**。

~~~powershell
python -X utf8 -B -u ends_geo_verify.py
python -X utf8 -B -u ends_geo_verify.py demo
~~~

可以只在第一行命令后附加若干下列名称，以空格分隔。

| 名称 | 涵盖内容 |
|---|---|
| sources | 检查本页所涉 ends_geo 系列源文件语法、说明文档的相对链接与脚本路径 |
| harmonic | 在 32 个微步相位直接平均多项式耦合及热浴增量，核对闭式共振系数与漂移、扩散 |
| seeds | 对第 4、7 节主要比较、独立学生评估及其附属抽样的预定种子分区查重。原始 MLP 与增量节点网络刻意共用样本 |
| legacy | 核对早期两版的设计、逐批估计、普通区间、检验、Holm 校正及信息界的同时上限 |
| pf_readout、pf_basis、pf_certificate、pf_neural | 从逐次记录核对设计、独立重复数、均值、标准误、检验与 Holm 校正。表中另存单次样本条数和候选设置时也逐项核对 |
| slots_bridge、slots_frozen、slots_frozen_learn、slots_projection、slots_transfer | 对节点与矩阵压缩的各个问题执行同类核对 |
| decisions | 用已有证书及每批指标复算 720 个分类上限、36 个信息和遗憾上限以及最优步长 |
| prior_actions | 用旧数据上已汇总的均值、标准误及逐策略累计量，核对风险界、可行性与选择逻辑 |
| actions | 从独立学生评估保存的逐策略充分统计量复算风险、覆盖和收益，核对置信限方程、筛选与跨策略比较 |
| timing | 从独立计时记录重算中位数和四分位数，检查种子、档次、时长可加性与标签一致性表 |
| exports | 用标准库读取部署文件的归档、数组头及网络矩阵，核对结构尺寸、固定重训编号、系数有限性与独立核验记录 |

其中 t 检验的独立实现使用三角积分的降幂递推，符号检验使用整数二项式系数。二项精确上限通过直接累加尾概率核对，连续有界量的置信限代回二元相对熵方程。这里的核对能检测出重复和数字汇总错误，不能独立验证每个模拟器路径、抽样律或物理模型假设。

### 8.1 本轮只读复核结果

默认审计已运行通过。下表按脚本输出列出从逐次记录复算的估计量行数和配对比较行数。显著性调整保留各原协议定义的家族和检验方向，每个比较只在比较行中计一次，不把附加的符号检验、同一批次的多种评分或复用的训练数据再计为独立实验证据。

| 程序项 | 估计行 | 比较行 |
|---|---:|---:|
| legacy | 1782 | 342 |
| pf_readout | 2214 | 270 |
| pf_basis | 702 | 216 |
| pf_certificate | 1794 | 345 |
| pf_neural | 5670 | 954 |
| slots_bridge | 5040 | 1116 |
| slots_frozen | 342 | 72 |
| slots_frozen_learn | 864 | 288 |
| slots_projection | 864 | 72 |
| slots_transfer | 2002 | 518 |
| 合计 | 21274 | 4193 |

另有分类上限的 720 与 36 项检查，旧选择性决策的 6048 与 4104 项检查、独立学生的 22512 项单向置信限检查。独立计时检查覆盖 1104 条原记录、138 组中位数及四分位数和 60 组监督一致性。37 个部署文件合计 73 个网络，包含 18 个原始学生、54 个节点学生和一个跨设计学生。谐波直接平均的最大偏差为 \(4.00\times10^{-15}\) 以下。

已登记的 20576 个随机种子位置未发现重复。刻意复用同批记录的工作只占一组位置，包含原 MLP 与节点学生、证书与其分类指标重放。此项按脚本中枚举的已知设计检查，未枚举所有开发、临时或项目其他分支的随机种子。种子不同也不构成伪随机流严格独立的数学证明。

已另行运行 **demo**。64 条记录的质量均为 1。训练目标与三个半对数几率输出的欧氏范数依次约为 3.49538、5.30076、4.99899、6.12275。先验均分、预算 .001 时，两种不同前提下的函数输出分别约为 .0516243 和 .5258121。前者限制排序遗憾，后者限制可实现的最优 AUC。范数只供快速核对调用次序和数据尺度，无法评价学习精度。
