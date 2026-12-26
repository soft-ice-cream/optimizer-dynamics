# 从网络输出推到方向响应

先保留完整的离散更新。这里一切输入输出都可以在单条训练轨迹上定义，无须假定欠阻尼或白噪声。以 $f_\theta(X)$ 的 logits 为读出，先去掉每张图像的类别均值，得到 $F(\theta)$。$J$ 为 $F$ 对参数的导数。研究图像间差异时另用投影 $Q$ 去掉跨图像的共同变化。交叉熵评价保留这部分信息。

## 1　力施加在哪里

**参数位移端。** 对给定的微小参数扰动 $h u$，$F(\theta+h u)-F(\theta)=h Ju+O(h^2)$。取有限个非零方向及其均匀权重，得到

$$
T=\frac{\mathbb E\|QJu\|^2}{nC}
=\operatorname{tr}\!\left(\frac{J^\top Q^\top QJ}{nC}\mathbb E[uu^\top]\right).
$$

$C$ 为类别数。相同输入长度只固定二阶矩的迹，方向仍可改变 $T$。这里用的是二阶矩。对每个 $u$ 加等概率正负号后，整体均值为零，这时才直接对应输出方差。在同一个神经网络、同一组单位方向上做比较。等长仅相对于当前参数化的欧氏度量成立。

**梯度输入端。** 给定实际批次及增强序列，在第 $s$ 步梯度上加一个外源微小扰动。记完整状态为 $x_t=(\theta_t,m_t,v_t)$，批梯度为 $g_t$，批损失 Hessian 为 $H_t$。令 $\beta=\beta_1,\ \gamma=\beta_2,\ c_{i,t}=1-\beta_i^t$，$C_t=I-\eta_t\Lambda$ 表示解耦权衰减，$D_t=\operatorname{diag}(1/(\sqrt{\hat v_t}+\epsilon))$。两矩上的帽子表示除以各自的 $c_{i,t}$。真实更新和变分为

$$
\begin{aligned}
m_t&=\beta m_{t-1}+(1-\beta)g_t,&
v_t&=\gamma v_{t-1}+(1-\gamma)g_t^{\odot2},&
\theta_t&=C_t\theta_{t-1}-\eta_tD_t\hat m_t,\\
\delta g_t&=H_t\delta\theta_{t-1}+u_t,&
\delta m_t&=\beta\delta m_{t-1}+(1-\beta)\delta g_t,&
\delta v_t&=\gamma\delta v_{t-1}+2(1-\gamma)g_t\odot\delta g_t,\\
\delta\theta_t&=C_t\delta\theta_{t-1}
-\eta_t(D_t\delta m_t/c_{1,t}-L_t\delta v_t/c_{2,t}),\\
L_t&=\operatorname{diag}\left(
\frac{\hat m_t}{2\sqrt{\hat v_t}(\sqrt{\hat v_t}+\epsilon)^2}\right).
\end{aligned}
$$

逐坐标在 $\hat v_t>0$ 上成立。历史梯度全零的可达坐标上，沿实际梯度历史扰动求商的导数，分母反馈项取零。不能对任意方向的零二阶矩宣称光滑。第 1 步标量归一化梯度 $g/(|g|+\epsilon)$ 的真导数是 $\epsilon/(|g|+\epsilon)^2$，删掉反馈则成 $1/(|g|+\epsilon)$。

把上式写成 $\delta x_t=M_t\delta x_{t-1}+B_tu_t$，$\Pi$ 提取参数。对固定初态、单脉冲 $u_s$，有

$$
\delta F_t=K_{t,s}u_s,\qquad
K_{t,s}=J_t\Pi M_t\cdots M_{s+1}B_s .
$$

空乘积为恒等。对于给定传递矩阵与外源零均值激励，输出协方差为 $\sum_{s,l}K_{t,s}\Sigma_{sl}K_{t,l}^\top$。有初态散布时还要加齐次解及交叉项。若矩阵本身依赖抽样，需条件化或把整个乘积置于期望内。不能把小批量噪声与其产生的轨迹擅自独立化。加性白噪声、随机重排和受控脉冲有不同的 $\Sigma_{sl}$。

这部分与[神经切线核的函数空间视角](https://arxiv.org/abs/1806.07572)相关。直接用 $JJ^\top$ 会丢失优化器的记忆和通道选择。[Liu 与 Li 的有限步 AdamW 输入输出分析](https://arxiv.org/abs/2608.19762)以及[Guo 的状态传递研究](https://arxiv.org/abs/2608.24593)已经讨论了相关问题。仅写出变分式不足以声称创新。

## 2　能否压缩成一个网络增益与一个激励强度

记 $T_{rd}$ 的首下标为接收端，次下标为提供方向的训练状态。对 $W,P$ 两组都用完全相同的方向作交叉输入。定义

$$
C_*=\frac{T_{WW}T_{PP}}{T_{WP}T_{PW}} .
$$

正数模型 $T_{rd}=a_r b_d$ 成立当且仅当 $C_*=1$。取对数，四格相加减后模型项消失。因此任何此类模型的最大双向倍数误差至少为 $\max(C_*,1/C_*)^{1/4}$。把 $\log C_*$ 按棋盘格正负均分到四格残差即可达到下界。$C_*$ 是交叉比，不能把它说成某个方向的绝对放大倍数。

更直接的结论是方向敏感性本身发生变化。设

$$
R(u)=\frac{\|QJ_Pu\|^2}{\|QJ_Wu\|^2}.
$$

两个方向组各自的 $T_{Pd}/T_{Wd}$ 都是 $R(u)$ 按分母作权的平均。若分母为正，$R$ 在所测方向上的最大最小之比至少为 $\max(C_*,1/C_*)$。出现仅一侧零增益时应按零或无穷单独处理。这条界不要求两网络拥有相同的奇异向量。

额外的探索性计算使用 16 个原始方向合成矩阵 $V$，对 $G_r=(QJ_r V)^\top QJ_rV/(nC)$ 的和做白化。在保留的子空间上，白化的 $G_P$ 的本征值 $t$ 对应 $R=t/(1-t)$。两组各八条位移先减均值再归一化，分别存在一个线性依赖。实算阈值 $10^{-8}$ 和 $10^{-10}$ 均保留 14 维。这个范围只反映当前小样本张成空间上的事后极值，非全网络谱估计。主检验始终用预定的四格交叉比。

正负有限位移的输出记 $F_\pm$，令 $O=(F_+-F_-)/2,\ D=(F_++F_-)/2-F$。在二阶以上足够光滑时，$O=h Ju+O(h^3)$，$D=O(h^2)$。对称扰动的总方差等于奇部均方加偶部方差。用 $Q$ 后仍成立。[rays.py](rays.py) 直接求 JVP 和有限位移两侧的输出。

## 3　大响应什么时候有学习价值

逐图像令 $p=\operatorname{softmax}(F)$，$y$ 为标签，$p'$ 是加上位移 $z$ 后的概率。交叉熵的精确恒等式为

$$
L(F+z)-L(F)=(p-y)^\top z+\mathrm{KL}(p\Vert p').
$$

在评价探针 B 上平均，正负号损失变化写成 $c\pm o$。$c$ 为基准梯度与偶部的内积加两端 KL 平均。若 logits 关于位移恰好仿射，则 $c\ge0$。设探针 A 上的有符号切线斜率为 $a$，B 上为 $b$，均已包括步幅。用 $-\operatorname{sgn}(a)$ 选符号，平局掷硬币，则

$$
\begin{aligned}
\text{相对随机符号的收益}&=\operatorname{sgn}(a)o,\\
\text{相对不更新的收益}&=\operatorname{sgn}(a)o-c,\\
\operatorname{sgn}(a)o&\ge |b|-2|a-b|-|o-b|.
\end{aligned}
$$

最后一式来自三角不等式，清楚地区分跨探针迁移误差与有限幅值误差。若只知决策信息 $\mathcal F$，可在不动与正负两端中任选，最优条件期望收益恰为

$$
\left(|\mathbb E[o\mid\mathcal F]|-\mathbb E[c\mid\mathcal F]\right)_+ .
$$

证明为分别计算三个条件期望后取最大。若在给定能量信息后正反方向仍可交换，就有 $\mathbb E[o\mid\mathcal F]=0$。这时能量可以帮助决定是否行动，无法单独选符号。真实梯度的条件分布不必有此对称性。

举一个四样本二分类例子。标签符号 $y=(1,1,-1,-1)$，另一平衡特征 $w=(1,-1,1,-1)$。初始 logits 为零，读出扰动为 $h(x,-x)$。取 $x=y$ 或 $x=w$，两者的去均值增益与随机符号代价完全相同，后者为 $\log\cosh h$。第一方向选对符号后代价为 $\log\cosh h-h$，第二方向无论怎么选都是 $\log\cosh h$。这就是振幅相同、学习价值不同的最小反例。

**另一条控制边界。** 对固定线性转移 $x_{t+1}=A_tx_t+B_t\xi_t$，若 $\xi_t$ 是鞅差，状态反馈仅能改变条件协方差，则每步用同样的无条件协方差作开环输入会得到相同的均值和二阶矩。将递推平方取期望，交叉项为零即可证明。因此在已知固定传递矩阵和二次目标下，纯协方差反馈相对这样的开环没有额外价值。若改变的是传播算子、条件均值、跨步相关性或非二次风险，结论不再适用。[频率干预](BEAT.md)改变的是第二矩参与传播的方式。

## 4　为什么不直接把启动期看成弱阻尼振子

若只把分母当作给定输入，在动量变量 $p=-m$ 下，标量衰减 $C_t=d_t I$ 的无外力切线矩阵为

$$
M=\begin{pmatrix} d_t I&A_t\\0&I\end{pmatrix}
\begin{pmatrix}I&0\\-(1-\beta)H_t&\beta I\end{pmatrix},
\quad A_t=\eta_tD_t/c_{1,t}.
$$

对称 $H_t,A_t$ 保证 $M^\top\Omega M=\beta d_t\Omega$，其中 $\Omega$ 是标准辛矩阵。直接相乘即可，不要求两者交换。它解释了二阶振动类比的来源。相关优化理论已有[保角辛积分研究](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c4b108f53550f1d5967305a9a8140ddd-Abstract.html)。分组衰减、扰动反馈、非平稳系数不能由这个二维块恒等式一笔带过。

对原始 AdamW 消去动量，有 $R_t=A_tA_{t-1}^{-1}$ 时

$$
\theta_t=(C_t+\beta R_t)\theta_{t-1}-\beta R_tC_{t-1}\theta_{t-2}-(1-\beta)A_tg_t .
$$

因 $\hat v_t\ge(1-\lambda_t)\hat v_{t-1}$，$\lambda_t=(1-\gamma)/(1-\gamma^t)$，未交叉替换状态的 P 组每个坐标均有

$$
\frac{A_{33,i}}{A_{32,i}}\le
\frac{33}{225}\frac{1-\beta^{32}}{1-\beta^{33}}\frac1{\sqrt{1-\lambda_{33}}}
=0.14845031 .
$$

因此不能跨这一学习率切换作统一慢变假设。它并未证明失稳，也没有预先决定从第 33 步起固定系数的误差。

即使标称分母完全恒定，删去二阶矩反馈也可能错。取标量线性损失 $L(q)=q$、无权衰减，历史梯度恒为 1，在第 33 步加单位微分脉冲。令 $c=1/(1+\epsilon)$、$j=t-33$。归一化更新量的真实导数为

$$
c\left[\frac{(1-\beta)\beta^j}{1-\beta^t}
-c\frac{(1-\gamma)\gamma^j}{1-\gamma^t}\right] .
$$

删反馈会漏去第二项。到第 48 步，当步导数已反号。按实际预热日程累积位置导数的绝对值，完整模型为 $6.9535\,10^{-5}$，删反馈为 $1.4152\,10^{-4}$。这个反例没有内生噪声，仅检验外力传递。

[启动期实测结果](README.md) · [适用随机平均的不同尺度](AVERAGING.md) · [随机重排的相位限制](RR.md)
