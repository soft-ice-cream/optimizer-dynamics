# 一次随机训练批次能留下多少可预测的影响

**要回答三个不同的问题。** 在同一条后续上换一批训练图，损失能差多少？换掉后续再测，这个差异有多少能重复？在看到未来之前，已有观测能预测多少差异、能否据此选出较好的分支？本页分别用 $A$、$M$、预测风险和二选一收益回答。前两项是方差，最后一项才是每图损失的变化。

[事前方案](PLAN.md) · [抽样程序](run.py) · [预测器](PREDICT.md) · [函数读出](FUNCTION.md) · [独立数值自测](math_check.py)

## 1　固定什么，重新抽什么

固定优化器、第 33 步的完整状态、数据集及分池、特征探针及其增强。盲测预报时还固定在另一组起点上拟合的系数。下文所有期望都以这些信息为条件。各起点的量最后等权平均。这里的可预测性指**条件均值**，不要求噪声服从正态分布，只要求二阶矩有限。

令 $B,B'$ 为独立同分布的第 34 批，$S_1,S_2$ 为独立同分布的后续训练序列，$D_1,D_2$ 为独立同分布的读出，三组彼此独立。批次、序列和读出各自包含图像增强。每次抽样内部无放回，重抽时重置池，允许交集。条件于分池的设计与每次直接对全部剩余图像重排有区别。若从同一排列连续切出两次抽样，通常就失去所需独立性。

两分支按原优化器更新参数和两个历史矩。每个 $S_i$ 在两分支上共享，每个 $D_j$ 在全部轨迹上共享。对 $t=34,38,48$ 分别用前 $h=t-34$ 步后续，主时刻为 48。令 $L(B,S,D)$ 为该时刻在读出上平均的普通交叉熵，省略下标 $t$。定义

$$
\Delta_{ij}=L(B,S_i,D_j)-L(B',S_i,D_j),\qquad
g(B,S)=\mathbb E_D L(B,S,D),\qquad U(B)=\mathbb E_S g(B,S).
$$

先对读出求平均，记 $\delta_i=g(B,S_i)-g(B',S_i)$。再平均后续，得 $m=U(B)-U(B')$。最后对首批对也取期望。两份独立同分布随机量之差的均方等于两倍方差，因此

$$
A=\mathbb E_S\operatorname{Var}_B g=\tfrac12\mathbb E\delta_i^2,\qquad
M=\operatorname{Var}_B U=\tfrac12\mathbb E m^2.
$$

对 $g$ 按独立输入作正交分解，$M$ 是首批主效应方差，$A$ 是所有含首批的方差之和。两者都是未归一化的方差分量。参见 [Jansen（1999）式（3）至（10）](https://openturns.github.io/openturns/papers/jansen1999.pdf#page=2)和 [Gamboa 等的固定部分输入再重抽恒等式，引理 2.1](https://arxiv.org/pdf/1303.6447#page=3)。这里额外区分训练序列和评分图像。

## 2　用四个差值分开后续交互和读出噪声

在首批对固定时，将 $\Delta(S,D)$ 写成

$$
m+u(S)+v(D)+w(S,D),\qquad
u=\mathbb E_D\Delta-m,\qquad v=\mathbb E_S\Delta-m .
$$

余项 $w$ 对任一输入单独取均值都为零。四项两两正交。记 $I=\mathbb E u^2/2$、$N=\mathbb E v^2/2$、$T=\mathbb E w^2/2$，其中外层再平均首批对。因为两分支相减，原损失中不含 $B$ 的项全部抵消，留下的三项分别对应 $B\times S$、$B\times D$、$B\times S\times D$。例如
$I=A-M=\mathbb E[(g-U-\mathbb E_Bg+\mathbb E_{B,S}g)^2]$。

四格顺序为 $(a,b,c,d)=(\Delta_{11},\Delta_{12},\Delta_{21},\Delta_{22})$。两个因子共享的随机输入决定乘积保留什么。固定首批对时，$a,b$ 共享后续，独立读出给出 $\mathbb E[ab\mid B,B',S_1]=\delta_1^2$。$a,d$ 两项的后续和读出都独立，所以 $\mathbb E[ad\mid B,B']=m^2$。同理得到整张表。

|如何配对|单组估计|期望|
|---|---|---|
|同后续，异读出|$\widehat A=(ab+cd)/4$|$M+I$|
|异后续，异读出|$\widehat M=(ad+bc)/4$|$M$|
|异后续，同读出|$\widehat Q=(ac+bd)/4$|$M+N$|
|同后续，同读出|$\widehat P=(a^2+b^2+c^2+d^2)/8$|$M+I+N+T$|

据此得到[统计程序](statistical.py)中的 `AM`、`BD`、`BSD` 与 `total`，依次为 $\widehat I=\widehat A-\widehat M$、$\widehat N=\widehat Q-\widehat M$、$\widehat T=\widehat P-\widehat A-\widehat Q+\widehat M$、$\widehat P$。逐组有

$$
\widehat T=\frac{(a-b-c+d)^2}{8},\qquad
\widehat P-\widehat A=\frac{(a-b)^2+(c-d)^2}{8}.
$$

记 $P=\mathbb E\widehat P$、$Q=\mathbb E\widehat Q$，则 $0\le M\le A\le P$。单组的 $\widehat M,\widehat A,\widehat I,\widehat N$ 均可能为负，不能先截零。令 $\bar\Delta=(a+b+c+d)/4$，直接展开可得

$$
\frac{\bar\Delta^2}{2}=\widehat M+\frac{\widehat I}{2}+\frac{\widehat N}{2}+\frac{\widehat T}{4},
\qquad
\frac12\mathbb E(\bar\Delta-m)^2=\frac I2+\frac N2+\frac T4 .
$$

后一式使用 $\mathbb E[\bar\Delta\mid B,B']=m$。四格共享行和列，只有最后一项的噪声缩到四分之一。$A>0$ 时，$M/A$ 是 $\delta_1,\delta_2$ 在重抽首批对和后续时的相关系数。用两份实测差 $a,d$ 得到的总体相关系数为 $M/P$（$P>0$）。二者都不表示相对第 34 步还保留多少幅度。

**读出池的影响。** 固定首批对和后续，设单张图 $k$ 的损失差在随机增强下均值和方差为 $\mu_k,\sigma_k^2$。从 $N_D$ 张中均匀无放回抽 $n$ 张、独立增强，则

$$
\operatorname{Var}_D\Delta=\frac1n\left[
 \frac{N_D-n}{N_D-1}\operatorname{Var}_k\mu_k+\mathbb E_k\sigma_k^2\right].
$$

这里 $N_D=10000,n=600$，图间方差以 $N_D$ 为分母。两张不同图的均值协方差为 $-\operatorname{Var}_k\mu_k/(N_D-1)$，增强的条件方差单独相加。此式再取期望除以二就得到 $P-A=N+T$。因此读出噪声也包含不同图像对首批响应的真实差异。

**零滞后。** 第 34 步尚无后续，$a=c,b=d$，故 $\widehat A=\widehat M=ab/2$、$\widehat I=\widehat T=0$，读出噪声 $\widehat N=(a-b)^2/4$。这两行只需评价一次。即使此时也可能有 $\widehat M<0$。

## 3　当前观测能预测多少影响

在生成后续和读出前冻结预测 $d_*$。固定首批对及预测，每条对角线上的两个残差相互独立、均值均为 $m-d_*$，所以 $\mathbb E[\widehat R(d_*)\mid B,B',d_*]=(m-d_*)^2/2$。对应的单组估计和总体风险为

$$
\widehat R(d_*)=\frac{(a-d_*)(d-d_*)+(b-d_*)(c-d_*)}{4}
=\widehat M-d_*\bar\Delta+\tfrac12d_*^2,\qquad
R(d_*)=\mathbb E\widehat R(d_*)=\tfrac12\mathbb E(m-d_*)^2 .
$$

任意两个预测的交叉风险差逐组等于 $(d_1-d_0)[\bar\Delta-(d_1+d_0)/2]$，顺序为基准 $d_0$ 减候选 $d_1$。因此校准可以用 $\bar\Delta$ 做目标。用同一组数据拟合再评分会破坏上式的条件独立。零预测的风险是 $M$，主方案中的 $H=M-R(d_Z)$、$G=R(d_X)-R(d_Z)$ 分别衡量超出零和超出即时基线的收益。$H\le M$，当基线预测很差时，$G$ 则可能大于 $M$。

若允许使用的信息为 $\mathcal F$，最优预报为 $d_{\mathcal F}=\mathbb E[m\mid\mathcal F]$。正交投影给出

$$
M-R(d_{\mathcal F})=\tfrac12\mathbb E d_{\mathcal F}^2,\qquad
R(d_{\mathcal F})-R(d_{\mathcal G})=\tfrac12\mathbb E(d_{\mathcal G}-d_{\mathcal F})^2
\quad(\mathcal F\subseteq\mathcal G).
$$

这是对最优预报的结论。实际拟合的有限维回归可能变差。冻结分数 $q$ 若有 $0<\mathbb E q^2<\infty$，由 $\mathbb E[q\bar\Delta]=\mathbb E[qm]$ 得到总体下界

$$
\frac{(\mathbb E[q\bar\Delta])^2}{2\mathbb E q^2}\le M .
$$

有限样本比值没有无偏保证。换成跨时间的量 $C^{\rm CE}_t=\mathbb E[m_{34}m_t]/2$，同理有 $(C^{\rm CE}_t)^2\le M_{34}M_t$。若 $x,y$ 分别是第 34 步在两读出上的差，交叉估计为 $[x(b+d)+y(a+c)]/8$。保留符号才能看出同向或反向。$M_{34}=0$ 时无法用此式归一，后续 $M_t$ 仍可为正。

## 4　在两个随机首批之间选择，最多能降低多少损失

本节改用 $d$ 表示预测。其正号表示 $B$ 比 $B'$ 损失高，此时选 $B'$，负号选 $B$，零时抛硬币。相对等概率选择分支，期望每图损失降低为

$$
V(d)=\tfrac12\mathbb E[\operatorname{sgn}(d)m],
\qquad \widehat V(d)=\tfrac12\operatorname{sgn}(d)\bar\Delta .
$$

假如事先知道两个首批各自的条件均值，最优收益 $V_*=\mathbb E|m|/2$。由于 $U(B),U(B')$ 独立同分布，设其分位函数为 $Q_U$，将两份均匀分位按大小排序后积分，得到

$$
V_*=\int_0^1\!\!\int_0^u[Q_U(u)-Q_U(v)]\,dv\,du
=\int_0^1(Q_U(u)-\mathbb E U)(2u-1)\,du
\le\sqrt{M/3}.
$$

最后一步用 $\int_0^1(2u-1)^2du=1/3$。该 [Gini 平均差界，Binh（2011）定理 2.6](https://math.ac.vn/uploads/files/11_V36N3Acta_10_27_B3.pdf#page=7)允许离散分布。于是 $3V(d)^2\le M$。反向没有仅依赖 $M>0$ 的正收益保证。以概率 $p$ 取 $U=1/\sqrt{p(1-p)}$，其余取零，就有 $M=1$ 而 $V_*=\sqrt{p(1-p)}$ 可任意小。

逐对有 $0\le(|m|-\operatorname{sgn}(d)m)/2\le|m-d|$。相对最优选择，正确时多付的代价为零，错号时为 $|m|$，预测平局时为 $|m|/2$。所以 $V_*-V(d)\le\mathbb E|m-d|\le\sqrt{2R(d)}$。本轮冻结的线性预测器作用于分支特征差，可写成 $d=f(B)-f(B')$。误差也是两份独立同分布变量 $U-f$ 之差，且 $R(d)=\operatorname{Var}_B(U-f)$。再次应用同一平均差界得到

$$
V_*-V(d)\le 2\sqrt{R(d)/3},\qquad
\left|V(d)-\tfrac12\mathbb E|d|\right|\le\sqrt{R(d)/3}.
$$

第二式来自 $|\operatorname{sgn}(d)(m-d)|\le|m-d|$。这些是总体界，不能把负的经验交叉风险取平方根。跨起点等权时，可用均值形式的柯西不等式将右侧换成相应平均方差或风险的平方根。

**平方预报更准仍可能选错。** 取 $U=(0,1,10)$，概率 $(0.49,0.49,0.02)$，相应分数 $f=(0.55,0.45,10)$。相对零预测，半平方风险从 $2.0139$ 降到 $0.29645$，但常见的前两项次序颠倒，$V=-0.0539$。这项二选一读数只比较已生成的两个分支，不扣生成和观测成本，也不涉及如何重新安排未选批次。

## 5　为什么中心化 logits 要在同一张图上相乘

对输入 $x$ 的 $K=10$ 个 logits 减去各类别平均，记为 $z(x)$。这样共同加常数造成的变化消失。令 $\langle u,v\rangle=\mathbb E_x[u(x)^\top v(x)/K]$，输入分布包括评价时的增强。用 $v_i(x)$ 表示后续 $S_i$ 下两分支的中心化 logits 差。定义

$$
A^f=\tfrac12\mathbb E\|v_i\|^2,\qquad
M^f=\tfrac12\mathbb E\|\mathbb E_S v_i\|^2
=\tfrac12\mathbb E\langle v_1,v_2\rangle .
$$

这是函数空间中按坐标方差求和并按类数缩放的版本，参见 [Gamboa 等，第 6 节](https://arxiv.org/pdf/1311.1797#page=21)。读出只用来估计内积。用两组读出上**同一图像、同一增强、同一类别**的乘积取平均，内积记为 $\langle\, ,\,\rangle_D$。逐组有

$$
\widehat A^f=\tfrac14(\|v_1\|_D^2+\|v_2\|_D^2),\qquad
\widehat M^f=\tfrac12\langle v_1,v_2\rangle_D,\qquad
\widehat A^f-\widehat M^f=\tfrac14\|v_1-v_2\|_D^2 .
$$

故 $|\widehat M^f|\le\widehat A^f$，零滞后时两者相等且非负。若用独立图像相乘，就把逐图函数换成跨图均值，可能完全抵消。标量 CE 的目标本来就是图像平均后的差，才需要两份独立读出。

令 $u$ 为第 34 步的函数差，$B^f=\mathbb E\|u\|^2/2$，$C_t^f=\mathbb E\langle u,v_i\rangle/2$。对任意常数 $k$，$R_f(k)=\mathbb E\|\mathbb E_Sv_i-ku\|^2/2=M_t^f-2kC_t^f+k^2B^f\ge0$，故 $(C_t^f)^2\le B^fM_t^f$。$B^f>0$ 时，可由标量倍数 $ku$ 解释的最大总体收益为 $(C_t^f)^2/B^f$。实际[函数预测](FUNCTION.md)在独立校准起点固定 $k$，不保证盲测最优。

**CE 与函数目标的联系有限。** 单图 CE 的梯度为 $\operatorname{softmax}(z)-e_y$，欧氏范数至多 $\sqrt2$。沿两分支间线段积分，再用平均值平方不超过平方的平均，可逐组核对 $\widehat P\le 2K\widehat A^f$。相同输入分布下

$$
0\le M_{\rm CE}\le A_{\rm CE}\le P\le 2K A^f .
$$

最后一项不能直接换成 $2K M^f$。两个等概率首批中，一个给出 $(0,0)$，另一个在两个等概率后续给出 $(1,-1)$ 或 $(-1,1)$。标签取第一类。后续平均的 logits 完全相同，但 CE 条件均值相差 $\log\cosh(1)$，故 $M^f=0$ 且 $M_{\rm CE}>0$。反过来，两个分支分别输出 $(0,1,-1)$ 与 $(0,-1,1)$，标签仍为第一类，此时 CE 完全相同而函数有差。

## 6　自由演化能否从刚完成的一步重建

[交换历史的附加试验](STATE.md)固定第 34 步的参数，替换一阶矩与二阶矩。两个问题需要分开。**固定参数时，改动两矩会不会改变下一步？知道上一步的完整位移后，还需不需要读取两矩来预报自由演化？** 下面的恒等式只涉及新梯度为零的预报副本，所有受评轨迹仍正常接受新梯度。

按单个参数坐标书写，令 $\lambda$ 为该组的权重衰减系数，$D_j=1-\eta_j\lambda$、$D_{i:j}=\prod_{\ell=i}^j D_\ell$，空乘积为 1。记 $m_j,v_j$ 为第 $j$ 步更新后的原始矩。按 [PyTorch 2.8 AdamW](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html) 和 [RAdam](https://docs.pytorch.org/docs/2.8/generated/torch.optim.RAdam.html) 的公式，本段 $34\le j\le48$ 都可写为

$$
\theta_j=D_j\theta_{j-1}-\alpha_j\frac{m_j}{\sqrt{v_j}+e_j},
\qquad
\alpha_j=\eta_j r_j\frac{\sqrt{1-\beta_2^j}}{1-\beta_1^j}.
$$

这里 $\beta_1=0.9,\beta_2=0.999$。W 用 $r_j=1,\ e_j=10^{-8}\sqrt{1-\beta_2^j}$，R 用 $e_j=10^{-8}$ 和[整流因子](../phase3/THEORY.md) $r_j$，本段 $\rho_j>5$。两臂均用解耦权重衰减。

第 34 步从同一 $\theta_{33}$ 到达两个真实参数 $\theta_{34,a},\theta_{34,b}$。从前者取参数，从后者取两矩。写 $s=\sqrt{v_{34,b}}$，把后者刚刚完成的更新扣去显式衰减，得

$$
w_b=\theta_{34,b}-D_{34}\theta_{33}
=-\alpha_{34}\frac{m_{34,b}}{s+e_{34}} .
$$

若随后每步把新梯度设为零向量，$j=34+h$ 时两矩分别为 $\beta_1^h m_{34,b},\beta_2^h v_{34,b}$。代回更新式逐步展开，在实数运算下精确得到

$$
\begin{aligned}
\theta^0_t(a,b)&=D_{35:t}\theta_{34,a}+k_t(s)w_b,\\
k_t(s)&=\sum_{j=35}^t
D_{j+1:t}\frac{\alpha_j}{\alpha_{34}}\beta_1^{j-34}
\frac{s+e_{34}}{\beta_2^{(j-34)/2}s+e_j}.
\end{aligned}
$$

各项系数非负。最后一个分式对 $s\ge0$ 单调递增，因为 $e_j\ge \beta_2^{(j-34)/2}e_{34}$。故 $k^-_t=k_t(0)\le k_t(s)\le k_t^+=\lim_{s\to\infty}k_t(s)$。在分式中用 $\beta_2^{-(j-34)/2}$ 代替真实比值，即得到只用日程、衰减与完整位移的近似 $\widetilde\theta_t=D_{35:t}\theta_{34,a}+k_t^+ w_b$。这个系数在 $s=0$ 也有定义，避免直接计算 $0/0$。逐坐标有

$$
|\widetilde\theta_t-\theta_t^0|\le(k_t^+-k_t^-)|w_b|,\qquad
k_j^+=D_j k_{j-1}^++\frac{\alpha_j}{\alpha_{34}}
\left(\frac{\beta_1}{\sqrt{\beta_2}}\right)^{j-34},\qquad k_{34}^+=0.
$$

按[本轮日程](../train.py)，W 的 $\eta_j=0.001j/225$，R 的 $\eta_j=0.001$。下表是第 48 步两端系数，四舍五入至八位小数。

|优化器|$\lambda$|$k^-_{48}$|$k^+_{48}$|
|---|---:|---:|---:|
|W|0|8.03446242|8.73930785|
|W|0.05|8.03385424|8.73866172|
|R|0|8.13262474|8.15796960|
|R|0.05|8.12946033|8.15479843|

用 $k_t^+-k_t(s)\le (k_t^+/k_t^{-}-1)k_t(s)$，对逐坐标误差平方求和，即得单个分支相对自由位移的界

$$
\|\widetilde\theta_t-\theta_t^0\|_2
\le \max_\lambda\left(\frac{k_t^+}{k_t^-}-1\right)
\|\theta_t^0-D_{35:t}\theta_{34,a}\|_2,\qquad t>34 .
$$

此处各乘子按衰减组作用。$t=48$ 时，右侧乘子在 W 不到 8.78%，在 R 不到 0.312%。这是最坏情形的上界，未使用实际坐标的 $v$ 分布。

沿用附加试验的 $P,Q,N,K$，分别表示参数、历史、自然分支与交互差分。在**参数坐标**上，精确自由解已对两下标可加，所以交互为零。对位移近似，写 $\Delta\theta=\theta_{34,0}-\theta_{34,1}=w_0-w_1$，于是

$$
\widetilde P=D_{35:t}\Delta\theta,\qquad
\widetilde Q=k_t^+\Delta\theta,\qquad
\widetilde N=(D_{35:t}+k_t^+)\Delta\theta .
$$

这些等式不能直接用于非线性 logits 或交叉熵。两支位移相减还可能放大相对误差。即使读矩与读位移得到近似相同的预报，也只说明在这个自由演化试验中两种观测有冗余。真实后续重新引入梯度后，矩的递推不再是几何衰减。

**浮点局限。** [程序](state.py)先用 FP32 计算 $D_{34}\theta_{33}$，再把该值与已存的 $\theta_{34,b}$ 都转成 FP64 求差、外推，最后转回 FP32。第 34 步更新写回参数时若已经舍掉小位移，后来升精度不能补回。例如 $1+2^{-26}$ 舍入到 FP32 后仍为 1，但 $1+8\cdot 2^{-26}$ 可分辨。真实自由副本每步还要对两个矩、开方、衰减和参数更新舍入。表中界约束实数系数，不能当作 FP32 两轨迹总误差的上界，也不能把两预报的差异全部归因于 $\epsilon$。

## 7　从方差到动力学结论还差什么

- 换首批改变了参数和两个矩。给定完整前史与首批，三者由同一次更新确定。自由响应能否改善有限探针预测是可检验问题，独立的动量因果作用还需额外干预。$M=0$ 只约束条件均值，仍可有条件方差变化。
- $M_t$ 可以增长、衰减或先降后升。带符号的差 $m_t$ 可以反向。单个起点的 $M>10^{-10}$ 对应 $U$ 的标准差超过 $10^{-5}$ nats，配对差的均方根为 $\sqrt{2M}$。跨起点的门槛对应各起点标准差的均方根。两组先在起点内平均，两臂、时刻和设备不能增加独立起点数。
- 符号计数不能直接检验 $M=0$。取 $B$ 在 $[0,1]$ 上均匀，$S$ 以 $0.99,0.01$ 的概率取 $1,-99$，$L=100+BS$ 且无读出噪声。此时 $M=0$，但单组 $\widehat M>0$ 的概率为 $0.99^2+0.01^2=0.9802$。
- 这项试验测量离散系统受自然批次冲击后的有限时响应。[朱位秋、应祖光（2013）](https://pubs.cstam.org.cn/article/doi/10.6052/1000-0992-12-045?viewType=HTML)讨论拟哈密顿系统的随机平均和随机动态规划。这里的跨轨迹平均没有建立快慢分离、相位演化、低维闭合或稳定性。若要引入此类约化，应先验证候选慢变量能在新起点预测带符号的跨时响应，并比较省略相位依赖后的误差。短期预测也不能推出长期优化收益。

在项目根目录运行 `python -B -m phase5.math_check --test`。脚本仅用标准库，按非均匀离散分布枚举 64 个六元组，用有理数验证分解及预测恒等式，另验有限池抽样、函数内积、决策界、符号和非线性 CE 反例。自由演化部分用 60 位十进制运算，分别递推两种优化器的偏差校正公式，逐步对照闭式解和位移近似误差界。脚本不读取真实训练结果。
