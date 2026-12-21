# 从排列方差到有限窗口排序的适用条件

[确认计划](confirm_plan.md) · [固定时长的小步长极限](pool_frozen.md) · [先前的标量反例](pool_leak_examples.md) · [复核代码](confirm_theory.py)

**结论。** 批次梯度的曲率差异与常数偏移怎样配对，决定了一个无动量仿射模型中鞅方差的二次阶主项。有限窗口还需要传播起点扰动和窗口内新激励。两种传播的权重不同。组内波动比大于 1、组间比小于 1 是可检验的预测，稳定性本身不足以保证这些不等式。

## 1　排列方差的闭式公式

**命题 1。** 给定 $m$ 个向量 $h_i$ 与方阵 $D_i$，满足 $\sum_i h_i=0,\ \sum_i D_i=0$。对均匀随机排列 $\pi$ 定义

$$
T_\pi=\sum_{a<b}D_{\pi_b} h_{\pi_a},\qquad
A_{ij}=D_j h_i-D_i h_j .
$$

则

$$
\boxed{\mathbb E T_\pi=-\frac12\sum_iD_i h_i,\qquad
\operatorname{Cov}(T_\pi)=\frac1{12}\sum_{i<j}A_{ij}A_{ij}^{\top}.}
$$

**证明。** 当 $i$ 排在 $j$ 前取 $\varepsilon_{ij}=1$，反序取 $-1$。对每对下标分别取期望，给出上式均值和 $T_\pi-\mathbb ET_\pi=\frac12\sum_{i<j} A_{ij}\varepsilon_{ij}$。互不相交的两对符号独立。对共享下标的两对，利用 $A_{ij}\varepsilon_{ij}=A_{ji}\varepsilon_{ji}$，把共享下标放到首位。三个下标的六个顺序中，四个同号，两个异号，故 $\mathbb E[\varepsilon_{ij}\varepsilon_{ik}]=1/3$。

记 $Q=\sum_{i<j}A_{ij}A_{ij}^{\top}$。因 $\sum_{j\ne i}A_{ij}=0$，每个共享下标对应的有序交叉项之和等于负的行平方和。因此

$$
4\operatorname{Cov}(T_\pi)
=Q+\frac13\sum_i\sum_{j\ne i}\sum_{k\notin\{i,j\}}A_{ij}A_{ik}^{\top}
=Q-\frac23 Q=\frac13 Q.
$$

对标量 $D_i=d_i=\lambda_i-H$，$H=m^{-1}\sum_i\lambda_i$，展开平方得

$$
\boxed{\operatorname{Var}(T_\pi)
=\frac{\|d\|^2\|h\|^2-(d^\top h)^2}{12}.}
$$

两个中心化向量线性独立当且仅当此方差严格为正。$m=2$ 时中心化空间只有一维，必然退化。固定 $\lambda=(1,2,3)$，取 $h=(1,-1,0)$ 得 $1/4$，改为 $h=(-1,0,1)$ 得零。可见 $m\ge3$ 只提供了出现非零主项的可能性。

## 2　不要求曲率矩阵对易的鞅方差展开

**命题 2。** 考虑固定的 $m$ 个仿射梯度 $g_i(x)=H_i x+h_i$，$\sum_i h_i=0$，$H=m^{-1}\sum_i H_i$ 对称正定，令 $D_i=H_i-H$。每轮独立重排，采用步长 $\eta$ 的无动量 SGD，读出 $y$ 为一轮内更新前位置的均值。固定 $m$ 和梯度族，取小步长下的周期稳态。按[随机仿射轮更新的分解](../resoss_epoch/theory.md)定义鞅差 $u$，则

$$
\boxed{S=\mathbb E[uu^\top]
=\frac{\eta^2}{12m^2}H^{-1}
\left(\sum_{i<j}A_{ij}A_{ij}^{\top}\right)H^{-\top}+O(\eta^3).}
$$

**证明。** 记轮首位置 $x$、轮末位置 $x'$，写 $x'=R_\pi x+b_\pi,\ y=M_\pi x+c_\pi$。直接按时间顺序展开乘积，余项在有限排列集合上一致，

$$
\begin{aligned}
R_\pi&=I-\eta mH+O(\eta^2),&
b_\pi&=\eta^2\sum_{a<b}H_{\pi_b}h_{\pi_a}+O(\eta^3),\\
M_\pi&=I+O(\eta),&
c_\pi&=-\frac{\eta}{m}\sum_{a<b}h_{\pi_a}+O(\eta^2).
\end{aligned}
$$

正定性保证充分小的 $\eta$ 下存在 $c>0$ 使所有 $\|R_\pi\|_2\le1-c\eta$。稳态位置是过去各轮偏移经收缩传播的级数，故 $\|x\|=O(\eta)$。用横线记期望，令 $D=\bar M(I-\bar R)^{-1}=(\eta m)^{-1}H^{-1}+O(1)$。由 $\bar M+D(\bar R-I)=0$，

$$
\begin{aligned}
u&=y-\bar y+D(x'-x)\\
&=[M_\pi-\bar M+D(R_\pi-\bar R)]x+
(c_\pi-\bar c)+D(b_\pi-\bar b)\\
&=\frac{\eta}{m}H^{-1}(T_\pi-\mathbb E T_\pi)+O(\eta^2).
\end{aligned}
$$

这里 $R_\pi-\bar R=O(\eta^2)$，乘 $D$ 再乘 $x$ 后仍为 $O(\eta^2)$。轮首状态与本轮排列独立，第二行给出条件均值为零。第三行结合命题 1 得证。

若所有 $A_{ij}=0$，展开直接给出 $S=O(\eta^4)$，更高阶系数需另算。若只有部分方向无二次项，仍需考虑评价时的投影。对上一节 $h=(1,-1,0)$ 的三样本例子，$S=\eta^2/144+O(\eta^3)$。本命题针对**固定仿射梯度族、无动量、小步长稳态**。样本重新分批、非零动量、激活模式切换或窗口从固定检查点开启，都要另作推导。

## 3　窗口如何影响初始扰动

对 $K\ge3$，令 $U_j=1/K,\ W_j=6(j+1)(K-j)/[K(K+1)(K+2)]$。任意向量序列 $y_j$ 满足

$$
\sum_{j=0}^{K-1}(W_j-U_j)y_j
=-\sum_{k=0}^{K-3} b_k(y_{k+2}-2y_{k+1}+y_k),\qquad
b_k=\frac{(k+1)(k+2)(K-k-1)(K-k-2)}{2K(K+1)(K+2)}.
$$

把范围外的 $b$ 补零，逐项代入可验 $W_j-U_j=-b_j+2b_{j-1}-b_{j-2}$。所有 $b_k>0$，其和为 $(K-1)(K-2)/60$。因此参数读出差由轨迹的二阶差分决定，其损失变化还取决于损失沿该方向如何变化。

**充分条件。** 若给定窗口起点 $s$ 后，第 $j$ 轮标量输出的条件均值为 $\mu_j+c(s)\rho^j$，$0<\rho<1$，$\operatorname{Var}c(s)>0$，且读出对该输出线性、损失为平方损失，则

$$
r_{\rm between}=\left(\frac{\sum_j W_j\rho^j}{\sum_j U_j\rho^j}\right)^2<1.
$$

这是因为指数序列的二阶差分为 $(1-\rho)^2\rho^j>0$。它说明 Kay 能削弱正单指数衰减的起点差异。对于振荡模态、初始速度与位置相关或多模态交叉项，上式不能直接外推。

**交叉熵的反例。** 取确定性标量参数 $y_j=\rho^j$，真类与另一类的 logits 分别为 $0,y_j$，交叉熵为 $\log(1+\exp(y_j))$。逐轮交叉熵严格下降，最佳轮在末尾，Kay 仍严格优于均匀平均。即使两窗损失排序在每条路径上重复出现，也无法据此识别出中段最优或末段过度自信。

## 4　给定观察时长的正反例

固定 $K=16,\ m=30,\ \beta=0.9$。每轮将 15 个 $+1$ 与 15 个 $-1$ 均匀打乱作为 $\xi_t$，各轮独立。令 $x_0$ 与未来排列独立且方差为 1，$v_0=0$。用 $\eta=1$、共享曲率 $a$，参数 $\gamma=\eta a$。重球法矩阵为

$$
F=\begin{pmatrix}1-\gamma&\beta\\-\gamma&\beta\end{pmatrix},\qquad
s_{t+1}=Fs_t-(1,1)^\top \xi_t,\quad s_t=(x_t,v_t)^\top .
$$

以 $x$ 为输出，损失为 $x^2/2$。组内、组间波动代价分别等于条件方差的均值与条件均值的方差各乘 $1/2$。给定 $q_t=w_{\lfloor t/m\rfloor}/m$，从 $d_{Km}=0$ 反推 $d_t=F^\top d_{t+1}+q_t(1,0)^\top$，记 $c_t=-(1,1)d_{t+1}$，则

$$
2G_{\rm within}=\frac{m}{m-1}\sum_b\sum_{t\in b}(c_t-\bar c_b)^2,\qquad
2G_{\rm between}=(d_0)_1^2 .
$$

此处 $b$ 为完整的一轮。下表四行均满足稳定条件 $0<\gamma<2(1+\beta)$。

| $\gamma$ | $r_{\rm within}$ | $r_{\rm between}$ |
|---:|---:|---:|
| $1/4800$ | 1.311206 | 0.973265 |
| $1/1000$ | 1.569545 | 0.593662 |
| $1/100$ | 0.420813 | 0.066797 |
| $2$ | 0.509288 | 1.976544 |

第一行满足 $\gamma Km=1-\beta$，组内比仍与自由积分极限 $1.162537$ 有明显差异。固定窗口下组内比随曲率先增后减。最后一行两个方向均与预测 B 相反。稳定共享曲率下尚有这些可能性，不能将真实网络上观测的排序写成普遍定理。

**独立混合解释的数值约束。** 若两窗的 $G$ 都能分成各自的自由积分贡献与独立同方差轮噪声贡献，贡献非负且直接相加，则总比值为分量比的凸组合，权重为均匀窗中各分量所占比例。对 RR1，自由积分极限为 $1.162537$，等方差白噪声有限窗比为 $K\sum_j W_j^2=58/51=1.137255$。两者的任何凸组合都高于[种子 1001 在步长 0.001 下的观测](out/pool_val_1001/contrasts.csv) $1.111469$，其条件重采样区间上端为 $1.128895$。该简单混合无法匹配此点估计。有限恢复力、边界与鞅项的相关性、输出非线性等仍需单独区分。

## 5　去线性趋势后的高斯相关系数

令 $P$ 为去常数与线性趋势的正交投影，$N\ge3$，$B$ 仅在上下第一副对角线上取 $1/2$。对 $z\sim\mathcal N(0,I_N)$，写 $Pz=Ru$，则单位方向 $u$ 在秩 $N-2$ 的投影空间内均匀，且与半径 $R$ 独立。因此

$$
\widehat\rho_1=\frac{z^\top PBPz}{z^\top Pz}=u^\top Bu,\qquad
\mathbb E\widehat\rho_1=\frac{\operatorname{tr}(PB)}{N-2}=-\frac2N .
$$

最后一步用 $P=I-\mathbf1\mathbf1^\top/N-tt^\top/(t^\top t)$，$t_j=j-(N-1)/2$，求第一副对角线元素之和。独立性成立于商和分母之间。分子与分母的协方差为 $2\operatorname{tr}(PB)=-4(N-2)/N\ne0$。该推导并不要求两个原始二次型独立。[历史核查](pool_leak.md)中的 91.55% 是 Digits 平均预测分数的共同轨迹贡献估计，不能解读为每条轨迹的固定比例。

## 复核说明

在项目根目录运行 `python -B -W error resoss_drift/confirm_theory.py`。依赖 NumPy 和原有的种子 1001 对照表，无需 GPU。

- [排列方差](out/confirm_theory_var.csv)穷举 $m=2,\ldots,7$ 共 18 组配置，直接计算全部 $T_\pi$ 的方差，用有理数验证闭式。表中 $\lambda_i=2i-1$，$i=1,\ldots,m$，故 $H=m$。另用原三样本例子单独核验 $1/144$。
- [不对易矩阵例子](out/confirm_theory_matrix.csv)对四个二维仿射梯度穷举 24 个顺序。从原始更新恢复每个仿射映射，独立求稳态矩并对全部滞后协方差求和。$\eta$ 从 $10^{-3}$ 递减到 $10^{-6}$ 时，$S/\eta^2$ 与命题 2 系数的相对 Frobenius 误差从 $3.83\times10^{-3}$ 降至 $3.82\times10^{-6}$。
- [有限窗反例](out/confirm_theory_counter.csv)记录方差原值及两组比值。反向系数用有理数精确计算，再逐时注入单脉冲，用独立前向计算复核。
