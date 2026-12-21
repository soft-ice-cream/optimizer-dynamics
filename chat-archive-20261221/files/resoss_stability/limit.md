# 附录　完整预条件可用时，动量还能加快多少

在冻结的齐次二次模型中，如果允许事先选择任意完整矩阵增益，**一套无动量更新能在每一步达到所有预定线性梯度历史算法中的最小误差二阶矩**。对能达到渐近下界的一类初始扰动，最优增益进一步简化为常数乘以平均曲率的逆。这个参照能帮助我们判断实际计算成本如何影响动量的价值。

## 1　问题与信息限制

考虑共享未来批次的两轨迹之差 $e_k$，或各样本梯度在同一最优点为零的局部参数误差。每步只能查询一次批梯度 $H_{B_k}e_k$。批曲率独立同分布、对称半正定，二阶矩有限，与初态独立。限制在 $H=\mathbb E H_B$ 的正谱子空间，记维数为 $d>0$。令

$$
y_k=H^{1/2}e_k,\quad
\Gamma_k=H^{-1/2}H_{B_k}H^{-1/2}=I+\Delta_k,\quad
\mathcal S(P)=\mathbb E[\Delta_kP\Delta_k].
$$

这里 $\mathbb E\Delta_k=0$，无需不同批的曲率对易。记 $P_k=\mathbb E[y_ky_k^\top]$，则 $\operatorname{tr}P_k/2$ 对应平均曲率衡量的二次误差。允许任意事先确定的矩阵 $L_{ks}$，满足

$$
y_k=y_0-\sum_{s<k} L_{ks}\Gamma_s y_s.
$$

这覆盖零初始动量的重球法、逐模态阻尼和预定的时变矩阵步长。系数可依赖分布和 $P_0$，不能随已实现的随机轨迹改变。带独立初速度、额外全梯度查询、依赖本批的逆矩阵、在线自适应或不放回抽样，均须重新分析。

## 2　任意初态的有限步最优二阶矩

令 $Q_0=P_0\succeq0$，逐步计算

$$
Z_k=\mathcal S(Q_k),\qquad
A_k=Q_k(Q_k+Z_k)^\dagger,\qquad
Q_{k+1}=Q_k-Q_k(Q_k+Z_k)^\dagger Q_k .
$$

**命题。** 对任意上述历史算法和每个 $k$ 均有 $P_k\succeq Q_k$。无动量更新 $y_{k+1}=y_k-A_k\Gamma_k y_k$ 在全部时刻同时取等。上标 $\dagger$ 是 Moore–Penrose 伪逆。

**证明。** 令 $u_s=\Delta_s y_s$。它是鞅差，与初态和过去的 $u_j$ 正交，二阶矩为 $\mathcal S(P_s)$。将 $\Gamma_s y_s=y_s+u_s$ 逐层代回，得到

$$
y_k=G y_0-\sum_{s<k}B_su_s,\qquad G+\sum_{s<k} B_s=I .
$$

系数和恒等式可由相同代入归纳得到，也可形式上取 $u_s=-y_0$，此时所有查询恰为零。故

$$
P_k=G P_0G^\top+\sum_{s<k}B_s\mathcal S(P_s)B_s^\top .
$$

对任意 $Q,Z\succeq0$ 和矩阵 $D,B$，记 $A=Q(Q+Z)^\dagger$。由 $\ker(Q+Z)\subseteq\ker Q$ 有 $A(Q+Z)=Q$，配方给出

$$
\begin{aligned}
&(D-B)Q(D-B)^\top+BZB^\top\\
&=D[Q-Q(Q+Z)^\dagger Q]D^\top
+(B-DA)(Q+Z)(B-DA)^\top .
\end{aligned}
$$

归纳假设 $P_s\succeq Q_s$ 对 $s<k$ 成立。$\mathcal S$ 保持半正定序，因此 $\mathcal S(P_s)\succeq Z_s$。先合并 $G P_0G^\top$ 和 $B_0Z_0B_0^\top$，得下界 $(G+B_0)Q_1(G+B_0)^\top$。再逐项合并至 $B_{k-1}$，系数和为 $I$，下界为 $Q_k$。所列无动量更新的二阶矩直接对应 $D=I,B=A_k$ 的等号，证毕。

## 3　最坏初态下的渐近均方因子

在对称矩阵空间记 $\sigma=\rho(\mathcal S)$。存在 $\mathcal S(Y)=\sigma Y$、$Y\succeq0$、$\operatorname{tr}Y=1$。例如，$\mathcal S$ 在 Frobenius 内积下自伴，对任意对称 $X$，在其特征基中逐项取绝对值得
$|\langle X,\mathcal S(X)\rangle|\le\langle |X|,\mathcal S(|X|)\rangle$。所以可用半正定矩阵达到最大绝对 Rayleigh 商。

取 $P_0=Y$ 并记 $r=\sigma/(1+\sigma)$，上一节的递推直接给出

$$
P_k\succeq r^kY .
$$

固定 $t=1/(1+\sigma)$，无动量白化步

$$
e_{k+1}=e_k-t H^{-1}H_{B_k}e_k
$$

对这一初态每步取等。对一般初态，它的二阶矩算子是 $(1-t)^2\mathrm{Id}+t^2\mathcal S$，谱半径恰为 $r$。由自伴性，$\operatorname{tr}P_k\le\sqrt d\, r^k$ 对所有 $\operatorname{tr}P_0=1$ 成立。故在允许的算法类中，先对单位迹初态取最坏均方误差、再取 $k$ 次方根的上极限，其最优值为 $r$。均方根对应 $\sqrt r$。一般初态的有限步最优解仍为上一节的时变增益。

若每批由 $n$ 个样本中均匀有放回抽 $b$ 次，$\Gamma_i$ 表示单样本白化曲率，$m=\sum_i\operatorname{rank}\Gamma_i$，则

$$
\frac{nd/m-1}{b}\le
\frac{1}{b}\left(\frac{\sum_i\operatorname{tr}\Gamma_i^2}{nd}-1\right)
\le \sigma\le\frac{n-1}{b}.
$$

左侧用全部非零特征值的 Cauchy–Schwarz 不等式，中间用 $I$ 的 Rayleigh 商，右侧由 $0\preceq\Gamma_i\preceq nI$ 得 $\mathcal S(I)\preceq(n-1)I/b$，再与 $Y$ 取内积。若 $d=m$，上下界相等，此时 $r=(n-1)/(n-1+b)$。

## 4　对当前研究的含义

完整的 $H^{-1}$、$P_0$ 和 $\mathcal S$ 通常很昂贵，其中真实最优点的误差二阶矩还可能未知。实际算法受限于可获信息和成本。标量步长、低秩近似、在线估计与完整矩阵允许的决策不同，在这些约束下动量仍可能有价值。真实网络的非线性、曲率漂移与非齐次残差也会改变问题。这个推导用于确定比较基准，不能据此断言真实神经网络无需动量。

相关问题包括 [Everett 与 Paquette 对稀疏更新的动量分析](https://arxiv.org/abs/2605.28961)以及 [Morwani 等对高斯线性回归中随机动量计算成本与串行迭代的分析](https://arxiv.org/abs/2606.19179)。本附录采用确定性矩阵系数与单批查询的限制，结论由离散鞅差正交和矩阵配方直接给出，不主张文献首创，也不归因于随机平均。

## 5　数值复核

从本目录执行 `python -X utf8 -B -W error check_limit.py`。[独立检查程序](check_limit.py)用 NumPy 生成 9 组不可同时对角化的曲率，分别使用 $P_0=Y$、一般满秩和带不变零方向的奇异初态，共 27 个实例。逐个枚举 $4^5=1024$ 条批次序列，直接展开历史更新。最优增益获得的二阶矩与公式的逐项最大绝对差约 $2.24\times10^{-14}$。1080 项随机历史比较的最小特征值余量约 $-4.30\times10^{-15}$。另直接组装 Kronecker 矩阵，108 组常增益动量的均方因子均不低于 $r$，白化法与 $r$ 的最大偏差小于 $10^{-15}$。数值检查仅覆盖这些小矩阵。
