# 随机曲率对神经网络动量训练的限制

[研究报告](README.md) · [已有论文与归属](prior.md) · [不同模态取不同阻尼](detuning.md) · [完整矩阵增益的理论参照](limit.md)

## 1　学习问题与可解范围

训练中调大动量，有时能稳定本来会发散的更新，有时却带来损失尖峰。要检验哪种机制影响决策，首先分开三个量。

- 位置更新写成 $v_{k+1}=\beta v_k-\eta g_{B_k},\ \theta_{k+1}=\theta_k+v_{k+1}$，$\eta$ 是新梯度上的系数。
- 若梯度保持不变，速度趋于 $-\alpha g$，其中 $\alpha=\eta/(1-\beta)$。固定 $\eta$ 改 $\beta$ 会同时改变这个低频增益。
- 稳定的含义取同批次驱动的两条局部轨迹之间的**均方渐近收缩**。它不保证单轨迹单调下降，也没有直接限制测试误差。

从[上轮输出方程](../resoss_function/theory.md)接续。对检查点的网络输出 $F_i$ 作一阶近似，损失对输出作二阶近似，设 $J_i=\partial_\theta F_i$，$C_i=\nabla^2_{F_i}\ell_i$，$H_i=J_i^\top C_i J_i$。对平方损失 $C_i=I$，对交叉熵取概率协方差。平均 $H=n^{-1}\sum H_i$ 为广义 Gauss–Newton 矩阵，与函数空间的加权核有相同非零谱。参数 Hessian 中损失一阶导数乘网络二阶导数的项已被略去。

在两个局部模型中用同一批次，仿射梯度的常数项相减后消去。令 $x_k$ 是参数差，$H_{B_k}=H+\Delta_k$ 是 $b$ 个独立均匀有放回样本曲率的均值，则

$$
x_{k+1}=((1+\beta)I-\eta H)x_k-\beta x_{k-1}-\eta\Delta_k x_k.
$$

在 $H$ 的正谱子空间内讨论，零空间方向对所有半正定 $H_i$ 都不可见。在这一子空间里预测的二次误差范数和参数范数等价。冻结模型要求步长、动量、抽样规则不变，初始条件与未来各批独立。实际网络上只把它当作局部预测。无需假设加性白噪声、模态独立或样本曲率对易。

## 2　完整均方稳定判据

在实对称矩阵空间取 Frobenius 内积，记

$$
\begin{aligned}
\mathcal L(X)&=HX+XH,\quad \mathcal K(X)=HXH,\quad
\mathcal C(X)=[H,[H,X]],\\
\mathcal N(X)&=\mathbb E[\Delta X\Delta]
 =\frac1b\left(\frac1n\sum_i H_i X H_i-HXH\right),\\
c&=\frac{1-\beta}{1+\beta},\qquad \gamma=\frac{\beta}{1-\beta^2}.
\end{aligned}
$$

**命题。** 对 $0\le\beta<1,\eta>0$，两轨迹差对所有初态均方渐近收缩，当且仅当

$$
\boxed{\alpha<\alpha_{\rm crit},\qquad
\alpha_{\rm crit}^{-1}=
\lambda_{\max}\!\left[
\mathcal L^{-1/2}(\mathcal N+c\mathcal K-\gamma\mathcal C)
\mathcal L^{-1/2}\right].}
$$

这里的负二分之一次方作用在矩阵空间。$\mathcal N$ 保持半正定锥且自伴，不一定在整个 Frobenius 空间上半正定。

**推导。** 记 $A=(1+\beta)I-\eta H$，$G=\begin{pmatrix}A&-\beta I\\I&0\end{pmatrix}$。确定性二阶矩传播为 $\mathcal A(Z)=GZG^\top$，$\mathcal P$ 提取左上块，$\mathcal B(Y)=\operatorname{diag}(\eta^2Y,0)$。由于当前随机曲率与历史独立且中心化，完整二阶矩传播算子为 $\mathcal U=\mathcal A+\mathcal B\mathcal N\mathcal P$。

均方收缩要求均值收缩，因而先令 $G$ 的特征根模均小于 1。向确定性系统输入单位时间均方激励，求 $Z=\mathcal A Z+\mathcal B(Y)$。设左上块为 $X$，则右下块也为 $X$，右上块 $Q=AX-\beta Q^\top=(AX-\beta XA)/(1-\beta^2)$。代入左上块方程并整理得到

$$
\mathcal D(X)=Y,\qquad
\mathcal D=\mathcal L/\alpha-c\mathcal K+\gamma\mathcal C.
$$

在 $H$ 的模态基下，$\mathcal D$ 逐元素乘以

$$
D_{ij}=(\lambda_i+\lambda_j)/\alpha-c\lambda_i\lambda_j+
\gamma(\lambda_i-\lambda_j)^2.
$$

确定性稳定使全部 $D_{ij}>0$。$\mathcal D^{-1}=\mathcal P(I-\mathcal A)^{-1}\mathcal B$ 保持半正定锥。通过分解 $I-\mathcal U$ 和交换乘积的非零谱，可把条件 $\rho(\mathcal U)<1$ 化为 $\rho(\mathcal D^{-1}\mathcal N)<1$。[不同阻尼附录第 3 节](detuning.md)给出两个方向的证明。该算子相似于自伴算子 $\mathcal D^{-1/2}\mathcal N\mathcal D^{-1/2}$，且由保锥性谱半径是非负特征值。因此条件等价于 $\mathcal D-\mathcal N\succ0$。单个对角坐标测试已包含确定性稳定条件，移项即得命题。边界处不能声称渐近收缩。

**已有结果。** 确定性响应的左端可从 [Liu 等人关于离散动量稳态协方差的定理 2](https://proceedings.mlr.press/v139/liu21ad/liu21ad.pdf#page=4)得到。无动量特例与 [Mulayoff 和 Michaeli 的精确判据](https://proceedings.mlr.press/v247/mulayoff24a.html)相容。这里进一步用乘性反馈组织判断，未据此主张首创。

## 3　从判据到可验证的结论

**有效步长固定。** 随 $\beta$ 上升，$c$ 严格减小，$\gamma$ 增大。$\langle X,\mathcal K X\rangle=\|H^{1/2}XH^{1/2}\|_F^2>0$ 对一切非零 $X$ 成立，$\langle X,\mathcal C X\rangle=\|HX-XH\|_F^2\ge0$。因而固定 $\alpha$ 时增大动量严格放宽有效步长的稳定边界。确定性模态的两根乘积却为 $\beta$，最坏均方渐近收敛因子至少为 $\beta$。过大的动量可能同时更稳和更慢。

**原始步长固定。** 单模态平均曲率为 $\lambda$、批曲率方差为 $s^2$，公式退化为

$$
\frac{1}{\eta_{\rm crit}}=
\frac{\lambda}{2(1+\beta)}
+\frac{s^2}{2\lambda(1-\beta)}.
$$

第一项减小，第二项增大。最大化这个单模态的稳定原始步长得到 $\beta_*=\max(0,(\lambda-s)/(\lambda+s))$，$s=0$ 时按上确界理解。它不等于最小化真实训练损失的动量。标量阈值已有 [Andreyev 等人 ICML 2026 的式 10](https://arxiv.org/html/2604.14108v1#S4)。

**只看能量能损失多少。** 定义 $V_{ij}=\mathbb E\Delta_{ij}^2$，$\Lambda=\operatorname{diag}\lambda$ 和 $a=\lambda_{\max}((2\Lambda)^{-1/2}(V+c\Lambda^2)(2\Lambda)^{-1/2})$。Rayleigh 商限制到对角矩阵，以及恒等式 $\operatorname{tr}(X\Delta X\Delta)=\operatorname{tr}(X^2\Delta^2)-\|[X,\Delta]\|_F^2/2$ 给出

$$
a\ \le\ \alpha_{\rm crit}^{-1}\ \le\
\frac12\lambda_{\max}\!\left[H^{-1/2}(\mathbb E\Delta^2+cH^2)H^{-1/2}\right].
$$

左端仍保留模态能量转移。仅用它判稳会偏乐观，右端倒数给出保守步长。若只取 $V$ 的对角，则进一步假设所有单模态可独立判稳。忽略随机性时 $\eta_{\rm crit}=2(1+\beta)/\lambda_{\max}(H)$。

在同一个 $H$ 基下，允许每模态使用不同的常数动量 $\beta_i\le\beta$ 并共享 $\alpha$。在这个限制内，最佳异质动量相对最佳统一动量可扩大稳定有效步长的比例，至多是 $\alpha_{\rm crit}^{-1}/a-1$。[证明与存在性例子](detuning.md)说明这个上界只针对临界步长，无法作为测试损失改善上限。另见[全矩阵线性历史算法的有限步下界](limit.md)。

## 4　哪些慢变量值得保留

[朱位秋关于共振、可积性与随机平均的工作](https://doi.org/10.1177/136943329900200302)引出一个可检验的思想。能量之外，若两个相位之差很慢，平均掉交叉信息可能改变判断。这里不用连续随机平均定理，直接由离散临界算子检查。

令 $T=\mathcal L^{-1/2}(\mathcal N+c\mathcal K-\gamma\mathcal C)\mathcal L^{-1/2}$。在模态对 $ij$ 上，频差相关的惩罚恰为

$$
\gamma\Gamma_{ij}=\gamma\frac{(\lambda_i-\lambda_j)^2}{\lambda_i+\lambda_j}.
$$

固定 $\alpha$、$\beta\uparrow 1$、固定有限正谱时，单模式相角 $\phi_i\sim\sqrt{\alpha(1-\beta)\lambda_i}$。$\Gamma_{ij}$ 与 $(\sqrt{\lambda_i}-\sqrt{\lambda_j})^2$ 相差一个在 $[1,2]$ 内的倍率。不同特征值间的反馈越来越受抑制。重特征值对应的整个块都应保留。有限阻尼下有实根模态，此时 $\Gamma$ 只是精确代数惩罚，不能称为实测相位差。

把 $T$ 按保留和舍弃子空间分块为 $\begin{pmatrix}A&B\\ B^\top&D\end{pmatrix}$，令 $a=\lambda_{\max}A,\ d=\lambda_{\max}D,\ h=\|B\|_2$。对两块的向量模取 Rayleigh 商得到

$$
0\le\lambda_{\max}T-a\le
\frac{\sqrt{(a-d)^2+4h^2}-(a-d)}2 .
$$

若所有舍弃方向的 $\Gamma$ 至少为固定正数，则 $d\to-\infty$，$h$ 有界，上界为 $O(1-\beta)$。简单谱下只保留能量就渐近足够。若谱间隙随阻尼同时缩小，则这一论证没有给出保证。

反过来，频差小仅意味着抑制弱。一个完全不受激励的模态对即使频率相同也可能无关。试验用能量压缩主特征矩阵 $X_0$ 的遗漏残量 $r=(I-\Pi_{\rm diag})T X_0$ 表征从当前能量分布输入的交叉激励。按 $|r_{ij}|^2$ 选择，或按 $|r_{ij}|^2/(a+\gamma\Gamma_{ij})$ 选择。后一式对应在 Schur 补中仅用频差项近似舍弃块。它是候选排序，不是全局最优选择定理。两者的计算均使用完整曲率，不能把少保留矩阵元素直接换算成加速倍数。
