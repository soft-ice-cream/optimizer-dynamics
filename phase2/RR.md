# 随机重排为方向激励带来的限制

[完整平均定理](AVERAGING.md)首先采用独立加性噪声。ViT 的批次由逐轮随机排列产生。同一轮中抽过的样本不能再抽，近似误差有可能在长时间积累。下面只讨论固定的中心化加性梯度总体和冻结系数。这个附录与前期逐轮均值工作相接，使用的是模态响应读出。相关的重排方差与功率谱分析可参见 [Domingo-Enrich](https://arxiv.org/abs/2206.00632)。

## 1　精确离散式

忽略权衰减，令固定预条件下的单个正曲率模态满足

$$
q_{n+1}=(1+\beta-\Delta^2\lambda)q_n-\beta q_{n-1}-\Delta^2\xi_n,\qquad
\Delta^2=\alpha(1-\beta),\quad 0<\beta<1 .
$$

本页独立使用 $\alpha,\Delta$，$\lambda$ 是已预条件的刚度。Schur 稳定条件为 $0<\Delta^2\lambda<2(1+\beta)$。极点为复数的条件更严，即 $(1-\sqrt\beta)^2<\Delta^2\lambda<(1+\sqrt\beta)^2$。上稳定边界的根为 $-1,-\beta$。固定 $\beta$ 只让学习率减小，最终会进入实根区，不能自动获得弱耗散振动。

在复根区令 $\rho=\sqrt\beta,\ 2\rho\cos\phi=1+\beta-\Delta^2\lambda$，定义复振幅

$$
w_n=\frac{q_n-\rho\cos\phi\,q_{n-1}+i\rho\sin\phi\,q_{n-1}}{\Delta},
\qquad w_{n+1}=\rho e^{i\phi}w_n-\Delta\xi_n .
$$

无激励时能量 $|w|^2/2$ 每步乘 $\beta$。$\beta=.9$ 时，一个完整周期的包络保留率 $\beta^{2\pi/\phi}<.81$，16 步后只有原来的 $0.1853$。相位平均若用于二阶量，还应检查 $|\sum_{k<n}\beta^k e^{2ik\phi}|/\sum_{k<n}\beta^k$，多模态还要查和差频。振荡的存在本身不保证快慢分离。

令每轮 $m$ 个总体值均值为零、边际方差 $S$，每轮独立均匀排列。设 $g_k=\rho^k e^{ik\phi}$。从轮首起只看新增输入贡献，$1\le n\le m$。由不同位置协方差 $-S/(m-1)$，有精确能量比

$$
\frac{\mathbb E|w_n^{\rm RR,noise}|^2}{\mathbb E|w_n^{\rm iid,noise}|^2}
=\frac{m-|\sum_{k<n}g_k|^2/\sum_{k<n}|g_k|^2}{m-1}.
$$

式子允许比值略大于 1。取 $\beta=.9,m=225$，由三角不等式，$n=32,225$ 的下界分别为 0.887944、0.834941。这个算例只说明该冻结模型中重排不会把此指标消到接近零，不能当作 ViT 实测值的界。真实每轮重分批、增强和随参数变化的梯度还会破坏固定总体条件。

## 2　三种极限不可混用

固定 $\alpha,\lambda>0$，令 $\Delta\to0$，$\beta=1-\Delta^2/\alpha$，$\phi=\Delta\sqrt\lambda+O(\Delta^3)$。使用慢时间 $s=n\Delta^2$。下面的二维布朗运动以实部、虚部为坐标。

**独立输入。** 令 $Z_n=e^{-in\phi}w_n$。每步噪声是确定性旋转后的实随机变量乘 $\Delta$，条件协方差的各向异性部分含 $e^{-2in\phi}$，有限慢时间上几何和乘 $\Delta^2$ 趋零。在有限 $2+\nu$ 阶矩下，Lindeberg 条件成立。初值收敛且独立于未来输入时，旋转坐标极限为

$$
dZ=-Z\,ds/(2\alpha)+\sqrt{S/2}\,dB_2,\qquad
dI=(S/2-I/\alpha)\,ds+\sqrt{SI}\,dB,\quad I=|Z|^2/2.
$$

**固定轮长的重排。** $n=m$ 时展开上式精确能量比，得到 $m(m+1)\lambda\Delta^2/12+O_m(\Delta^4)$。一级极限的随机项消失。若关心更小的涨落，令 $A=\rho e^{i\phi}$，在整轮边界研究

$$
Z_\ell=\Delta^{-1}e^{-i\ell m\phi}(w_{\ell m}-A^{\ell m}w_0).
$$

扣除的是精确确定性轨道。每轮创新在旋转前等于 $-\sum_{k=0}^{m-1}A^k\xi_{(\ell+1)m-1-k}$，常数项因零和消失，主项为 $-i\Delta\sqrt\lambda\sum k\xi$。由不放回抽样，$\operatorname{Var}(\sum k\xi)=m^2(m+1)S/12$。独立中心化的高阶余项累积方差为 $O_m(\Delta^2)$。每轮慢时长 $m\Delta^2$，再平均快相位，扩散系数变为 $\sqrt{\lambda m(m+1)S/24}$，阻尼仍为 $1/(2\alpha)$。这个结论针对缩放后的振幅偏差，不能用原能量差代替。

**轮长与快周期同阶。** 若 $m\Delta\to T>0$，不再按 $1/\Delta$ 放大坐标。设边际方差趋于 $S$，中心化有限总体一致有界。记 $\theta=T\sqrt\lambda$、$\Omega=m\phi$、$h=m\Delta^2$，$F(x)=e^{ix/2}\operatorname{sinc}(x/2)$，$\operatorname{sinc}(x)=\sin x/x$。每轮创新协方差的迹除以 $h$ 趋于

$$
S[1-|F(\theta)|^2].
$$

证明是用第一节的排列协方差，将 $g_k$ 的均值改成黎曼积分。若连同另一二次矩（复数的平方期望）一起看，除去轮与轮之间的旋转后，其极限系数为 $S[F(2\theta)-F(\theta)^2]$。轮间还要乘 $e^{-2i(\ell+1)\Omega}$。若 $2\Omega$ 到 $2\pi$ 整数倍的距离远大于 $h$，几何和使该项消失。若有符号偏差除以 $h$ 趋于 $\nu$，它仍乘 $e^{-i\nu s}$ 留在极限中。逐项揭示一个排列时，加权和的 Doob 鞅增量为当前中心化样本乘当前权重与后续平均权重之差，末项为零。增量有界，所以轮内未缩放加权和的四阶矩为 $O(m^2)$，轮创新四阶矩为 $O(h^2)$，足够验证独立轮阵列的 Lindeberg 条件。

在 $\theta=\pi,\ \Omega-\pi=o(h)$ 时，实二维扩散协方差为 $S\operatorname{diag}(1/2,1/2-4/\pi^2)$。相同能量的两个方向有不同二次变差，单独使用能量不闭合。取 $\alpha=T=1,\lambda=\pi^2,m=10^5$，$\Delta=1/m$ 时单位方差的复平方括号模为 0.405287，$\Delta=(1+m^{-1/2})/m$ 时仅为 0.000277。两列的 $m\Delta$ 都趋于 1。[checks.py](checks.py) 同时做小总体穷举和该轮间混叠核算。

在本次 ViT 启动设置中 $m(1-\beta_1)=22.5$，固定轮长的小量展开没有依据。以上讨论说明训练采样方式能改变有效激励。它不能把真实网络的重排噪声直接替换成某个白噪声系数。
