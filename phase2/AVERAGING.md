# 直接从 AdamW 得到随机振动方程

这一步回答最重要的问题。神经网络 $f_\theta$ 给出观测和损失，优化器给出状态演化。寻找哈密顿结构的对象是训练增量的主阶向量场。我们不要求网络本身是哈密顿量，不需要把低秩、稀疏或正交完备当作前提。

[朱位秋的受激耗散哈密顿系统综述](https://doi.org/10.1177/136943329900200302)和[M. L. Deng 与朱位秋的拟可积系统随机平均工作](https://www.sciencedirect.com/science/article/abs/pii/S0022460X07003471)提示应先找守恒量和快轨道，再对扰动的联合生成元做平均。后者研究多自由度系统的宽带外激励和参激励。以下从离散优化器重新推导，激励假设及极限由本问题决定。已有[三变量 AdamW 扩散近似](https://arxiv.org/html/2411.15958v2#S3.SS2)和[自适应优化器 SDE](https://papers.neurips.cc/paper_files/paper/2022/file/32ac710102f0620d0f28d5d05a44fe08-Paper-Conference.pdf)使用其他缩放。这里固定学习率、同时放慢两个矩，不能把另一极限的有限时间误差直接外推到这里。

## 1　这个力学系统从哪里来

从光滑训练损失 $U(q)$ 出发。$q$ 是参数坐标，二次特例把极小点与权衰减中心取在同一原点。若围绕非零极小点平移，权衰减还会有常向量项。各坐标自适应预条件为 $S(v)=\operatorname{diag}(\eta/(\sqrt{v_k}+\epsilon))$。先限定成熟的矩更新、固定 $\eta>0$、统一解耦权衰减。设

$$
1-\beta_1=a\delta^2,\qquad 1-\beta_2=b\delta^2,\qquad
\eta\,\mathrm{wd}=d\delta^2,\qquad p=-m/\delta .
$$

$a,b>0,\ d\ge0$ 固定，$\delta\downarrow0$。这要求初始 $m=O(\delta)$，$v$ 远离零。以下定理用无偏差校正的成熟递推。若从有偏差校正的第 $k_0$ 步开始，需要另外控制校正误差，不能把第 32 步称为成熟极限。一个保守充分条件是两矩的 $\beta_i^{k_0}=o(\delta)$，使直接的一步误差为 $o(\delta^2)$。各步用 $g=\nabla U(q)+\xi$，$\xi$ 为独立同分布、有界、零均值、协方差 $\Sigma$ 的新输入，与过去独立。此假设描述局部加性激励。实际小批量的曲率噪声、重排和数据增强须另行检验。

令 $h=\delta^2$，上标 $+$ 表一步。下面三式是坐标替换后的**精确离散递推**。

$$
\begin{aligned}
p^+&=(1-ah)p-a\delta g,\\
v^+&=v+bh(g^{\odot 2}-v),\\
q^+&=(1-dh)q+\delta S(v^+)p^+ .
\end{aligned}
$$

在快时间 $t=n\delta$，单位时间内中心化冲量的总方差是 $O(\delta)$，耗散和第二矩的漂移是 $O(\delta)$。局部化后，主阶快运动自动满足

$$
\dot q=S(v)p,\qquad \dot p=-a\nabla U(q),\qquad
\mathcal H(q,p;v)=aU(q)+\tfrac12p^\top S(v)p .
$$

质量矩阵是 $S^{-1}$。在慢时间 $\tau=nh$ 上，阻尼、二阶矩变化和随机扩散同阶。此时可以在一圈快运动内视 $v$ 为参数，但在慢方程中必须保留 $v$ 的变化以及它与相位的关系。这一步刻画朱位秋理论能自然进入的一个区间。即使快时间有哈密顿结构，多自由度下也不自动可积。正定二次势提供一族可积快系统，一维正则闭轨则允许真正非线性的势。

## 2　一个方向上的联合平均定理

令 $U=\lambda q^2/2,\ \lambda>0$，$\Sigma=\sigma^2$，$S=S(v)$，$E=(a\lambda q^2+Sp^2)/2$。在 $E,v$ 初始为正、与新输入独立并收敛且远离边界时，线性插值的慢变量局部弱收敛到下式。可先在 $E,v$ 正且有界的紧子域上理解，停在离域前。

$$
\begin{aligned}
dv&=b(\lambda E/a+\sigma^2-v)\,d\tau,\\
dE&=\left[-(a+d)E+\frac{a^2 S\sigma^2}{2}
+\frac{b S'}{2 S}\left((\sigma^2-v)E+\frac{\lambda E^2}{2a}\right)\right]d\tau
+a\sigma\sqrt{S E}\,dB_\tau .
\end{aligned}\tag{1}
$$

这是二元扩散。即使 $v$ 没有直接布朗项，它也受随机能量驱动。右边的 $E$ 是当前能量。含噪时把 $E,v$ 换成各自的期望通常不能得到均值方程。

**证明的第一步是保留离散步的二次项。** 记 $c=a\lambda$。展开可得 $\Delta E=-a\delta Sp\,\xi+O(h)$，条件二阶矩除以 $h$ 为 $a^2 S^2p^2\sigma^2+O(\delta)$。条件均值除以 $h$ 为

$$
-cdq^2-aSp^2+\frac{a^2S\sigma^2}{2}
+\frac{cS}{2}(Sp^2-cq^2)
+\frac{bS'}{2}p^2(\lambda^2q^2+\sigma^2-v)+O(\delta).
$$

其中 $cS(Sp^2-cq^2)/2$ 同时包含先更新动量带来的位移项及能量的二次增量。只把原递推改写为连续微分、遗漏二次增量会使阻尼出错。$\Delta v=O(h)$，交叉二次变差及 $v$ 自身二次变差在此尺度都消失。

**第二步是沿椭圆取时间平均。** 写 $q=\sqrt{2E/c}\cos\phi,\ p=-\sqrt{2E/S}\sin\phi,\ \omega=\sqrt{cS}$。由快流 $\dot\phi=\omega$ 有

$$
\langle q^2\rangle=E/c,\quad
\langle p^2\rangle=E/S,\quad
\langle p^2q^2\rangle=E^2/(2cS).
$$

离散二次项平均为零。最后一个等式中的 $1/2$ 对结果有决定作用。若先把 $g^2$ 替成轨道均值，再代入 $\Delta E$，将漏掉

$$
P(E,v)=\frac{bS'}{2}\operatorname{Cov}_\phi(p^2,\lambda^2 q^2)
=-\frac{b S'\lambda E^2}{4aS}>0 .\tag{2}
$$

力学含义很具体。离开平衡点最远时，恢复力大，速度小。梯度平方此时使 $v$ 增大，因而 $S$ 减小，但乘上的 $p^2$ 很小。靠近平衡点时正好相反。两段功率不能用各自平均值的乘积抵消。这里的正号是相对于提前平均所得漂移的差，不能据此判定总能量增长。

**第三步是控制平均误差。** 对光滑紧支测试函数 $f(E,v)$，记原链生成元为 $G_\delta f=h^{-1}\mathbb E_n\Delta f=F_f(E,v,\phi)+O(\delta)$，其中 $F_f$ 由前述两个条件矩及 $v$ 漂移给出。解周期方程

$$
\omega\partial_\phi\chi=\langle F_f\rangle-F_f,\qquad \langle\chi\rangle=0.
$$

右端零均值，直接积分即可。在上述紧域上校正函数及所需导数有界。一步 Taylor 展开有 $G_\delta(f+\delta\chi)=\langle F_f\rangle+O(\delta)$。慢变量的条件漂移与二阶矩均为 $O(h)$，跳幅为 $O(\delta)$。分解为有界漂移与鞅，停时增量满足紧性条件。任一极限解平均鞅问题，正域上的系数局部 Lipschitz，局部唯一。由此得到 (1)。这里无需假定每一步的相位独立或均匀。

对固定有限 $T$，标量二次势还可消除局部停时。$v\ge v_0e^{-bT}$，$-vS'/S\le1/2$，因而 $E+v$ 的漂移至多是 $C_T(1+E+v)$。先停在 $E+v=R$ 或 $E=\varepsilon_0$，Gronwall 控制上端退出概率。Itô 公式给出

$$
\mu_{\log E}=-(a+d)+\frac{bS'}{2S}(\sigma^2-v+\lambda E/(2a)).
$$

在上端未退出时其下界为 $-C_{R,T}$。故先从下端退出的概率至多为 $[\log(R/E_0)+C_{R,T}T]/\log(R/\varepsilon_0)$。先令 $\varepsilon_0\downarrow0$，再令 $R\uparrow\infty$。用嵌套连续停域的局部收敛即可延拓。此论证不给出无限时间稳态交换，也不声称未截断离散代价的期望自动收敛。

## 3　作用量与非线性单井

二次势的作用量为 $I=E/\omega$。用 $v$ 有限变差得到

$$
dI=\left[-(a+d)I+\frac{a^2 S\sigma^2}{2\omega}
+\frac{P(E,v)}{\omega}\right]d\tau
+a\sigma\sqrt{\frac{SI}{\omega}}\,dB .
$$

这说明即使把慢变频率引起的能量变化扣掉，关联项仍在。更一般地，固定 $v$ 时若 $U$ 是足够光滑的单井势，在无临界点的紧正则闭轨族上令

$$
I(E,v)=\frac1{2\pi}\oint p\,dq,\qquad
I_E=1/\omega,\qquad I_v=-S'\langle p^2\rangle/(2\omega).
$$

尖括号指一圈的**时间**平均。由 $\langle a qU'\rangle=S\langle p^2\rangle=\omega I$ 及 $d(U'p)/dt=SU''p^2-aU'^2$，相同的生成元论证给出

$$
\begin{aligned}
dI={}&\left[-(a+d)I+\frac{bS'}{2\omega}\operatorname{Cov}_{\rm orbit}(p^2,U'^2)
+\frac{a^2\sigma^2 S}{2}\partial_I(I/\omega)\right]d\tau
+a\sigma\sqrt{SI/\omega}\,dB,\\
dv={}&b(\langle U'^2\rangle+\sigma^2-v)d\tau .
\end{aligned}\tag{3}
$$

这里 $\partial_I$ 固定 $v$。噪声项中的导数来自 $I_E+I I_{EE}/I_E=\partial_I(I/\omega)$。闭轨时间积分可直接构造上一节的周期校正。

对严格凸单井，给定 $U=u$，两侧位置 $q_\pm$ 在一圈中的时间权重正比于 $1/|U'(q_\pm)|$。所以 $U'^2$ 的条件均值等于两侧斜率绝对值的乘积，随 $u$ 增大。$p^2=2(E-au)/S$ 却严格减小。协方差为负，因而 (3) 中的第二项为正。这给出了超出线性弹簧的自然适用范围。鞍点、分离轨道、噪声随状态改变时需重做。

**一个不拟合任何系数的检验。** 若 $U=\kappa |q|^n/n$，$n$ 为不小于 2 的偶数，$\epsilon=\sigma=0$，则 $x=aU/E$ 按时间服从 $\mathrm{Beta}(1/n,1/2)$。由 $p^2\propto1-x$、$U'^2\propto x^{2-2/n}$ 可积得

$$
\operatorname{Cov}(p^2,U'^2)=-\frac{4(n-1)}{5n-2}\langle p^2\rangle\langle U'^2\rangle.
$$

把 $I\propto E^{(n+2)/(2n)} S^{-1/2}$ 和 $S=\eta/\sqrt v$ 代回 (3)，得到

$$
\frac{d}{d\tau}\log\left(E^{(n+2)/(2n)}v^{(n+2)/(4(5n-2))}\right)
=-(a+d)+\frac{b(n-1)}{5n-2}.
$$

对应二次势是 $Ev^{1/8}$，四次势是 $E^{3/4}v^{1/12}$。这个加权量的符号判据只适用于上述极限，不能当作实际 AdamW 的失稳阈值。

[多模态、共振及输出权重](MODES.md) · [改动、严格收益范围与反例](FILTER.md) · [真实 ViT 的有限步起点](THEORY.md)
