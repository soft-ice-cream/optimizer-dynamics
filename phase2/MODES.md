# 多方向激励与二阶矩引起的模态交换

本页承接[完整 AdamW 的平均方程](AVERAGING.md)。结果分三层。第一层是非共振、正曲率、多自由度下的局部极限。第二层是一对可用原始离散更新反驳的数值预言。第三层保留有限步长，给出无需随机平均的精确功率核算。

## 1　同样大小的力如何进入不同方向

令 $U(q)=q^\top Hq/2$，$H$ 为常对称正定矩阵，可以不与对角阵 $S$ 交换。设

$$
aS^{1/2}HS^{1/2}=U_m\operatorname{diag}(\omega_i^2)U_m^\top,\quad U_m=(u_1,\ldots,u_r),
$$

$$
Q=U_m^\top S^{-1/2}q,\quad P=U_m^\top S^{1/2}p,\quad
E_i=(P_i^2+\omega_i^2 Q_i^2)/2,\quad I_i=E_i/\omega_i .
$$

快流的质量归一化振型取决于 $v$。加性随机梯度在这些振型上的强度矩阵是

$$
N=U_m^\top S^{1/2}\Sigma S^{1/2}U_m .
$$

例如，沿单位方向 $e$ 施加方差为 $\sigma^2$ 的标量力。则第 $i$ 模态收到的平均注入是 $a^2\sigma^2 (u_i^\top S^{1/2}e)^2/2$。等范数的两个力，一个可以完全激起某模态，另一个在该模态上的投影可以为零。函数输出还需乘上这个模态的可观测程度。

在 $v_k,I_i$ 有正下界的紧域中，假设对所有整数向量 $0<\|l\|_1\le4$ 都有 $|l\cdot\omega(v)|\ge c_*>0$。其余条件见[标量定理](AVERAGING.md)。令 $s_k=\eta/(\sqrt{v_k}+\epsilon)$，$u_{ki}$ 为第 $i$ 振型的第 $k$ 分量，定义

$$
B_{ij}=\sum_k\frac{-s'_k}{2s_k^2}u_{ki}^2u_{kj}^2
=\sum_k\frac{u_{ki}^2u_{kj}^2}{4\eta\sqrt{v_k}}\ge0.
$$

则下述局部平均方程保留了第二矩对振型转动的反馈。

$$
\begin{aligned}
dv_k&=b\left(\Sigma_{kk}-v_k+
\sum_i\frac{u_{ki}^2\omega_i^2 E_i}{a^2s_k}\right)d\tau,\\
dI_i&=\left[-(a+d)I_i+\frac{a^2N_{ii}}{2\omega_i}+\mathcal C_i\right]d\tau+
a\sqrt{\frac{N_{ii}I_i}{\omega_i}}\,dB_i,\\
\mathcal C_i&=\frac b{a^2}\left[
\frac{B_{ii}\omega_i E_i^2}{2}
+\sum_{j\ne i}\frac{4B_{ij}\omega_i\omega_j^2 E_i E_j}{\omega_j^2-\omega_i^2}
\right].
\end{aligned}\tag{1}
$$

这里的布朗运动可取相互独立。$N$ 在原模态中可非对角，非共振平均使不同 $P_iP_j$ 的快平均为零。重频或共振时不能使用这个结论。

**每一对模态都可以单独核算能量去向。** 将 (1) 乘 $\omega_i$ 还原能量，另加 $I_i\,d\omega_i$。若 $\omega_i<\omega_j$，交叉项给低频模态增加

$$
\mathcal T_{ij}=
\frac{4b B_{ij}\omega_i^2\omega_j^2 E_iE_j}{a^2(\omega_j^2-\omega_i^2)}
$$

的慢时漂移，同时给高频模态减少同样多。若两振型在各参数坐标上支撑不重叠，则该项为零。正自项、耗散、注入与频率变化功都还在。只有交叉项逐对守恒。频差趋于零时的分母提示约化失效，不能推断真实传递量发散。

### 推导

固定物理 $q,p$，对 $v_k$ 求导。记 $L_{ij}=s'_k u_{ki}u_{kj}/(2s_k)$，$\Xi=U_m^\top\partial_k U_m$。对本征方程求导得

$$
\Xi_{ij}=\frac{\omega_i^2+\omega_j^2}{\omega_j^2-\omega_i^2}L_{ij}\quad(i\ne j),\qquad
\partial_k\log\omega_i=L_{ii},\quad
\partial_k Q=-(\Xi+L)Q,\quad\partial_kP=(L-\Xi)P .
$$

代入 $I_i$ 得

$$
\partial_k I_i=
L_{ii}\frac{P_i^2-\omega_i^2Q_i^2}{2\omega_i}
-\sum_{j\ne i}\frac{2\omega_iL_{ij}(P_iP_j+\omega_j^2 Q_iQ_j)}{\omega_j^2-\omega_i^2}.
$$

令 $z_k=(Hq)_k=\sum_i h_{ki}Q_i$，$h_{ki}=u_{ki}\omega_i^2/(a\sqrt{s_k})$。独立角平均下 $\langle\partial_k I_i\rangle=0$，但 $\langle(\partial_k I_i)z_k^2\rangle$ 一般非零。直接用正弦余弦积分可得

$$
\begin{aligned}
\langle(P_i^2-\omega_i^2Q_i^2)z_k^2\rangle&=-h_{ki}^2 E_i^2/\omega_i^2,\\
\langle P_iP_j z_k^2\rangle&=0\quad (i\ne j),\\
\langle Q_iQ_j z_k^2\rangle&=2 h_{ki}h_{kj} E_i E_j/(\omega_i^2\omega_j^2)\quad(i\ne j).
\end{aligned}
$$

因此 $b\sum_k\langle(\partial_k I_i)z_k^2\rangle=\mathcal C_i$。先平均 $v$ 会同时漏掉自项和交换项。固定 $v$ 时其余部分由标量推导逐模给出，离散修正的平均为零。在光滑测试函数上，局部生成元的相位依赖至多为四次三角多项式。每个非零 Fourier 系数除以 $i\,l\cdot\omega$，取负号即可构造有界校正函数。利用[标量证明](AVERAGING.md)中的停时紧性和局部唯一性，可得 (1)。这给出的是固定有限维的局部结果，未给出对数百万维统一的误差界。

## 2　回到神经网络的函数输出

设读出局部二次代价为 $q^\top Cq/2$，例如 $C=J^\top W J$，$J$ 为输出导数，$W$ 可取去均值投影或交叉熵对 logits 的曲率。此式针对局部波动代价，若一阶损失、平均轨迹变化或输出非线性明显，则总损失还需要这些项。轨道平均为

$$
\overline R=\sum_i r_i E_i,\qquad
r_i=\frac{u_i^\top S^{1/2}C S^{1/2}u_i}{2\omega_i^2}.
$$

故模态交换对该读出漂移的直接贡献是 $\sum_{\omega_i<\omega_j}(r_i-r_j)\mathcal T_{ij}$。取 $C=H$，所有 $r_i=1/(2a)$，交换项对当前平均训练二次损失的直接贡献为零。另一读出若更敏感于低频方向，交换会抬高它的代价。若更敏感于高频方向，符号反转。$r_i$ 自身随 $v$ 变化时还要加 $\sum_i E_i\,dr_i$。这给出辨别算法价值的一个必要步骤，先说明要改善什么函数量，再讨论应抑制哪个方向。

## 3　可以直接推翻的例子

**一个方向上升，另一个下降。** 取 $a=b=d=\eta=\epsilon=1$，$v=(1,9)$，$E_1=E_2=1/4$，

$$
H=\begin{pmatrix}3&-\sqrt2\\-\sqrt2&6\end{pmatrix},\qquad
\Sigma=\operatorname{diag}(1/4,15/2).
$$

此点 $S=\operatorname{diag}(1/2,1/4)$，$\omega=(1,\sqrt2)$，所有 $B_{ij}=1/12$，$N_{ii}=1$，$dv=0$。通常的注入和耗散恰好平衡。提前平均预测两项为零，完整平均预测自项 $(1,2)/384$ 加交换项 $(16,-16)/384$，即 **$(17,-14)/384$**。这是在给定慢状态和均匀初相下的瞬时条件漂移。

[checks.py](checks.py) 在每个相位取 24 个节点，噪声为两个独立等概率符号分别乘上 $1/2,\sqrt{7.5}$。执行原始的三变量一步更新，在新 $v^+$ 处重新分解振型，计算平均 $\Delta E_i/\delta^2$。这里没有把理论导数回填到更新中。

| $b$ | $\delta$ | 低频实算 | 高频实算 | 低频极限 | 高频极限 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.1 | 0.051519 | −0.016631 | 0.044271 | −0.036458 |
| 1 | 0.01 | 0.044343 | −0.036258 | 0.044271 | −0.036458 |
| 1 | 0.0001 | 0.044270834 | −0.036458316 | 0.044270833 | −0.036458333 |
| 0.01 | $\sqrt{0.1}$ | 0.089099 | 0.177145 | 0.000443 | −0.000365 |

最后一行只对齐 AdamW 常用的 $\beta_1=.9,\beta_2=.999$。其余参数仍是合成例。固定 $v$ 的同噪声基线为 $(.08875,.1775)$，所以反馈差仍为一正一负，但有限步本身的漂移压过了方向效应。详见 [signed_modes.csv](signed_modes.csv)。另一个非对角例见 [modes.csv](modes.csv)，直接对 $v$ 改变后的作用量做五点差分再积分，独立核对振型求导。

**频率不同也可能无法平均。** 换成

$$
H=\begin{pmatrix}10&-8\sqrt2\\-8\sqrt2&20\end{pmatrix},\qquad
v=(1,9),\quad E_1=E_2=1/2,\quad a=b=\eta=\epsilon=1 .
$$

取 $U_m=2^{-1/2}\begin{pmatrix}1&-1\\1&1\end{pmatrix}$，$\omega=(1,3)$。沿 $Q_1=\cos t,\ Q_2=\cos(3t+\psi)/3,\ P_i=\dot Q_i$ 在一个共同周期积分，$v$ 反馈给两作用量的额外漂移为 $((20-7\cos\psi)/192,\ \cos\psi/192)$。给定相同能量和 $v$，第二项能随相对相位变号。[limits.py](limits.py) 以三个相位独立核验。持续共振需要保留慢相位，不可将瞬时经过共振面直接当作持续共振。

## 4　有限步的精确替代量

无需尺度分离就能量出分母变化做的功。这里换回未缩放的一阶矩。对单步取标量动量保留率 $A$、$c=1-A$、统一衰减 $D$ 和步前、步后对角阵 $S,T$。令

$$
m^+=Am+c(Hq+\xi),\quad q^+=Dq-Tm^+,\qquad
F_S(q,m)=\tfrac12[cq^\top Hq+(A-D)q^\top m+c q^\top HS m+A m^\top S m].
$$

展开并消去 $THT$ 项，逐样本严格有

$$
\begin{aligned}
F_T(q^+,m^+)={}& AD F_S(q,m)
+\tfrac{cD}{2}\big[(A-D)q+2A S m+cSHq\big]^\top\xi+\tfrac{c^2D}{2}\xi^\top S\xi\\
&+\tfrac D2(Am+c\xi)^\top(T-S)m^+ .
\end{aligned}\tag{2}
$$

最后一项就是分母反馈相对于同输入、同更新、旧分母的额外功。$\xi$ 可以按残差 $g-Hq$ 定义，逐样本恒等式仍成立。若噪声条件均值为零，线性项的条件均值即为零。精确条件是线性项的系数向量与噪声条件均值正交。$F$ 正定要求每个 $\lambda_i\in\operatorname{spec}(S^{1/2}HS^{1/2})$ 满足 $(\sqrt D-\sqrt A)^2<c\lambda_i<(\sqrt D+\sqrt A)^2$，即复根区，直接检查每个二阶矩阵的行列式即可。区外用有符号二次型称呼更准确。

若使用偏差校正，取 $m=\hat m_{t-1}$，$c=(1-\beta_1)/(1-\beta_1^t)$，$S,T$ 分别用同一步的 $\eta_t$ 和 $\hat v_{t-1},\hat v_t$。本步前后必须用相同 $A,D,H$ 定义 $F$。跨步变化需另记度量差。若实际参数终值多了位移 $r$，例如分组权衰减或平移原点，把右端再加 $r^\top\nabla_q F_T(q^+,m^+)+c\,r^\top Hr/2$。恒等式在 [checks.py](checks.py) 中经 1000 组非交换矩阵检验。它提供有限步比较基线，尚未证明存在适合真实 ViT 的正定低维投影。
