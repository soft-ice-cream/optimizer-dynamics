# 和频、差频与短窗口学习收益

本节是这一阶段最值得进一步复查的理论结果。它把方向响应、二阶矩反馈、快慢分离和训练代价放在同一条推导里。文中“改善”只针对定理中的读出、时间窗与对照。所有频率均在快时间 $n\delta$ 下定义。

## 1　为何中间频率会改变能量平衡

沿用[多模态记号](MODES.md)。普通 AdamW 用 $g^{\odot 2}$ 更新 $v$。令

$$
z^+=(1-r)z+r g^{\odot 2},\qquad
v^+=(1-w)v+w z^+,\qquad
r=\kappa\delta,\qquad
w=\left(\frac1{b\delta^2}-\frac1r+1\right)^{-1}
$$

且 $\kappa>0$ 固定。这样两级指数核与原来单级核的平均年龄相同，$w=b\delta^2+O(\delta^3)$。为了单独检验相位机制，第一矩、学习率和梯度调用次数保持不变。若直接取 $w=b\delta^2$，主阶结论相同。

固定慢变量。每个坐标的动量 $p_k$ 是各模态正弦的线性组合，恢复力 $(Hq)_k$ 是对应余弦的组合。平方后，两者都含二倍频、差频和和频。动量平方中的差频与和频系数异号，恢复力平方中的两者同号。直接输入时，在总功中两部分相抵。中间滤波对差频的传递更强，使抵消不再完全。

在快时间下，$z$ 满足稳定的受迫方程 $\dot z=\kappa(f-z)$，其中 $f=(Hq)^{\odot 2}+\operatorname{diag}\Sigma$。其吸引解为

$$
Z(X)=\int_0^\infty\kappa e^{-\kappa t} f(\Phi_{-t}X)\,dt,\quad X=(q,p,v),
$$

$\Phi$ 是冻结 $v$ 的哈密顿快流。频率 $x$ 的传递函数为 $\kappa/(\kappa+i x)$。非共振环面上，这里要与之相乘的二次型只含余弦分量，故只需实部 $R(x)=\kappa^2/(\kappa^2+x^2)$。共振时这个简化可以失败。

**严格化。** 取与[多模态定理](MODES.md)相同的紧域、有界独立加性噪声、无四阶以内共振，$z_0$ 有界非负。写 $e=z-Z$，扩展快流的生成元为

$$
L=L_0+\kappa(f-z)\cdot\partial_z,\qquad Le=-\kappa e .
$$

对只依赖 $I,v$ 的光滑测试函数，条件生成元为 $B_*(X)+A(X)\cdot e+O(\delta)$，其中 $A=b\partial_v F$ 是固定 $q,p$ 时的全导数，$B_*$ 为已代入 $Z$ 的项。$B_*$ 仍至多四次谐波。设

$$
L_0\chi_0=\langle B_*\rangle-B_*,\qquad
U(X)=\int_0^\infty e^{-\kappa t}A(\Phi_tX)\,dt .
$$

由 $(\kappa-L_0)U=A$ 有 $L(U\cdot e)=-A\cdot e$。对 $F+\delta(\chi_0+U\cdot e)$ 展开，生成元为 $\langle B_*\rangle+O(\delta)$。$p,z$ 同用当前随机梯度，交叉二阶矩是 $O(\delta^2)$。主测试函数与 $z$ 无关，校正项前又有 $\delta$，所以没有漏掉同阶 Itô 项。初始 $z$ 可以取 $v_0$。常数依赖固定 $\kappa$ 和非共振间隔。这一证明没有把 $\kappa\to0$ 或 $\infty$ 和 $\delta\to0$ 随意交换。

## 2　作用量交换的修正

在[原方程 (1)](MODES.md)中，$v$ 漂移、能量扩散及通常的耗散与注入保持不变。令 $R_\pm=R(\omega_i\pm\omega_j)$。

* 自项乘 $R(2\omega_i)$。
* 方向 $i$ 从方向 $j$ 收到的交叉项乘

$$
f_{i\leftarrow j}=
\frac{(\omega_j+\omega_i)R_-+(\omega_j-\omega_i)R_+}{2\omega_j}.
$$

具体地，设 $h_{ki}=u_{ki}\omega_i^2/(a\sqrt{s_k})$，则对 $i\ne j$，

$$
\langle Q_iQ_j Z_k\rangle=
\frac{h_{ki}h_{kj}E_i E_j}{\omega_i^2\omega_j^2}(R_-+R_+),\qquad
\langle P_iP_j Z_k\rangle=
\frac{h_{ki}h_{kj}E_i E_j}{\omega_i\omega_j}(R_--R_+).
$$

这是将 $\cos\phi_i\cos\phi_j$ 和 $\sin\phi_i\sin\phi_j$ 展成和差频分别积分得到的。代入 $\partial_k I_i$ 即得上述乘子。反向乘子一般不同，甚至可能超过 1。

每一对相异模态相加，原来互相抵消的两项现在给出**额外的负功率**

$$
-\frac{2b}{a^2}B_{ij}\omega_i\omega_j E_i E_j (R_--R_+)\le0 .
$$

只有两个振型在 Adam 坐标中存在重叠且都有能量时才严格为负。同样的本征值若振型正好对齐坐标轴，则 $B_{ij}=0$。自项仍为正，总反馈未必为负。与普通 AdamW 比较，同一个慢态下，自项减少且交叉项总和非正，因此非零能量下总能量的瞬时平均漂移严格降低。它是相对基线的局部结论。

## 3　怎样保证每一个方向都不恶化

令 $x=\kappa^2,\ \Delta_{ij}=\omega_j^2-\omega_i^2$，

$$
D_{ij}=[x+(\omega_i-\omega_j)^2][x+(\omega_i+\omega_j)^2].
$$

把乘子合并可得 $f_{i\leftarrow j}-1=-\Delta_{ij}(x+\Delta_{ij})/D_{ij}$。因此方向 $i$ 的交叉能量漂移相对普通 AdamW 改变

$$
-\frac{4b B_{ij}\omega_i^2\omega_j^2 E_iE_j}{a^2 D_{ij}}(x+\Delta_{ij}).
$$

定义 $G=\max_{i\ne j:B_{ij}>0}|\omega_j^2-\omega_i^2|$，空集取 0。在给定非共振频谱和 $v$ 下，**对所有能量分配都不增加任一方向的平均能量漂移，当且仅当 $\kappa^2\ge G$**。充分性由上式与自项减少直接得到。必要性取超过该阈值的一对，令其余模态能量为零或足够小。若高频端能量远小于低频端，高频端的正交叉变化是一次量，能压过二次的负自项。这是漂移函数的点态结论，比较范围为可任意接近零的正能量。

$R_--R_+=4x\omega_i\omega_j/D_{ij}$ 在 $x=|\Delta_{ij}|$ 达到峰值，最大值为低频与高频之比。故在 $x\ge G>0$ 的约束内，同一个慢态、非零能量下，取 $x=G$ 使总漂移最小。此处最优性限于这个一参数家族和这个逐方向约束。[事前算例](BEAT_PLAN.md)两频率为 $1,\sqrt2$，所以 $\kappa=1$。

若只能知道全谱宽度，一个保守的局部取值是 $\kappa^2=\omega_{\max}^2-\omega_{\min}^2$。对应

$$
r=\sqrt{(1-\beta_1)(\lambda_{\max}-\lambda_{\min})},
\qquad \lambda\in\operatorname{spec}(S^{1/2}HS^{1/2}).
$$

这里只是给定局部正曲率谱时的换算。估谱有成本。若 $r\ge1$、谱未闭合或负曲率明显，直接裁剪没有相同保证。若存在密集近共振，误差常数可能很大。

## 4　从瞬时漂移到实际离散学习收益

这个结论需要比能量符号更强的条件。设固定有限维、全局正定二次训练势、同分布的有界独立零均值加性梯度误差，协方差固定为 $\Sigma$，$\epsilon>0$。两臂从固定的共同初态出发，各 $E_i,v_k>0$，初相任意，$z_0$ 有界且非负。初态附近有上文非共振间隔。取固定 $\kappa>0$，满足初始点的 $\kappa^2\ge G$。考察同样梯度预算的局部输出代价

$$
R(q)=q^\top Cq/2,\quad C\succeq0,\ C\ne0,\qquad
A_T^\delta=\frac{\delta^2}{T}\sum_{n<T/\delta^2}R(q_n).
$$

若 $C=H$，它是时间平均的训练二次损失。若 $C=J^\top WJ$，它描述线性读出误差或固定的二次近似。初始各模态能量都正。令 $\Delta$ 表示滤波减直接更新，$\overline R=\sum r_i E_i$ 如[多方向读出](MODES.md)。两臂在相同慢态下有相同的 $v$ 漂移与扩散，故

$$
\Delta\mathcal L\,\overline R(Y_0)=\sum_i r_i\,\Delta\mu_{E_i}(Y_0)<0,\qquad Y=(I,v).
$$

这还可以推进到离散风险。固定小的慢时窗口 $T$，在 $\delta\downarrow0$ 时

$$
\mathbb E[\Delta A_T^\delta]=\frac T2\Delta\mathcal L\,\overline R(Y_0)
+O\!\left(T^{3/2}+\delta/T+e^{-c/T}\right).\tag{1}
$$

因此先选充分小的 $T$ 再选充分小的 $\delta$，或直接取 $T=\delta^{1/3}$，可得**严格的期望平均二次读出改善**。这并不保证单个终点、全训练过程或准确率上升。

证明分三步。

1. 停在初态附近。慢变量单步条件漂移为 $O(\delta^2)$，有界鞅增量为 $O(\delta)$。对短窗口，Azuma 最大不等式给出退出概率 $O(e^{-c/T})$，期望最大位移 $O(\sqrt T)$。用第 1 节的校正于 $\overline R$，求和得 $\mathbb E\overline R(Y_n)-\overline R(Y_0)=n\delta^2\mathcal L\overline R(Y_0)+O(\delta+T^{3/2}+e^{-c/T})$。由此再做时间平均出现系数 $T/2$。
2. 真实 $R-\overline R$ 是二次零均角函数。解 $L_0\psi=R-\overline R$，有 $\mathbb E_n\Delta\psi=\delta(R-\overline R)+O(\delta^2)$。望远镜求和并除以窗口长度，增加 $O(\delta/T)$ 的误差。有限初相无需随机化。
3. 若只知局部模型，以上结论适用于停时或有界延拓。全局二次模型可消除停时。令 $\mathcal E=(a q^\top Hq+p^\top S p)/2$，$D=1-d\delta^2$，$S_+=S(v^+)$。配方有
$$
2\mathcal E^+=aD^2 q^\top Hq+(p^++a\delta DHq)^\top S_+(p^++a\delta DHq)
+a\delta^2(p^+)^\top S_+H S_+p^+-a^2\delta^2D^2 q^\top H S_+ Hq .
$$
由 $v^+\ge(1-O(\delta^2))v$ 可知 $S_+\preceq(1+C_0\delta^2)S$，且 $S\preceq(\eta/\epsilon)I$。代入 $p^+$ 得 $\mathcal E^+\le\mathcal E-a\delta p^\top S\xi+C_1\delta^2(1+\mathcal E)$。右边非负，平方并取条件期望，由零均值及有界方差得 $\mathbb E_n(\mathcal E^+)^2\le(1+C_2\delta^2)\mathcal E^2+C_2\delta^2$。离散 Gronwall 控制二阶矩。因 $R\le C_3\mathcal E$，Cauchy–Schwarz 使出域贡献仍为指数小量。这样得到 (1)。

## 5　独立检验与反例

[先验预测](BEAT_PLAN.md) · [完整模拟](beat.py) · [单步](beat_one.csv) · [累计损失](beat_path.csv) · [反例](edges.py)

用 [MODES 的平衡例](MODES.md)在物理坐标上对历史恢复力平方做因果卷积，再独立求 $\sum_k s'_k\langle p_k^2(Z_k-v_k)\rangle/2$。直接更新的漂移为 $+1/128$，$\kappa=1$ 的理论预言是 $-161/17280$，直接积分为 $-0.00931712963$。$\kappa=0.25,4$ 分别为 $-0.00369671,+0.00177841$。带入原始离散更新，$\kappa=1$ 时 $\delta=.1,.01,.001,.0001$ 得到 $+.0180884,-.0089731,-.0093067,-.0093163$。第一项仍反号，不能只选最细网格展示。

第二个检验关掉梯度噪声。全部滤波器从 $z_0=v_0$ 启动，初相取 $12\times12$ 网格，实际迭代到慢时 $1/4$。下表为相对直接更新的累计损失降幅。

| $\delta^{-1}$ | 慢平滑 | $\kappa=.25$ | $\kappa=1$ | $\kappa=4$ |
|---:|---:|---:|---:|---:|
| 32 | 0.9504% | 0.8760% | 0.5322% | 0.1583% |
| 128 | 0.6931% | 0.4851% | 0.4009% | 0.1334% |
| 512 | 0.4840% | 0.3038% | 0.3615% | 0.1262% |
| 独立积分的慢方程 | 0.1595% | 0.2334% | 0.3476% | 0.1236% |

$\kappa=1$ 的实际值趋近预言。**最细网格仍由慢平滑胜出。** 慢平滑的有效快时带宽 $\sqrt\delta$ 趋零很慢，初始层也存在，不能宣称中间频率法在有限计算量下最好。这里给出的比较是对同一基线的短窗收益。

两种足以推翻无条件推广的机制在 [edges.py](edges.py) 中直接计算。

* **共振。** 在 [1 比 3 的例子](MODES.md)中取 $P_1=\cos t,P_2=\cos(3t+\psi)$，$Q_i$ 取对应正弦除以频率。设 $\kappa=100$。用同一个快时间积分，$\psi=\pi/2,-\pi/2$ 时，滤波相对于直接更新的总反馈差分别为 $+0.00034285,-0.00132315$。两模能量完全相同。差频与低频模态的二倍频重合，滤波相移保留下来。即使带宽超过第 3 节的阈值也会失败。这是给定慢态的共振轨道，不代表一次经过共振面必产生持续反转。
* **批曲率。** 取 $a=b=\kappa=1,\ v=(1,1),\epsilon=1,\eta=2$，$U_m$ 为旋转 0.02 弧度的矩阵，$E=(.001,1)$。两批 Hessian 为 $U_m[\operatorname{diag}(1,2)\pm\left(\begin{smallmatrix}.5&.5\\.5&0\end{smallmatrix}\right)]U_m^\top$，等概率且各自正定。由均值曲率定义模态，平方梯度改用真实的条件二阶矩。在 $32\times32$ 角网格上对 $v$ 方向求数值导数，低频漂移差由固定曲率时的 $-2.50\,10^{-7}$ 变为 $+3.37\,10^{-7}$。其量级小，足以反驳逐模态符号无条件成立。尚未据此证明总损失必然变差。

下一步若继续研究真实神经网络，应直接估计有限步、保留批曲率与相位的输出响应。应先确定相位和选定模态可观测，再测试实际优化收益。
