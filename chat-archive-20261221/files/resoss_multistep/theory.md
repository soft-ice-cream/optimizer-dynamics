# 多步期望损失、相位平均与动量干预

2026 年 12 月 20 日 · [数值证据与复现](README.md)

目标是比较两个训练动作对同一未来任务的影响。先保留训练系统的离散时间结构，再判断哪些项可以做随机平均。全文用 $L$ 表示训练目标，$\ell$ 表示评价目标，可以取训练损失、留出损失或其他光滑函数。使用留出损失的公式用于解释，实际选择动作只读训练数据。

## 1　精确的有限步分解

以普通重球动量为例，写成

$$
z=(\theta,v),\qquad Pz=\theta,\qquad B=\begin{pmatrix}I\\I\end{pmatrix},\qquad
F(z)=\begin{pmatrix}\theta+\beta v-\eta\nabla L(\theta)\\
                      \beta v-\eta\nabla L(\theta)\end{pmatrix},
\qquad z_{j+1}=F(z_j)-\alpha\eta B\xi_j(\theta_j).
$$

$\xi_j$ 为批梯度减全梯度，给定过去条件均值为零，$\alpha$ 是调节随机激励的无量纲振幅。$\alpha=1$ 是原训练，$\alpha=0$ 是全批量轨迹。$\eta,\beta$ 先取固定参数。定义

$$
W_T(z)=\ell(Pz),\qquad W_j(z)=W_{j+1}(F(z)).
$$

即 $W_j$ 是从当前状态开始，余下各步使用全批量更新时的末端损失。对固定起点，若对沿途线段二次可微且下式可积，设 $d_j=\alpha\eta B\xi_j$，则有

$$
\begin{aligned}
\mathbb E\ell(\theta_T)-W_0(z_0)
 &=\sum_{j<T}\mathbb E[W_{j+1}(F(z_j)-d_j)-W_j(z_j)]\\
 &=\sum_{j<T}\mathbb E\int_0^1(1-s)
 d_j^\top\nabla^2 W_{j+1}(F(z_j)-s d_j)d_j\,ds .
\end{aligned}
$$

**推导。** 第一个等号是望远镜求和。第二个等号应用带积分余项的 Taylor 公式，一阶项的系数只依赖过去，与条件中心化的 $d_j$ 内积期望为零。余项保留实际随机轨迹与完整的未来非线性映射，没有假定高斯噪声。无放回重排下若对过去不再条件中心化，需要保留一阶项，不能直接使用等式的第二行。

对非负权重 $w_t$、$\sum w_t=1$ 的窗口目标 $\sum_{t=1}^T w_t\ell(\theta_t)$，分别对各时距用这个公式再加权即可。

**对动作选择的含义。** 设保留速度的动作为 K，在起点消去最大正曲率方向速度的动作为 R，定义 $D_T=\mathbb E[\ell_K-\ell_R\mid z_0]$。上述等式应用两次得到 $D_T=D_T^{(0)}+N_K-N_R$。即使噪声对两个动作的绝对损失都影响很大，只要 $N_K$ 与 $N_R$ 接近，就不容易改变最优动作。只在随机修正能改变损失差的符号时，二选一决策才可能从它获益。

## 2　弱激励下的二阶响应

设 $\bar z_{j+1}=F(\bar z_j)$，$C(\theta)=\mathbb E[\xi_j\xi_j^\top\mid \theta]$。对固定有限 $T$，若数据独立有放回抽样，在相关轨迹的邻域中 $W_j$ 三阶导数有界，批梯度和导数有足够的矩及光滑性，例如有限数据集、光滑损失、轨迹统一落在紧集，便可将上式的曲率和协方差替换到无噪轨迹上，得到

$$
\boxed{
\mathbb E\ell(\theta_T)=\ell(\bar\theta_T)+
\frac{\alpha^2\eta^2}{2}\sum_{j<T}
\operatorname{tr}\!\left(B^\top K_{j+1}B\, C(\bar\theta_j)\right)
+O_T(\alpha^3) .}
$$

其中 $K_j=\nabla^2 W_j(\bar z_j)$。有限步 Lipschitz 递推给出 $z_j-\bar z_j=O_T(\alpha)$ 的相应矩界，因此该替换给原本二阶的项再增加一阶误差。余项常数可随时距和局部放大率迅速增长。对较长窗口和 $\alpha=1$ 不能默认误差很小。

令 $p_j=\nabla W_j(\bar z_j)$，$A_j=DF(\bar z_j)$。链式法则给出

$$
\begin{aligned}
p_T&=P^\top\nabla\ell(\bar\theta_T),\qquad K_T=P^\top\nabla^2\ell(\bar\theta_T)P,\\
p_j&=A_j^\top p_{j+1},\\
K_j&=A_j^\top K_{j+1}A_j
-\eta P^\top\big[\nabla^3 L(\bar\theta_j)[B^\top p_{j+1}]\big]P.
\end{aligned}
$$

方括号表示将三阶张量的一个指标与向量收缩。因而给一个随机激励方向 $u$ 加权的量是 $u^\top B^\top K_{j+1}Bu$。只在单步等特例中才退化为末端任务在下一点的局部曲率。即使训练 Hessian 的最大特征值很大，这个方向传到未来以后也可能已衰减或与任务无关。

### 等价的前向算法

写 $z_j(\alpha)=\bar z_j+\alpha u_j+\alpha^2 w_j+O_T(\alpha^3)$，两项初始为零，逐个批次传播

$$
\begin{aligned}
u_{j+1}&=A_j u_j-\eta B \xi_j(\bar\theta_j),\\
w_{j+1}&=A_j w_j+\tfrac12 D^2F(\bar z_j)[u_j,u_j]
-\eta B\,D\xi_j(\bar\theta_j)P u_j.
\end{aligned}
$$

末端期望的二阶系数分为

$$
\underbrace{\nabla\ell(\bar\theta_T)^\top P\,\mathbb E w_T}_{\text{平均位置移动}}
+\underbrace{\tfrac12\mathbb E (Pu_T)^\top \nabla^2\ell(\bar\theta_T)Pu_T}_{\text{状态方差贡献}} .
$$

批次导数和梯度来自同一批。独立抽样下本步 $D\xi_j$ 对过去条件中心化，其与旧 $u_j$ 的乘积在取均值后为零。具体分支的系数仍须保留它。前向展开中的 $D^2F$ 正是反向展开中的三阶导数项。[response.py](response.py)用网络逐层多项式系数计算上述两项，并对完整训练交叉熵做方向差分检查。

### 反例一　忽略平均位置移动可以连符号都判错

令 $L(x)=x^4/36+x^3/6+x^2/2+3x/2$，有 $L''(x)=(x+3/2)^2/3+1/4$，是强凸函数。令批损失为 $L(x)\pm\alpha x$，独立等概率，$\eta=1,\beta=1/2,x_0=0,v_0=3$。取 $\ell=L$，有

$$
x_1=-\alpha \xi_0,\quad
x_2=-3/2-\alpha(\xi_0/2+\xi_1)-\alpha^2/2+\alpha^3\xi_0/9,\qquad \xi_j=\pm1.
$$

在 $-3/2$ 处，$L'=3/4,L''=1/4$。方差项为 $+5\alpha^2/32$，平均位置移动项为 $-3\alpha^2/8$。利用分布对称性，实际期望损失变化为 $-7\alpha^2/32+O(\alpha^4)$。单步的凸性结论不能逐步直接相加。该例只说明符号可能翻转。

## 3　冻结二次模型中的精确多步递推

在检查点取 $d$ 个 Hessian 正交特征向量为基，$x$ 为从检查点起算的投影位移，$v$ 为投影速度。把训练损失近似为 $g^\top x+x^\top \Lambda x/2$ 加常数。每个样本的投影梯度与 Hessian 分别为 $g_i,H_i$。定义中心化矩阵

$$
R_i=[H_i-\Lambda,\quad g_i-g],\qquad \tilde z=(x,v,1),\qquad J\tilde z=(x,1).
$$

记 $A$ 为增广全批量仿射更新矩阵，$B_0=(I,I,0)^\top$ 表示将同一扰动加入位移和速度且不改常数项。则 $\tilde z^+=(A-\eta B_0\bar R_{\rm batch} J)\tilde z$。每次独立有放回抽样 $b$ 个样本时，对 $M=\mathbb E[\tilde z\tilde z^\top]$ 条件展开，有

$$
\boxed{M^+=A M A^\top+
\frac{\eta^2}{b} B_0\mathbb E_i[R_i\,J M J^\top R_i^\top]B_0^\top .}
$$

线性项由中心化消失，二次项中的不同样本交叉项由独立性消失。对确定性二次评价函数 $\tilde z^\top W\tilde z$，期望为 $\operatorname{tr}(WM)$。同一递推对 $M_K-M_R$ 成立，可直接传播两种动作的损失差。交叉块保留了同批梯度和曲率的相关性。对真实非线性网络，代价是冻结展开点、截断模态和省略更高阶项。

**精确抵消。** 若所有批次只有同分布加性噪声，上式随机修正仅取决于 $M$ 最后一个对角元。两动作这一元素都为 1，差值为零。故二次模型内两动作期望损失差与全批量过程完全一致。这对任意有限步和任意确定性二次评价函数成立，前提是两个动作仅改初态，随后的线性动力学和噪声协方差相同。若动作持续改变学习率、批大小或投影矩阵，结论就不再自动成立。

### 随机曲率的稳定性边界

单模态取 $a=1+\beta-\eta\lambda$，$U$ 为批次曲率方差。齐次二阶矩 $(\mathbb E x_t^2,\mathbb E x_t x_{t-1},\mathbb E x_{t-1}^2)$ 的转移为

$$
M_2=\begin{pmatrix}
a^2+\eta^2U&-2a\beta&\beta^2\\
a&-\beta&0\\
1&0&0
\end{pmatrix}.
$$

在 $0<\beta<1,\ |a|<1+\beta$ 的确定性稳定区间，其均方指数稳定条件为
$$
\eta^2U<\frac{(1-\beta)((1+\beta)^2-a^2)}{1+\beta}.
$$
可由无乘性扰动的冲激响应 $h_0=1,h_{-1}=0,h_{t+1}=a h_t-\beta h_{t-1}$ 推出。平方求和及与上一步相乘求和给 $\sum_{t\ge0} h_t^2=(1+\beta)/[(1-\beta)((1+\beta)^2-a^2)]$。独立中心化乘性扰动将均方响应写成初态项加非负卷积，核为 $\eta^2U h_j^2$，滞后一拍。核总质量小于 1 时，因 $h_j$ 指数衰减，也可取稍大的指数权重使质量仍小于 1，故响应指数衰减。质量至少为 1 时对非零的可观测初态项，求和与有限总响应矛盾。这个边界属于冻结模型，不能对原网络作失稳保证。

## 4　何时可以平均掉相位

朱位秋等人的随机平均思想强调根据快轨道和共振结构选择慢变量。这里针对有限步任务，先研究最简单能精确求解的情况。取一个正曲率模态的坐标以二次极小点为原点，评价 $\ell(x)=\lambda x^2/2$，只含加性噪声。两动作有相同的 $x_0=x$ 与不同的 $x_{-1}=y$。令

$$
\Delta=\beta-a^2/4>0,\quad \cos\phi=\frac{a}{2\sqrt{\beta}},\quad
c_y=x-\mathrm i\frac{a x/2-\beta y}{\sqrt{\Delta}},\qquad
Q_y=x^2-a x y+\beta y^2.
$$

直接代入可得无噪声解 $x_t=\beta^{t/2}\operatorname{Re}(c_y e^{\mathrm i t\phi})$，且 $|c_y|^2=\beta Q_y/\Delta$。由上节抵消结论，任意加权时间窗的动作损失差严格满足

$$
\begin{aligned}
D_w&=D_{\rm av}+\frac{\lambda}{4}
\operatorname{Re}\left[(c_K^2-c_R^2)\sum_t w_t\beta^t e^{2\mathrm i t\phi}\right],\\
D_{\rm av}&=\frac{\lambda}{4}(|c_K|^2-|c_R|^2)\sum_t w_t\beta^t,\\
|D_w-D_{\rm av}|&\le
\frac{\lambda}{4}|c_K^2-c_R^2|
\left|\sum_t w_t\beta^t e^{2\mathrm i t\phi}\right|=:B_w .
\end{aligned}
$$

**决策判据。** 若 $|D_{\rm av}|> B_w$，保留或平均初相得到相同的最优二选一动作。若不满足，不能推断两动作必有差异。若用近似损失差做决策，选错带来的条件额外损失至多为 $|D_w-D_{\rm av}|$，因为符号相反时真实差的绝对值不超过二者的距离。

这个上界只含局部二次模型内部的平均误差。若实际网络相对这个模型的误差有独立上界 $R_w$，需要更强的 $|D_{\rm av}|>B_w+R_w$ 才能把方向保证传到网络。本次没有获得普遍的 $R_w$。

- 单个末端时刻的相对谐波衰减因子 $|\sum w_t\beta^t e^{2\mathrm i t\phi}|/\sum w_t\beta^t$ 恒为 1。振荡经过很多圈不自动消除这个末端相位。阻尼仍会缩小绝对幅值。
- 从 1 到 $T$ 的等权窗口相应因子为 $\frac{1-\beta}{1-\beta^T}\left|\frac{1-(\beta e^{2\mathrm i\phi})^T}{1-\beta e^{2\mathrm i\phi}}\right|$。相位接近 0 或 $\pi$ 时，采样后的抵消可能很弱。固定阻尼下任意延长窗口也不保证这个相对量趋零。
- 若多个模态由同一动量系数衰减，评价函数的非对角二次项 $x_i x_j$ 将出现 $\phi_i-\phi_j$ 和 $\phi_i+\phi_j$，相应的窗口频率因子应替换为这些组合频率。相对相位在离散频率接近 $2\pi$ 的整数倍时可能长期保留。对角二次训练损失不自动产生这些交叉项，要看耦合和评价权重。这是向朱位秋内共振理论靠拢的可能位置，当前没有实证证明其算法优势。

### 反例二　降低能量未必降低指定时刻损失

取 $\lambda=1,\eta=.5,\beta=.9,x=1$。K 取原速度 $.5$，即 $y=.5$，R 取零速度，即 $y=1$。两初态能量分别为 .525 和 .5，R 更小。第 1 步的损失差为 $+.32625$，第 3 步为 $-.2344455$。在这两个时刻，单纯能量平均都建议 R。加性噪声的公共方差不改变反例。

## 5　信息的价值与动作的价值

状态信息为 $S$，动作差 $\delta(S)=\mathbb E[Y_K-Y_R\mid S]$。在给定两个动作、风险中性、不计控制成本时，理想状态决策相对最佳固定动作的改进为

$$
V(S)=\mathbb E[\delta(S)_+]-(\mathbb E\delta(S))_+
=\tfrac12(\mathbb E|\delta(S)|-|\mathbb E\delta(S)|).
$$

对更粗信息 $G$，将最后一项替换成 $\mathbb E|\mathbb E[\delta(S)\mid G]|$ 即得额外信息价值。只有动作次序发生改变时才有增量。这里允许决策规则看到理想条件期望，不代表这种信息能从训练数据无成本获得。

**有限分支的偏差控制。** 每个检查点把 128 个同批次配对损失差分成独立两半，均值为 $d_A,d_B$。相对固定 R，理想改进为 $(-\delta)_+$。交叉选择评估量和复用样本的乐观量为

$$
l=-\tfrac12\big[1_{d_A<0}d_B+1_{d_B<0}d_A\big],\quad
u=\left(-\frac{d_A+d_B}{2}\right)_+.
$$

条件于检查点，交叉两半独立，所以 $\mathbb E l\le(-\delta)_+$。Jensen 不等式给出 $(-\delta)_+\le\mathbb E u$。按组先平均配对差再算相同统计量，记为 $l_G,u_G$。检查点分布固定时，$l_S-u_G$ 和 $u_S-l_G$ 的**期望**分别不高于和不低于可用额外收益。样本数值不构成置信区间。本文一律在每个动作的多次未来中先取均值，避免假定能预知单条未来噪声。

## 6　与已有工作的关系

- [朱位秋 1995 年《拟 Hamilton 系统的随机平均》](https://www.sciengine.com/doi/pdf/011574ec04624880b40983f8cba6c7d8#page=9)提出按系统可积性、共振等结构选择慢变量。[朱位秋等的综述](https://pubs.cstam.org.cn/article/doi/10.6052/1000-0992-2002-029)还涉及稳定性、首越和控制。本文从任务损失检查舍弃相位的代价。
- [Velikanov 等的命题 1](https://arxiv.org/pdf/2206.11124#page=3)已在小批量线性平方损失学习中研究动量和随机曲率的联合矩递推。[Liu 等，ICML 2021](https://proceedings.mlr.press/v139/liu21ad.html)讨论有限学习率下的离散波动，[Mulayoff 与 Michaeli，COLT 2024](https://proceedings.mlr.press/v247/mulayoff24a.html)分析 SGD 的均方稳定性。一般的二阶矩传播和随机平均均不主张首创。
- 这里检查的是如何将平均误差、局部建模误差、两动作能实现的收益和真实分类效果分别量化。尚未验证文献新颖性达到投稿要求。
