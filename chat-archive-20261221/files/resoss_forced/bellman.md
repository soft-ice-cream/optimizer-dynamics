# 附录　根据第八步训练损失选择锚点系数

[试验方案](control_plan.md)比较两种信息条件。开环策略在起点排好全部系数，因果策略可观察已经实现的训练轨迹，再决定当前系数。二者均须在抽取当前批次之前作决定。下文以固定初态为条件，允许任意实数系数，要求相关二阶矩有限。

## 1　同批控制变量

在锚点 $\theta_0$ 冻结输出切线与损失曲率，令样本梯度为 $h_i+H_i x$，其中 $x=\theta-\theta_0$，$H_i$ 为对称半正定矩阵。记 $g=\mathbb E_i h_i$、$H=\mathbb E_i H_i$、$u_i=h_i-g$、$\Delta_i=H_i-H$，$\mathbb E_i$ 表示训练集均匀平均。每步新抽 $b$ 个独立有放回样本，下标 $B$ 表示批均值。用精确锚点梯度 $g$ 构造

$$
\widehat g_t=h_B+H_B x_t-k_t(h_B-g)
=g+Hx_t+(1-k_t)u_B+\Delta_B x_t .
$$

同一批次用于两个位置，故 $u_B$ 与 $\Delta_B$ 可能相关。给定抽批前历史，最后两项的条件均值仍为零。$k=1$ 对应 [Johnson 与 Zhang 的 SVRG 估计量](https://proceedings.neurips.cc/paper_files/paper/2013/file/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Paper.pdf#page=4)。[Yin 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/82c4ad0c3d3d4898a77be5df7b2ede3a-Paper-Conference.pdf#page=4)已研究控制变量系数和即时方差。这里考察一个标量系数对未来任务损失的影响。

令 $s_t=[x_t^\top,x_{t-1}^\top]^\top$，$x_0=0$，$x_{-1}$ 为进入窗口的速度的相反数。$P$ 是含步长的固定预条件器。定义

$$
A=\begin{pmatrix}(1+\beta)I-PH&-\beta I\\I&0\end{pmatrix},
\quad E=[I,0],\quad G=\begin{pmatrix}P\\0\end{pmatrix}.
$$

则 $s_{t+1}=As_t-Gg-G[(1-k_t)u_B+\Delta_B x_t]$。所有允许的策略共用同一均值路径 $\mu_{t+1}=A\mu_t-Gg$，记 $m_t=E\mu_t$。目标为 $J=\mathbb E[\ell_0+g^\top x_T+x_T^\top Hx_T/2]$，$T=8$。用 $m_T$ 替代 $x_T$ 得到 $J_{\rm det}$。

## 2　未来响应如何进入控制系数

对于任意 $D\succeq0$，定义

$$
a(D)=\frac{\mathbb E_i u_i^\top D u_i}{b},\qquad
d(D)=\frac{\mathbb E_i\Delta_i D u_i}{b},\qquad
\mathcal N(D)=\frac{\mathbb E_i\Delta_i D\Delta_i}{b}.
$$

独立抽样使不同抽次的中心化交叉项期望为零。当前噪声在度量 $D$ 下的条件二阶矩为

$$
f_D(x,k)=a(D)(1-k)^2+2(1-k)d(D)^\top x+x^\top\mathcal N(D)x .
$$

若 $a>0$，配方得到

$$
k_D(x)=1+\frac{d^\top x}{a},\qquad
f_D(x,k)=x^\top(\mathcal N(D)-dd^\top/a)x+a[k-k_D(x)]^2 .
$$

括号内矩阵半正定，因为它给出对所有 $x$ 都非负的最小二阶矩。若 $a=0$，则 $D^{1/2}u_i=0$ 对所有样本成立，故 $d=0$。此时取 $k_D=1$，含 $dd^\top/a$ 的项约定为零。若独立重抽锚点批次，交叉项会消失，单位系数也会失去相同的降噪意义。

## 3　开环最优与精确遗憾

取 $R_T^{\rm ol}=E^\top HE/2$，从 $t=T-1$ 反推至 $0$，

$$
D_t^{\rm ol}=G^\top R_{t+1}^{\rm ol}G,\qquad
R_t^{\rm ol}=A^\top R_{t+1}^{\rm ol}A+E^\top\mathcal N(D_t^{\rm ol})E .
$$

**证明。** 令 $\Sigma_t=\operatorname{Cov}(s_t)$。对预定 $k_t$，将 $x_t=m_t+(x_t-m_t)$ 代入条件二阶矩并取期望。由当前批次与历史独立，

$$
\operatorname{tr}(R_{t+1}^{\rm ol}\Sigma_{t+1})
=\operatorname{tr}(R_t^{\rm ol}\Sigma_t)+f_{D_t^{\rm ol}}(m_t,k_t).
$$

对时间求和，$\Sigma_0=0$，左端末项即 $J-J_{\rm det}$。于是 $J=J_{\rm det}+\sum_t f_{D_t^{\rm ol}}(m_t,k_t)$。每一项只含当前系数，故

$$
k_t^{\rm ol}=k_{D_t^{\rm ol}}(m_t),\qquad
J(k)-J_{\rm ol}^*=\sum_{t=0}^{T-1}a(D_t^{\rm ol})(k_t-k_t^{\rm ol})^2 .
$$

这个等式只比较预定序列。不能把实际状态 $x_t$ 直接代入开环最优式就声称因果最优。

## 4　因果最优与精确遗憾

按[含乘性噪声的线性二次控制](https://epubs.siam.org/doi/10.1137/15M1014656)的动态规划思路，设末端价值函数为实际二次目标，二次项 $R_T^{\rm fb}=E^\top HE/2$。若下一步价值为 $V_{t+1}(s)=s^\top R_{t+1}^{\rm fb}s+q_{t+1}^\top s+c_{t+1}$，则

$$
\mathbb E_t V_{t+1}(s_{t+1})=V_{t+1}(As_t-Gg)+f_{D_t^{\rm fb}}(x_t,k_t),
\qquad D_t^{\rm fb}=G^\top R_{t+1}^{\rm fb}G .
$$

应用第 2 节的配方，记 $a_t=a(D_t^{\rm fb})$，$d_t=d(D_t^{\rm fb})$，得到

$$
\boxed{\begin{aligned}
k_t^{\rm fb}(x_t)&=1+d_t^\top x_t/a_t,\\
R_t^{\rm fb}&=A^\top R_{t+1}^{\rm fb}A+
E^\top[\mathcal N(D_t^{\rm fb})-d_t d_t^\top/a_t]E .
\end{aligned}}
$$

均值更新不依赖 $k_t$，所以价值函数的一次项与常数项均不影响最优系数。上式中的秩一扣除反映以后还能利用状态信息降噪。将条件期望减去 $V_t(s_t)$，再沿任意因果策略 $\pi$ 的轨迹取期望并求和，得到

$$
\boxed{J(\pi)-J_{\rm fb}^*=\sum_{t=0}^{T-1}a_t\,\mathbb E_\pi[(k_t-k_t^{\rm fb}(x_t))^2].}
$$

若 $\pi$ 为最优开环策略，上式每步的平方差期望等于 $(k_t^{\rm ol}-k_t^{\rm fb}(m_t))^2+d_t^\top\operatorname{Cov}_{\rm ol}(x_t)d_t/a_t^2$，只对 $a_t>0$ 的项计算。两部分分别衡量未来还可调整系数带来的决策差异，以及观察实际位移的价值。

沿均值路径累加最优 Bellman 方程，还得到 $J_{\rm fb}^*=J_{\rm det}+\sum_t\min_k f_{D_t^{\rm fb}}(m_t,k)$。这说明[计算程序](bellman.py)可以沿均值路径求最优值，而执行策略时仍须代入实际位移。程序中的目标值省略了所有策略共有的锚点损失 $\ell_0$。

## 5　怎样隔离随机曲率反馈

在开环反推中删去 $\mathcal N$ 项，保留确定性传播 $A$ 和当前的完整 $f_D$，得 $D_t^0$。由保半正定性，$S_t=D_t^{\rm ol}-D_t^0\succeq0$。在同一 $m_t$ 处取两种度量各自的最优系数 $k_t^0,k_t^S$，对应权重 $a_t^0,a_t^S$。因 $f_D$ 对度量线性，完整开环系数是二者按该权重的平均。于是

$$
J(k^0)-J_{\rm ol}^*=\sum_{t:\,a_t^0+a_t^S>0}
\frac{(a_t^S)^2}{a_t^0+a_t^S}(k_t^S-k_t^0)^2 .
$$

即使随机反馈显著放大扰动，只要两种度量选出相近的系数，反馈对决策的价值仍然很小。即时梯度方差用 $D=I$，下一步损失用 $D=P^\top HP/2$，均可代入相应的遗憾公式。起点 $x_0=0$ 时各度量均可取单位系数，不能把首步降噪归于未来响应。

[真实续训程序](cv.py)中的 `linear` 在实际位置上应用 $D_t^0$，属于因果对照。若在线性模型中评价这项策略，令 $p_t^0=d(D_t^0)/a(D_t^0)$、$p_t^{\rm fb}=d_t/a_t$，零分母时取零。由第 4 节，其相对最优因果策略的遗憾为

$$
\sum_t a_t(p_t^0-p_t^{\rm fb})^\top
\mathbb E_{\rm linear}[x_t x_t^\top]\, (p_t^0-p_t^{\rm fb}).
$$

因此比较时还要看系数向量的差是否沿实际访问的方向展开。若控制器只在训练轨迹几乎不会经过的方向上不同，计算更精确的响应也很难改善损失。

这些结果只对冻结仿射模型和精确锚点成立。真实网络有曲率漂移，测试损失也不同于训练二次目标。若根据当前批次估计系数，条件无偏性通常不再成立。若限制系数范围，开环解可逐步投影，因果价值函数则通常不再是全局二次型。上述递推本身不依赖随机平均，也不证明控制收益超过估计和训练开销。
