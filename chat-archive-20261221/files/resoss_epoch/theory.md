# 理论附录　随机重排、动量与跨轮权重平均

每轮重新随机打乱全部数据会产生一个很强的约束。若在同一点计算一轮中所有批次的梯度偏差，它们的和恰为零。训练时参数一直在移动，这个约束能否转化为更小的输出误差，取决于各样本的梯度怎样随参数改变。

以下研究同一条训练轨迹的不同读出方式。训练更新不因平均而改变。先得到完整轮上的精确恒等式，再处理随机曲率破坏抵消的情形。文中的速率指固定步长、固定谱、固定每轮批数下，随平均轮数 $K$ 增加的稳态方差速率。

## 1　批次之间的负相关

训练集有 $n=mb>1$ 个样本，每轮独立抽取均匀随机排列，分成 $m$ 个互不重叠的等长批次，每批 $b$ 个样本。第 $j$ 轮、第 $s$ 批更新前的位置、速度为 $x_{j,s},v_{j,s}$，$0\le s<m$。可把 $x$ 理解成相对某一固定参考点的参数位移。常步长重球法为

$$
v_{j,s+1}=\beta v_{j,s}-\eta g_{B_{j,s}}(x_{j,s}),\qquad
x_{j,s+1}=x_{j,s}+v_{j,s+1}.
$$

这里 $g_B$ 是批内平均梯度，$0\le\beta<1$，$\eta>0$。下一轮从本轮末尾的状态继续。每轮读出与总读出分别为

$$
y_j=\frac1m\sum_{s=0}^{m-1}x_{j,s},\qquad
\widehat x_K=\sum_{j=0}^{K-1}w_j y_j,\qquad \sum_j w_j=1 .
$$

**取更新前的位置很重要。** 若改取更新后的位置，轮平均会增加 $(x_{j+1,0}-x_{j,0})/m$，后面边界项的系数也要修改。以下权重预先确定，不依赖窗口内实现的随机排列。

在给定点处令第 $i$ 个样本的中心化梯度为 $h_i$，$\sum_i h_i=0$，$C=n^{-1}\sum_i h_i h_i^\top$，$\xi_s$ 为第 $s$ 批中 $h_i$ 的均值。不同抽取位置上两样本的平均外积为 $-C/(n-1)$，因为对所有异序对求和得到 $-\sum_i h_i h_i^\top$。批内再计入相同位置的贡献得到

$$
\sum_s\xi_s=0,\qquad
\mathbb E[\xi_s\xi_t^\top]=\frac{m\,\mathbf 1_{s=t}-1}{n-1}\,C .
$$

这适用于该点在抽取本轮排列前已给定的情形。若位置已依赖同一轮此前的批次，不能直接对实际梯度逐步套用上式。

对任意确定性矩阵响应 $W_s$，令 $\bar W=m^{-1}\sum_s W_s$，则

$$
\operatorname{Cov}\!\left(\eta\sum_s W_s\xi_s\right)
=\frac{\eta^2m}{n-1}\sum_s(W_s-\bar W)C(W_s-\bar W)^\top .
$$

由此可见，每批接受相同响应时随机贡献消失。若只观察前几批，未使用的响应须填零。对于平均曲率的特征值 $\lambda$，共享曲率线性模型的单模态位置响应满足

$$
R_{-1}=0,\quad R_0=1,\quad
R_{\ell+1}=(1+\beta-\eta\lambda)R_\ell-\beta R_{\ell-1}.
$$

给定轮初状态，读出第 $t$ 步的位置时，$W_s=R_{t-1-s}$ 对 $s<t$ 成立，其余为零。若有共轭根，$R_\ell=\beta^{\ell/2}\sin((\ell+1)\phi)/\sin\phi$，$\cos\phi=(1+\beta-\eta\lambda)/(2\sqrt\beta)$。重排使二阶响应依赖这些系数随批次位置的变化，独立同分布白噪声会漏掉减去均值的项。

## 2　一轮的驱动如何变成边界差

定义 $\alpha=\eta/(1-\beta)$，$z_{j,s}=x_{j,s}+\beta v_{j,s}/(1-\beta)$，简记 $z_j=z_{j,0}$。逐步代入得

$$
z_{j,s+1}-z_{j,s}=-\alpha g_{B_{j,s}}(x_{j,s}).
$$

这一步对非线性网络也精确。例如在零曲率方向，轮内第 $t$ 步 $z$ 的条件噪声方差是 $\alpha^2 t(m-t) C/(n-1)$ 在该方向的投影，轮末为零。零曲率例子仅用于说明轮内相位，后面的稳态位置定理要求正曲率与稳定性。

取样本梯度 $g_i(x)=Hx+h_i$，其中 $H=H^\top\succ0$ 为所有样本共有的曲率，参考点是平均损失极小点。利用每轮恰好访问每个样本一次，逐步求和得到

$$
\boxed{\quad H y_j=d_j-d_{j+1},\qquad d_j=\frac{z_j}{\alpha m}.\quad}
$$

这条逐路径等式不需要稳态。它给出低成本读出的依据。令 $w_{-1}=w_K=0$，$a_j=w_j-w_{j-1}$，则

$$
\widehat x_K=H^{-1}\sum_{j=0}^K a_jd_j,\qquad
\sum_{j=0}^K a_j=0,\quad \sum_{j=0}^K (K/2-j)a_j=1 .
$$

只需按 $w_j$ 累计每步参数，实施时无需估计或求逆 $H$。若 $H$ 半正定，以上逆矩阵结论只能在正谱子空间使用。

## 3　有限窗口下可证的最优性

假设轮首状态已平稳。令 $\Gamma_h=\operatorname{Cov}(d_{j+h},d_j)$，$\Gamma_{-h}=\Gamma_h^\top$。任意窗口的精确协方差为

$$
\operatorname{Cov}(\widehat x_K)=
H^{-1}\left[\sum_{i,j=0}^K a_i a_j\Gamma_{i-j}\right]H^{-1}.
$$

若边界变量不同时刻互不相关，上式只取决于 $\sum_j a_j^2$。由上一节两个线性约束和 Cauchy–Schwarz 不等式，

$$
\sum_j a_j^2\ge\left[\sum_{j=0}^K(K/2-j)^2\right]^{-1}
=\frac{12}{K(K+1)(K+2)} .
$$

取等对应 $a_j=6(K-2j)/[K(K+1)(K+2)]$，累加得抛物线权重

$$
\boxed{\qquad w_j^{\rm par}=\frac{6(j+1)(K-j)}{K(K+1)(K+2)},\qquad 0\le j<K .\qquad}
$$

均匀权重的差分平方和为 $2/K^2$。在上述不相关条件下，两者的方差比为 $6K/[(K+1)(K+2)]$。$K=1,2$ 时权重相同。两者关于窗口中点对称，对严格线性的均值漂移有相同的平均滞后。抛物线权重与经典差分观测中的 Kay 窗相同。

**短窗口中的慢模态。** 若只有一个模态且 $\beta=0$，则 $d_j$ 为轮间系数 $\rho=(1-\eta\lambda)^m$ 的一阶自回归序列。假设 $|\rho|<1$ 且边界方差非零。令 $L_{ij}=\rho^{|i-j|}$、$q_j=K/2-j$。最小化 $a^\top L a$ 时，由反转对称性 $\mathbf 1^\top L^{-1}q=0$，故 $a=L^{-1}q/(q^\top L^{-1}q)$。矩阵 $(1-\rho^2)L^{-1}$ 的两端对角元为 1，中间对角元为 $1+\rho^2$，相邻元为 $-\rho$。代入并累加得

$$
w_j^*\ \propto\ (1-\rho)^2(j+1)(K-j)+\rho[(1-\rho)K+2] .
$$

$\rho=0$ 时恢复抛物线。固定 $K$ 而 $\rho\uparrow1$ 时趋向均匀。动量使单模态变为二阶系统，多个模态还可能需要不同的权重。不能把这个标量特例当成一般有限窗最优解。

## 4　稳定共享曲率下的长窗口极限

设所有模态满足 $0<\eta\lambda<2(1+\beta)$。以位置和速度堆叠成轮初状态 $s_j$，一步均值矩阵与轮间矩阵为

$$
A=\begin{pmatrix}I-\eta H&\beta I\\-\eta H&\beta I\end{pmatrix},
\qquad R=A^m,\qquad F=[I,\ \beta I/(1-\beta)] .
$$

于是 $s_{j+1}=Rs_j+\varepsilon_j$，其中独立轮激励为

$$
\varepsilon_j=-\eta\sum_{s=0}^{m-1} A^{m-1-s}\binom{I}{I}\xi_{j,s},\qquad
\Omega=\operatorname{Cov}(\varepsilon_j).
$$

取稳态起点。由 $\rho(R)<1$，$\Gamma_h$ 绝对可和。令 $\Gamma_\Sigma=\sum_{h\in\mathbb Z}\Gamma_h$，把 $s_j$ 展开为过去轮激励的几何级数可得

$$
\Gamma_\Sigma=\frac{F(I-R)^{-1}\Omega(I-R^\top)^{-1}F^\top}{(\alpha m)^2}.
$$

均匀权重只留下两端差，抛物线差分序列在每个固定滞后 $h$ 下满足 $K^3\sum_j a_j a_{j+h}\to12$，窗口外令 $a_j=0$。其绝对值由 $K^3\sum_j a_j^2\le12$ 控制。逐滞后求和得到

$$
\begin{aligned}
K^2\operatorname{Cov}(\widehat x_K^{\rm unif})&\longrightarrow 2H^{-1}\Gamma_0H^{-1},\\
K^3\operatorname{Cov}(\widehat x_K^{\rm par})&\longrightarrow 12H^{-1}\Gamma_\Sigma H^{-1}.
\end{aligned}
$$

只有相应方向的极限常数严格为正，才可声称该阶为精确主项。慢模态可能令 $\Gamma_\Sigma$ 远大于 $\Gamma_0$。先固定步长、谱与阻尼再让窗口变长至关重要。

同样，对 $w_j$ 正比于 $f((j+1)/(K+1))$，若 $f$ 连续可微、两端为零且 $\int_0^1 f=1$，第二个极限的常数 12 换成 $\int_0^1(f')^2$。利用 $\int_0^1(1/2-u)f'(u)\,du=1$ 再用 Cauchy–Schwarz 得该积分至少为 12，等号对应 $f(u)=6u(1-u)$。其他平滑且两端为零的窗也可有相同的三次方速率，因此有必要比较 Hann 等对照。

以上结论也适用于期望二次损失中的方差项，只需将协方差与 $H/2$ 取迹内积。均值偏差要另算。在非稳态训练中，更小方差甚至可能伴随更高的总损失。

## 5　异质曲率为什么可能反转结论

若 $g_i(x)=H_i x+h_i$，$H_i$ 随样本变化，重排仍保证全轮的常数项抵消，但有

$$
Hy_j=d_j-d_{j+1}-\frac1m\sum_s (H_{B_{j,s}}-H)x_{j,s}.
$$

最后一项的随机系数与位置可能相关。以下直接处理这种相关性。

### 5.1　任意稳定的随机仿射轮更新

把一轮的初末状态与读出写成

$$
s_{j+1}=R_j s_j+b_j,\qquad y_j=M_j s_j+c_j .
$$

每轮的四个系数可以相互依赖，但各轮独立同分布，与本轮起点及过去独立。假设二阶矩有限，$\rho(\mathbb E[R_j\otimes R_j])<1$，从稳态开始。该条件保证均方收缩、稳态二阶矩有限及 $\rho(\bar R)<1$。横线表示系数取期望。记 $\nu=\mathbb E s_j$，$\bar y=\mathbb E y_j$，令

$$
D=\bar M(I-\bar R)^{-1},\qquad
u_j=y_j-\bar y+D(s_{j+1}-s_j).
$$

给定轮初历史，条件期望为 $[\bar M+D(\bar R-I)]\, (s_j-\nu)=0$。故 $u_j$ 是鞅差，得到精确分解

$$
\boxed{\quad y_j-\bar y=D(s_j-s_{j+1})+u_j,\qquad S=\mathbb E[u_j u_j^\top].\quad}
$$

不同轮的 $u_j$ 互不相关。它可以与当前轮末以及未来轮首状态相关。我们无需把它们当作独立变量。轮首协方差在正滞后 $h$ 处为 $\bar R^h\operatorname{Cov}(s_j)$，故绝对可和。边界项的加权方差为 $O(\sum a_j^2)$，鞅项为 $S\sum w_j^2$，两者交叉项由 Cauchy–Schwarz 控制。

也可以不取极限而直接算出窗口协方差。记 $P=\operatorname{Cov}(s_j)$，$r_j=R_j\nu+b_j-\nu$，$q_j=M_j\nu+c_j-\bar y$。本轮随机系数与轮初状态独立给出

$$
\begin{aligned}
P&=\mathbb E[R_j P R_j^\top+r_jr_j^\top],\\
G_0&=\operatorname{Cov}(y_j)=\mathbb E[M_jP M_j^\top+q_jq_j^\top],\\
B&=\operatorname{Cov}(s_{j+1},y_j)=\mathbb E[R_jP M_j^\top+r_jq_j^\top],\\
G_h&=\operatorname{Cov}(y_{j+h},y_j)=\bar M\bar R^{h-1}B,\quad h\ge1.
\end{aligned}
$$

窗口协方差就是 $G_0\sum_j w_j^2+\sum_{h=1}^{K-1}(G_h+G_h^\top)\sum_{j=0}^{K-1-h}w_jw_{j+h}$。这提供了[小型随机仿射系统的独立核验](check_affine.py)，无须假设鞅项与未来的边界项无关。

均匀权的 $\sum w_j^2=1/K$，抛物线权的 $\sum w_j^2=6[(K+1)^2+1]/[5K(K+1)(K+2)]$。边界项及交叉项都是 $o(1/K)$，故

$$
\boxed{\quad K\operatorname{Cov}(\widehat x_K^{\rm unif})\to S,\qquad
K\operatorname{Cov}(\widehat x_K^{\rm par})\to\tfrac65 S .\quad}
$$

当 $S$ 在任务度量下有正贡献时，抛物线平均的渐近方差反而比均匀平均多 20%。当 $S=0$ 时，$u_j=0$ 几乎处处，读出只剩边界差，可对 $D s_j$ 使用第 4 节的差分极限。在共享曲率情形，$D=H^{-1}F/(\alpha m)$ 确实使 $u_j$ 恒为零。若 $S$ 仅有部分方向为零，两个速率可以同时出现在不同投影上。这里的 $S$ 也等于稳态读出协方差的全滞后和，因为它等于均匀平均协方差乘以 $K$ 的极限。

### 5.2　两个样本即可出现反转

令 $\beta=0,\ m=2,\ b=1$，两样本的一维梯度为 $\lambda_1 x+h$ 与 $\lambda_2 x-h$，$\lambda_i>0$。记 $A_0=\lambda_1+\lambda_2$，$\delta=\lambda_2-\lambda_1$，$\rho=(1-\eta\lambda_1)(1-\eta\lambda_2)$，$|\rho|<1$。轮序 $12$ 对应 $\sigma_j=1$，$21$ 对应 $\sigma_j=-1$。直接展开两次更新，轮首位置 $x_j$ 与轮内读出满足

$$
\begin{aligned}
x_{j+1}&=\rho x_j+\eta^2 h(\delta+\sigma_j A_0)/2,\\
y_j&=(1-\eta A_0/4)x_j+\sigma_j(\eta\delta x_j/4-\eta h/2).
\end{aligned}
$$

故 $\nu=\eta^2 h\delta/[2(1-\rho)]$，$\operatorname{Var}(x_j)=\eta^4 h^2 A_0^2/[4(1-\rho^2)]$。代入 $D=(1-\eta A_0/4)/(1-\rho)$ 得

$$
u_j=\sigma_j\,\frac{\eta\delta}{4}(x_j-\nu),\qquad
S=\frac{\eta^2\delta^2}{16}\operatorname{Var}(x_j).
$$

只要 $h\delta\ne0$，该余项方差严格为正。两种读出仍有相同稳态均值 $\bar y=(1-\eta A_0/4)\nu$，它一般不等于真正的极小点 0。20% 是方差项的渐近差异，不能套在含偏差的总损失上。

## 6　对神经网络的适用边界

- 每轮只覆盖一次全部样本、严格等批量及固定梯度定义保证了第一节中的零和。丢弃末批、重复填充、改变采样权重、数据增强、Dropout 和批归一化可能增加额外的噪声来源。对不完整轮，应按实际抽样重新分析。
- 第 2 节速度与位置的逐步恒等式允许非线性。共享曲率消去与第 5 节仿射定理只适用于相应模型。固定输出切线不自动使各样本广义 Gauss–Newton 矩阵相同。固定训练轮数的折中也会受非平稳漂移影响。
- 保持训练路径不变并在相同窗口比较均匀、抛物线及其他平滑权重，才能隔离读出。还应比较有放回和随机重排。衡量的是平均参数处重算的任务损失，通常不同于沿途损失平均。
- 与随机振动理论的联系在于对激励时序相关与振动响应共同作用的分析。这里的证明由离散重排结构和随机系统二阶矩直接给出，没有调用连续时间随机平均定理。
