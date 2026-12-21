# 附录　改变模态阻尼何时值得保留相对相位

统一动量给所有模态相同的记忆长度。若总能给各模态独立选择动量，究竟能放宽多少稳定步长？下面给出一个只需计算统一动量就能得到的上界，以及一个严格区分稳定步长与收敛速度的例子。

## 1　固定有效步长

在冻结的正谱子空间中，令平均曲率 $H=\operatorname{diag}(\lambda_i)$，批曲率为 $H+\Delta_t$。有限维对称矩阵 $\Delta_t$ 独立同分布，均值为零，二阶矩有限。固定模态基，取 $0\le\beta_i<1$，所有模态共享有效步长 $\alpha>0$。令

$$
\eta_i=\alpha(1-\beta_i),\quad a_i=1+\beta_i-\eta_i\lambda_i,\quad
x_{i,t+1}=a_ix_{i,t}-\beta_i x_{i,t-1}-\eta_i(\Delta_t x_t)_i .
$$

这对应以各自的衰减率对梯度做归一化指数平均。改变 $\beta_i$ 同时改变了原始步长 $\eta_i$。分析对象是同批驱动下两条局部轨迹的齐次差值。若有加性噪声，单条轨迹即使均方稳定也可能有非零误差底。本文称均方稳定是指任意有限二阶矩初态的齐次差值二阶矩趋零，初态与未来批次独立。

## 2　两个模态的响应内积

令 $R_{i,-1}=0,\ R_{i,0}=1,\ R_{i,t+1}=a_iR_{i,t}-\beta_i R_{i,t-1}$。先要求确定性根在单位圆内，即 $0<\eta_i\lambda_i<2(1+\beta_i)$。记 $s=\sum_{t\ge0}R_{i,t}R_{j,t}$，$u=\sum_{t\ge0}R_{i,t-1}R_{j,t}$，$v$ 为交换 $i,j$ 的结果。递推相乘求和得到

$$
u=a_js-\beta_j v,\quad v=a_is-\beta_i u,\qquad
s=1+(a_i a_j+\beta_i\beta_j)s-a_i\beta_j v-a_j\beta_i u.
$$

因此累计响应内积为

$$
G_{ij}=\eta_i\eta_j s=
\frac{\eta_i\eta_j(1-\beta_i\beta_j)}
{(1-\beta_i\beta_j)^2-(1+\beta_i\beta_j)a_i a_j+\beta_j a_i^2+\beta_i a_j^2}.
$$

分母在稳定区不为零，由 $a_i=a_j=0$ 起连续变化可知其为正。$G$ 是 Gram 矩阵，且每个元素都为正。定义 $c_i=(1-\beta_i)/(1+\beta_i)$ 和 $L_{ij}=\lambda_i+\lambda_j$，代入化简得**逐元素倒数**

$$
\frac1{G_{ij}}=\frac{L_{ij}}{\alpha}-W_{ij},\qquad
W_{ij}=\frac{c_i c_j L_{ij}^2}{2(c_i+c_j)}
-\frac{(c_i\lambda_i-c_j\lambda_j)^2}{2c_i c_j(c_i+c_j)} .
$$

特别地 $W_{ii}=c_i\lambda_i^2$。统一动量 $b$ 时，

$$
W_{ij}=\frac{1-b}{1+b}\lambda_i\lambda_j
-\frac{b}{1-b^2}(\lambda_i-\lambda_j)^2 .
$$

**与随机平均的联系。** 取 $c_i=\tau r_i$，固定 $\alpha,r_i,\lambda_i>0$，当 $\tau\downarrow0$ 时振荡相角 $\phi_i=\arccos(a_i/(2\sqrt{\beta_i}))\sim\sqrt{2\alpha\tau r_i\lambda_i}$。若 $r_i\lambda_i\ne r_j\lambda_j$，$W_{ij}$ 的负项以 $1/\tau$ 增长，压低相应的跨模态反馈。若二者相同或差在 $\sqrt\tau$ 量级内，便不能靠此项排除该模态对。这个选择慢相对相位的依据与[朱位秋等人的约化思路](https://doi.org/10.1177/136943329900200302)相符。这里的结论来自精确离散响应，适用时无需假设连续白噪声。一般有限阻尼下还要看批曲率是否真的激发该模态对。

## 3　临界值与异质阻尼的收益上界

在实对称矩阵空间中定义 $\mathcal D_Y(X)=Y\odot X$ 为逐元素乘法，$\mathcal N(X)=\mathbb E[\Delta X\Delta]$。设

$$
T(\boldsymbol\beta)=\mathcal D_L^{-1/2}
(\mathcal N+\mathcal D_W)\mathcal D_L^{-1/2}.
\qquad
\boxed{\ \alpha_{\rm crit}(\boldsymbol\beta)=1/\lambda_{\max}(T(\boldsymbol\beta))\ } .
$$

均方稳定等价于 $0<\alpha<\alpha_{\rm crit}$。简证如下。

1. 取增广状态 $(x_t,x_{t-1})$。记 $\mathcal A$ 为确定性递推对二阶矩的作用，$\mathcal P$ 提取左上块，$\mathcal B(Y)$ 将 $\operatorname{diag}(\eta)Y\operatorname{diag}(\eta)$ 放入左上块并将其余块置零。完整矩算子为 $\mathcal U=\mathcal A+\mathcal B\mathcal N\mathcal P$。均方稳定蕴含均值稳定，因此先检查确定性根。
2. 若 $\rho(\mathcal A)<1$，令 $\mathcal V=(I-\mathcal A)^{-1}\mathcal B\mathcal N\mathcal P$。由 $I-\mathcal U=(I-\mathcal A)(I-\mathcal V)$，$\rho(\mathcal U)<1$ 与 $\rho(\mathcal V)<1$ 等价。一向使用逆的正级数，另一向用 $(I-\mathcal V)^{-1}=I+(I-\mathcal U)^{-1}\mathcal B\mathcal N\mathcal P$。这里用到有限维保半正定锥算子 $M$ 满足 $\rho(M)<1$ 当且仅当 $(I-M)^{-1}$ 存在且保锥，逆向可对谱半径的半正定特征矩阵验证。
3. 交换因子不改变非零谱，$\rho(\mathcal V)=\rho(\mathcal D_G\mathcal N)$。后者保锥，且相似于自伴算子 $\mathcal D_G^{1/2}\mathcal N\mathcal D_G^{1/2}$，故判据为 $\mathcal D_G^{-1}-\mathcal N\succ0$。代入逐元素倒数得上式。反过来，因在单个对角坐标 $ii$ 上测试已经要求 $2\lambda_i/\alpha>c_i\lambda_i^2+\mathbb E\Delta_{ii}^2$，确定性条件也自动满足。

统一动量增加时每个 $W_{ij}$ 下降，故在 $0\le\beta_i\le b<1$ 下最佳统一动量的稳定上限为 $\alpha_{\rm crit}(b\mathbf1)$。定义只保留对角坐标的压缩矩阵

$$
A_{ij}(\boldsymbol\beta)=\frac{\mathbb E[\Delta_{ij}^2]}{2\sqrt{\lambda_i\lambda_j}}
+\mathbf1_{i=j}\frac{c_i\lambda_i}{2}.
$$

它仍包含模态能量之间的转移。由 Rayleigh 商限制到对角子空间，且 $A(\boldsymbol\beta)\succeq A(b\mathbf1)$，得到

$$
\boxed{\quad
0\le\frac{\max_{\beta_i\in[0,b]}\alpha_{\rm crit}(\boldsymbol\beta)}
{\alpha_{\rm crit}(b\mathbf1)}-1
\le\frac{\lambda_{\max}(T(b\mathbf1))}{\lambda_{\max}(A(b\mathbf1))}-1 .
\quad}
$$

右端就是 [boundary.py](boundary.py) 中的 gap 对应的理论量。若最大特征值使用迭代估计，所得数值需另计误差。上界针对固定基、共用 $\alpha$、逐模态恒定动量。它不限制预条件器、动态重估算子、有限步损失或泛化性能。退回单模态时与 [Andreyev 等，ICML 2026](https://proceedings.mlr.press/v306/andreyev26a.html) 的[式 10](https://arxiv.org/html/2604.14108v1#S4.SS1)一致。无动量的精确阈值已有 [Mulayoff 与 Michaeli，COLT 2024](https://proceedings.mlr.press/v247/mulayoff24a.html) 的系统分析。

## 4　存在严格速度收益的数学例子

取三维随机二次损失，批曲率等概率为

$$
H_\pm=\operatorname{diag}(1,1.01,0.001)\pm0.49uu^\top,\qquad u=(1,1,0)^\top .
$$

两矩阵均正定。前两维构成随机快模态组，第三维独立且慢。用完整二阶矩算子的谱半径 $\rho$ 衡量最坏渐近均方收敛因子，越小越快。比较双方都允许单独调慢模态动量。

**快组共用动量时 $\rho\ge0.99$。** 若快组动量 $b\ge0.99$，确定性根乘积为 $b$，均值的平方给出 $\rho\ge b$。若 $b<0.99$，下面的有理数检验表明 $b=0.99,\ \alpha=2.088$ 已失稳。由统一动量单调性，稳定必有 $\alpha<2.088$。令 $z=0.001\alpha$，$r=(1-z)/(1+z)$。慢方向特征多项式在 $r$ 处为 $z(\beta_3-r^2)$。若 $\beta_3<r^2$ 则有一根大于 $r$，否则根乘积至少为 $r^2$。于是 $\rho\ge r^2>0.99168$。

**快组分开调节时可达 $\rho=0.9885$。** 取 $\alpha=3$，$\boldsymbol\beta=(0.82,0.945,0.9885)$。快组二阶矩谱半径小于 $q=0.9885$，慢模态有共轭复根，模长平方为 $q$。两组交叉矩由 Cauchy–Schwarz 控制，联合谱半径为 $q$。

**有理数检验。** 要证快组 $\rho<q$，对 $q^{-t/2}x_t$ 判稳，双响应式中将 $(a_i,\beta_i,\eta_i)$ 替换为 $(a_i/\sqrt q,\beta_i/q,\eta_i/\sqrt q)$，得 $G^{(q)}$。确定性根条件为 $\beta_i<q$ 且 $q a_i^2<(q+\beta_i)^2$。因 $\mathcal N$ 秩为一，剩余条件只有 $0.49^2\sum_{i,j=1}^2 G^{(q)}_{ij}<1$。两组参数均满足确定性条件。统一动量例取 $q=1$，该和约为 $1.0003777135$。分开动量例取 $q=0.9885$，约为 $0.9777596617$。两个不等式均可用分数直接判定。

**意义和局限。** 只保留对角能量会推断两快模态同时取容许的最大动量就能放宽最多稳定步长，完整模型显示改变相对频率能够推翻这个决策。此例中慢方向将放宽的步长转化为速度收益。去掉慢方向后，单用 $\alpha=0.51$、无动量的 SGD 就能达到 $\rho\approx0.48742$，远快于上述分开动量方案的快组 $\rho\approx0.98681$。这是存在性证明，对实际网络收益的判断仍须看真实曲率、特征空间漂移、有限时间损失与计算成本。均方收敛因子和单条轨迹的 Lyapunov 指数是不同量。

在本目录运行 `python -B -W error check_detuning.py` 即可复核。[脚本](check_detuning.py)独立构造完整 Kronecker 算子，96 组随机检查的临界谱半径距 1 最大约 $2.34\times10^{-14}$。双响应与独立 Sylvester 方程比较，逐项相对残差最大约 $4.84\times10^{-13}$。
