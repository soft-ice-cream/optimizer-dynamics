# 单轮残差能否预测 Kay 窗的收益？

**单轮残差可以检验共享仿射曲率的一个必要条件。** 显著非零时应检查异质曲率、非线性和实现误差。零残差仍可对应相反的窗口排序。下面三个例子采用完整随机重排、单样本批次、恒步长、更新前读出和零动量。它们足以限定一般推断的范围。

## 1　单轮恒等式与两样本的步长幂次

沿用[跨轮理论第 5 节](../resoss_epoch/theory.md)的记号。每轮有 $m$ 个等长批次，恰好覆盖全部样本一次。在恒步长重球更新下，令 $s_j$ 为轮首状态，$L s_j=z_j/(\alpha m)$，$y_j$ 为更新前参数的轮均值，$g$ 为全梯度。逐路径有

$$
\Delta_j=L(s_j-s_{j+1})-g(y_j)
=\frac1m\sum_{t=0}^{m-1}\big[g_{B_t}(x_{j,t})-g_{B_t}(y_j)\big].
$$

共享仿射曲率下 $\Delta_j=0$，与初态和是否平稳无关。异质仿射模型中，取 $g(x)=Hx$，代入稳态分解 $y_j-\bar y=D(s_j-s_{j+1})+u_j$ 得

$$
\Delta_j=(L-HD)(s_j-s_{j+1})-H\bar y-Hu_j .
$$

残差包含边界差和平均偏移。即便对所有样本使用同一非线性梯度 $g(x)=x+x^2$，取轮初 $x=1$、$m=2$、$\eta=0.1$，两个更新前位置为 $1,0.8$，$\Delta=0.01$，整个系统毫无随机性。归一化分母 $\|L(s_{j-1}-2s_j+s_{j+1})\|$ 也会受到确定性轨迹弯曲的影响。

**两样本例子。** 取梯度 $\lambda_1 x+h,\lambda_2 x-h$，$A=\lambda_1+\lambda_2$，$\delta=\lambda_2-\lambda_1$，$h\delta\ne0$，$\lambda_i>0$。令 $\sigma=1$ 表示样本 1 先，反序为 $-1$。设 $\rho=(1-\eta\lambda_1)(1-\eta\lambda_2)$，$|\rho|<1$。直接展开两次更新得

$$
\Delta_j=-\frac{\eta\delta h}{4}
+\frac{\eta\delta^2x_j}{8}
-\sigma\frac{\eta\delta A x_j}{8},\qquad
u_j=\sigma\frac{\eta\delta}{4}(x_j-\nu),\qquad
\nu=\frac{\eta^2h\delta}{2(1-\rho)} .
$$

以 $x_j=0$ 为固定起点，两种顺序的残差完全相同，鞅差却等幅反号。计算稳态矩时，记 $P=\operatorname{Var}x_j$，则

$$
P=\frac{\eta^4h^2 A^2}{4(1-\rho^2)},\qquad
D=\frac{1-\eta A/4}{1-\rho},\qquad
S=\mathbb E u_j^2=\frac{\eta^2\delta^2}{16}P .
$$

小步长下 $P=\Theta(\eta^3)$，$S=\Theta(\eta^5)$，但边界项还有 $D=\Theta(\eta^{-1})$。由于 $\operatorname{Cov}(x_j,x_{j+K})=\rho^KP$，均匀窗的两项方差满足

$$
V_B=\frac{2D^2P(1-\rho^K)}{K^2},\qquad
V_u=\frac{S}{K},\qquad
\frac{V_u}{V_B}=\frac{\eta^2\delta^2 K}{32D^2(1-\rho^K)} .
$$

固定 $A,\delta$，令 $\eta\to0$。若 $\eta AK\to\infty$，比值为 $\Theta(\eta^4K)$。固定 $K$ 时为 $\Theta(\eta^3)$。这里仅比较两个分量，计算总方差仍须包含交叉项。脚本取 $(\lambda_1,\lambda_2,h)=(1,3,1)$，故 $S/\eta^5\to1/8$。

## 2　三样本使鞅方差改变到二次阶

设 $g_i(x)=\lambda_i x+h_i$，$\sum_i h_i=0$，$H=\sum_i\lambda_i/m>0$。固定 $m$，对排列 $\pi$ 写出轮末与读出 $x'=\rho x+b_\pi,\ y=M_\pi x+c_\pi$。标量乘法可交换，故 $\rho=\prod_i(1-\eta\lambda_i)$ 与顺序无关。逐步展开得

$$
b_\pi=\eta^2\sum_{i<j}\lambda_{\pi_j}h_{\pi_i}+O(\eta^3),\qquad
c_\pi=-\frac{\eta}{m}\sum_{i<j}h_{\pi_i}+O(\eta^2).
$$

稳态下 $\nu=\mathbb E b_\pi/(1-\rho)=O(\eta)$，$P=\operatorname{Var}(b_\pi)/(1-\rho^2)=O(\eta^3)$。又 $M_\pi=1+O(\eta)$，$D=\mathbb E M_\pi/(1-\rho)=1/(\eta mH)+O(1)$。将 $u=y-\bar y+D(x'-x)$ 写成

$$
u=(M_\pi-\mathbb E M_\pi)x+(c_\pi-\mathbb E c_\pi)
+D(b_\pi-\mathbb E b_\pi).
$$

第一项的均方根为 $O(\eta^2)$。令 $T_\pi=\sum_{i<j}(\lambda_{\pi_j}-H)h_{\pi_i}$，合并后两项得到

$$
u=\frac{\eta}{mH}(T_\pi-\mathbb E T_\pi)+O_{L^2}(\eta^2),\qquad
S=\frac{\eta^2}{m^2H^2}\operatorname{Var}(T_\pi)+O(\eta^3).
$$

两样本时 $T_\pi$ 与顺序无关。改用三样本 $x+1,\,2x-1,\,3x$，$H=2$，穷举如下。

| 排列 | 123 | 132 | 213 | 231 | 312 | 321 |
|---|---:|---:|---:|---:|---:|---:|
| $T_\pi$ | 0 | 1 | 1 | 0 | 0 | 1 |

因此 $\operatorname{Var}(T_\pi)=1/4$，**$S=\eta^2/144+O(\eta^3)$**。仅多一个样本就足以破坏五次阶结论，无法据此对真实网络的步长效应指定幂次。

## 3　固定起点、零残差，有限窗排序仍会反转

取 $g_1=x+1,\ g_2=x-1$，每轮独立随机重排。恒有 $\Delta_j=0$，并且

$$
x_{j+1}=(1-\eta)^2x_j+\eta^2\sigma_j,\qquad
y_j=(1-\eta/2)x_j-\eta\sigma_j/2 .
$$

令 $U_j=1/K$，$W_j=6(j+1)(K-j)/[K(K+1)(K+2)]$。固定 $x_0$ 和 $K=16$，记 $r$ 为 Kay 与均匀窗口的**位置方差比**。当 $\eta\to0$，$x_j$ 的随机项为 $O_{L^2}(\eta^2)$，所以 $r\to K\sum_j W_j^2=58/51$。当 $\eta=1$，$x_{j+1}=\sigma_j$，只剩相邻差分，固定的 $x_0$ 无方差，故

$$
r=K^2\left[\frac{12}{K(K+1)(K+2)}-W_0^2\right]\approx0.529027.
$$

| 步长 | 单轮残差 | $r$ |
|---|---:|---:|
| 0.001 | 0 | 1.141665 |
| 0.01 | 0 | 1.182825 |
| 1 | 0 | 0.529027 |

固定短窗口可能尚未覆盖慢模态的记忆时间。即使裂项恒等式精确成立，小步长下也可能由均匀窗占优。网络实验需分别检验单轮残差、窗口方差和预测空间的波动代价。

## 复核方法

在项目根目录运行 `python -B -W error resoss_drift/pool_leak_examples.py`。[脚本](pool_leak_examples.py)仅用 Python 标准库，穷举轮内排列并以有理数计算。以全滞后协方差和复核 $S$，以正向协方差和反向响应系数交叉复核有限窗方差。仅在打印和导出时转为浮点数。

[结果表](out/pool_leak_examples.csv)中，`S_scaled` 为 $S/\eta^{\rm power}$，`martingale_over_boundary` 为 $V_u/V_B$，`kay_over_uniform` 为固定起点位置方差比。空白表示该行未计算此项。$\eta=10^{-6}$ 时两、三样本的 `S_scaled` 分别为 0.12500034 和 0.00694447，与 $1/8$、$1/144$ 一致。
