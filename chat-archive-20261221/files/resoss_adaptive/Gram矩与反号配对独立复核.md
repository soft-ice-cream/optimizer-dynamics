# Gram 矩与反号配对的独立复核

## 1　验证方案

独立审查 [readrisk_core.py](readrisk_core.py)、[gram_control.py](gram_control.py)、[gram_sensor.py](gram_sensor.py) 和[拟合器](gram_fit.py)。开发试验只用于确定本页方案。[原始分母试验](results/gramaudit_dev.csv)提示全创新反号配对在短周期可能退化。[纳入过程投影的试验](results/gramaudit_aug_dev.csv)提示可以将方差分母修正独立用于单模拟，也可与反号配对合并。以下为启动新种子验证前固定的设定。

- 使用[独立验证脚本](gramaudit_validation.py)中的 24 组设置。$m=1,3$ 各取 $(K,\lambda)=(12,.0003),(512,.0003),(12,.1),(48,.1),(192,.1),(768,.1),(12,1),(48,1),(192,1),(768,1),(48,8.64)$，再取 $m=2$ 和 $(192,.1),(192,1)$。$\lambda=K\tau,\ b=\lambda/\sqrt K$。
- 固定五维学生，主比较训练预算 1024 条原始前向加切向。单次模拟使用每条独立自然路径。双模拟取 512 个独立锚点，每个锚点固定参数 $t$，将全部热、时钟和传感器创新同时反号，保留共钟标记。附加 256 条预算，不混入主检验。
- 对照取原主线的 `single_adaptive`。两种新法分别为单轨加非线性测噪修正 `single_nonlinear_adaptive` 和反号配对再加同一修正 `even_nonlinear_adaptive`。都沿用相同的谱下限、两折交叉拟合、朝全控制收缩的 .002 岭项与强度截断。其他算法用于解释机制。
- 每组 32 个独立重复，每个重复抽两池独立数据，交叉留出。两种对照分别与基准作差，取两次留出的平均作为一个统计单位。种子 $3183000000+200000i+4800u+2000j$，其中 $i$ 为设计号、$u$ 为重复号、$j=0,1$，分块偏移 $3k$，参数种子再加一。不同设置不用同一批测试数据。
- 主指标为对照减新法的测试平方损失差除以 $b^2$，正值支持新法。留出端用独立的双模拟**固定强度**修正矩估计两系数之差，另用原单次控制、直接物理切向、真参数乘特征的留出矩复核。前者利用控制降低测试噪声，不等同于知道真实后验。固定强度测试矩依赖低维数值求积，另检查求积误差。
- 24 组乘两种方法的 48 次双侧配对 $t$ 检验统一 Holm 校正。另对符号检验进行同一范围内的 Holm 校正。区间为逐项 95% 区间。用两次独立拟合之差的一半二次型报告训练方差，权重矩阵取解析工作 Gram。它与测试风险差分别解释。
- 本次验证是独立补充。主侧已进行的试验、模拟成本分解和本次比较分开报告。任何统计优势都只针对这里规定的固定学生、先验和训练方法。

验证方案至此固定。

## 2　审核结论与估计对象

设 $\theta=A t$，$t$ 在 $[-1,1]$ 均匀，$A=.8$。$m=1,2,3$，$K$ 个周期，每周期 $L=32$ 个微步，$\lambda=K\tau$ 固定为正，$\varepsilon=\tau/K=\lambda/K^2$，$r=\sqrt{\varepsilon}$，$b=\sqrt K\,\tau=\lambda/\sqrt K$。力使用 [有界耦合微步](period_bounded.py)。初态、传感器、热和时钟分布都按原生成器，固定 $\lambda$ 时下述常数可依赖它。$\chi$ 表示除 $t$ 和创新以外的全部静态量，包含初态。观测 $Y$ 只包含解调读数和采样设计。

学生的特征 $Z$ 定义见下一节。记归一化读出为 $v$，实际预测为 $bZ^\top v$。原始训练问题是最小化对归一化参数 $t$ 的平方误差。令

$$
 M_K=E ZZ^\top,\qquad B_K=E[Zt]/b,\qquad
 v_K=M_K^{-1} B_K,\qquad \eta_K(Y)=E[t\mid Y].
$$

$M_K$ 是原始物理模型的特征二阶矩。下文另写 $M^0_K$ 表示可计算的工作矩。对独立留出的 $Y$，

$$
 \mathcal R(v)-\mathcal R(v_K)=b^2(v-v_K)^\top M_K(v-v_K).
$$

在给定的五维学生或只使用常数上下文的一维学生下，结论如下。所有界针对精确居中，有限阶求积误差在第 6 节单列。

| 估计方式 | 关于训练集的均方系数差 |
|---|---|
| 仅使用工作矩，不训练 | $\|v_K^0-v_K\|^2=O(K^{-2})$ |
| 原来的单轨双矩校正，固定全控制或指定的两折拟合 | $E\|\widehat v-v_K\|^2=O(1/(nK))$ |
| 本审查新增的全创新反号配对，并补正分母波动与先验边界 | $E\|\widehat v-v_K\|^2=O(1/(nK^2))$ |
| 用精确 $\eta_K(Y)$ 作为标签做普通最小二乘 | $E\|\widehat v-v_K\|^2\ge c_\lambda/n$，对充分大的 $K,n$ |

这里 $n$ 计物理模拟次数，双模拟使用 $n/2$ 个独立图对。前两条收敛上界与最后一条下界并不抵触。投影到给定读出时，精确后验也可能留下随机设计误差。若允许学生直接部署精确后验，贝叶斯风险当然不可能进一步降低。最后的下界只适用于普通经验最小二乘，对引入控制变量的后验训练或不断增长的特征类没有同样的结论。

第 3 至 6 节给出推导。主要限制有三点。第一，$b^2$ 随 $K$ 缩小，绝对风险改善会比归一化读出差更小。第二，方差分母校正使用已知的传感器先验，改变先验时需重算。第三，解析工作矩本身就能以 $O(K^{-1})$ 的系数偏差逼近物理解。若只对比直接最小二乘，无法说明在某个给定仿真预算下训练确有必要。

## 3　斜率对比、共振方向与工作矩

### 3.1　学生特征和原始导数

下标 $\ell=1,2$ 表示模态。初态 $x_\ell=(q_\ell-ip_\ell)/\sqrt2$。$s_\ell=\sigma_\ell^2$ 是测噪方差，$\sigma_\ell$ 独立均匀分布于 $[a_0,a_1]=[.018,.16]$。$d_\ell=\gamma_\ell F^{\mathrm{temp}}_\ell$ 表示热扩散。写

$$
 u_j=(j-(K-1)/2)/K,\quad \alpha_j=u_j/\sqrt K,\quad
 \beta_j=\sum_{k>j}\alpha_k=\frac{(j+1)(K-j-1)}{2K^{3/2}},
 \qquad 0\le j<K .
$$

令 $\hat x$ 是观测均值逐模投影到半径 $1.6$ 的圆盘。令 $\hat s$ 是逐模的 $\frac1{4(K-1)}\sum_{j=0}^{K-2}|Y_{j+1}-Y_j|^2$ 截到 $[a_0^2,a_1^2]$。四个实测噪坐标独立，同模实、虚部的标准差都为 $\sigma_\ell$，故上式中有因子四。定义

$$
 R(x)=i\,2^{-(m+1)/2}(m\overline{x_1}^{\,m-1}x_2,\ x_1^m), \quad
 F(x,s)=\left(1,\tanh\frac{|x_\ell|^2-1.15}{.4},
                 \tanh\left[.8\log\frac{s_\ell}{.07^2}\right]\right)_{\ell=1,2}.
$$

$F$ 含一个常数、两个作用量和两个测噪尺度的有界变换。设 $L_\alpha(Y)=\sum\alpha_j Y_j$，使用实内积，则

$$
 g=\left\langle R(\hat x)/\hat s, L_\alpha(Y)\right\rangle,\qquad Z=gF(\hat x,\hat s).
$$

所有分母按模相除。取 $q(t)=(1-t^2)/2$，由 $q'=-t$、$q(\pm1)=0$ 得

$$
 B_K=E\big[A q(t)\,\partial_\theta Z/b\big].
$$

这一步对有限模拟器严格成立。截断和圆盘投影在折点以外可微。传感器连续密度使恰好落在折点的概率为零。对固定创新，物理轨迹关于 $\theta$ 光滑，复合特征在紧区间上绝对连续，有界力、正测噪下界和高斯矩保证积分可交换。程序实际计算 $S=ZZ^\top$ 与 $T=Aq(t)\partial_\theta Z/b$。用 $\partial_t Z$ 时不能再乘 $A$。

### 3.2　哪些量来自随机平均

固定初态，令 $P_{\ell a}=-i e^{-2\pi i(1,m)_\ell a/L}$。原始热钟微步对应的每周期慢创新为

$$
 W_{j\ell}=\sqrt{2d_\ell/L}\sum_{a=0}^{L-1}P_{\ell a}\xi_{j\ell a}
          +i\,x_\ell\nu_\ell L^{-1/2}\sum_{a=0}^{L-1}c_{j\ell a}.
$$

共钟时两个模态的 $c$ 是同一组独立数，不能按独立双列计算。对保留共振角 $\arg x_2-m\arg x_1$ 的慢漂移，初态环带内纯载波的受力投影正是 $R(x)$。热扩散按模给出 $d_\ell I_2$，钟扩散沿 $i\nu_\ell x_\ell$。这一步将朱位秋等的[拟可积 Hamilton 系统随机平均](https://doi.org/10.1115/1.2789009)落实为与当前模拟器同源的创新方向。载波求和、饱和区处理见[有限端点复核第 3 节](有限端点配对独立复核.md)。

设 $e_j$ 是两模的标准复测噪，每个实坐标方差为一。工作观测的中心部分为 $\widetilde Y_j=\sigma e_j+r\sum_{i<j}W_i$。特别地

$$
 L_\alpha(\widetilde Y)=\sigma\sum_j\alpha_j e_j+r\sum_j\beta_jW_j,
 \qquad C_K=\sum_j\alpha_j^2=(1-K^{-2})/12,\quad
 H_K=\sum_j\beta_j^2/K^2=(1-K^{-4})/120 .
$$

瞬时脉冲对本周期解调也有贡献。这里按周期起点近似，略去了该项。第 4 节在原始微步上估计误差。

给定 $\chi$，令 $a$ 暂表示学生分母，$k_\ell=R_\ell(x)/a_\ell$，$\omega_\ell=\langle k_\ell,i x_\ell\nu_\ell\rangle$，$c$ 为共钟标记。定义

$$
 \begin{split}
 I_\chi(a)&=C_K\langle k,R(x)\rangle,\\
 J_\chi(a)&=\sum_\ell\big(d_\ell |k_\ell|^2+\omega_\ell^2\big)+2c\,\omega_1\omega_2,\\
 V_\chi(a)&=C_K\sum_\ell s_\ell|k_\ell|^2+\lambda H_K J_\chi(a).
 \end{split}
$$

于是 $g_a=\langle k,L_\alpha(\widetilde Y)\rangle$ 满足 $E[g_a^2\mid\chi]=V_\chi(a)$，此处要求 $a$ 给定，或由和工作斜率独立的量确定。静态矩对记作

$$
 \mathcal H(\chi,a)
 =\left(F(x,a)F(x,a)^\top V_\chi(a),
 \quad \tfrac A3 F(x,a) I_\chi(a)\right).
$$

取 $a=s$，工作矩 $(M_K^0,B_K^0)=E\mathcal H(\chi,s)$。写 $F_0=F(x,s)$，$h_\chi=\sum_\ell |R_\ell(x)|^2/s_\ell$，$j_\chi=J_\chi(s)$，$\mathbf e_0$ 为常数坐标的基向量。则

$$
 \mathcal I=E F_0F_0^\top h_\chi,\quad
 \mathcal U=E F_0F_0^\top j_\chi,\qquad
 M_K^0=C_K\mathcal I+\lambda H_K\mathcal U,\quad
 B_K^0=(A/3)C_K\mathcal I\mathbf e_0. \tag{1}
$$

两个矩阵都正定。权 $h_\chi,j_\chi$ 有严格正下界，四个非恒定的上下文分量来自独立且非退化的随机变量。任何线性组合几乎处处为零都要求各个系数为零。固定维数下，最小特征值对足够大的 $K$ 因而有一致正下界。

### 3.3　对角噪声、共钟和独立积分

写 $p=|x_1|^2,\ u=|x_2|^2$，$c_m=2^{-m-1}$。$p,u$ 独立均匀于 $[.45,1.85]$。取给定作用量和测噪的条件平均，热和钟项分别给出

$$
 h_\chi=c_m\big(m^2p^{m-1}u/s_1+p^m/s_2\big),
$$
$$
 E[j_\chi\mid p,u,s]
 =c_m E[d_\ell]\left(\frac{m^2p^{m-1}u}{s_1^2}
                         +\frac{p^m}{s_2^2}\right)
   +\frac{c_m m^2 E[\nu_1^2]p^m u}{2}
    \left(s_1^{-2}+s_2^{-2}+\frac1{s_1s_2}\right).
$$

交叉项系数来自共钟概率 $1/2$ 与 $2c$，前面的 $1/2$ 来自对 $\cos^2(\arg x_2-m\arg x_1)$ 的相位平均。先丢掉共振慢角再平均会算错共同激励项。

[独立的低维积分](gramaudit_moments.py)把每个矩阵元素展开成四个一维矩的乘积，用自适应积分核对 Gauss–Legendre 规则。该程序逐项积分作用量和**标准差**的先验。[积分误差](results/gramaudit_quadrature.csv)表明 24 阶对 $\mathcal I,\mathcal U$ 的相对 Frobenius 误差约 $2.0\times10^{-13},2.0\times10^{-11}$。48 阶在三种频比的最大差约 $2.53\times10^{-14}$。普通工作矩的一维分离还消除了四维网格存储。加入有效测噪后有共享时钟速度变量，主程序采用按该速度条件分解的积分。

## 4　原始微步上的误差阶

本节的 $O_p(\cdot)$ 表示对任意固定有限阶 $p\ge2$ 的 $L^p$ 界，常数可依赖 $p$。原始微步的热钟和测噪在构造工作过程时完全复用。只对各自边际分布作弱收敛，不能得到下列差值的强矩界。

### 4.1　对真实创新反号，物理参数保持相同

同一组 $\chi,t$ 下模拟两次。把独立热、时钟和测噪创新一并记为 $(z,e)$，两条模拟分别取 $(z,e)$ 和 $(-z,-e)$。共钟仍共用同一列。以下的正负标记是创新的标记，两条轨道都用相同的 $\theta=A t$。若再把 $t$ 翻号，一阶信号与噪声乘积变为偶项，以下抵消会改变。

记真实周期起点为 $X_j^\pm$，$X_0^+=X_0^-=x$，令 $O_j=(X_j^+-X_j^-)/2$、$E_j=(X_j^++X_j^-)/2-x$。用 $G(X)z$ 表示第 3 节的同源载波增量。由[有限端点复核第 5.4 节的一步展开](有限端点配对独立复核.md)，对单个周期有

$$
 \Phi_\theta(X,\pm z)=X\pm r G(X)z+
   r^2\big[b_0(X)+\theta R(X)+N(X,z)\big]+\mathcal E_\pm,\qquad r=\sqrt\lambda/K.
$$

$G$ 关于状态仿射，$N$ 中的钟平方和热钟交叉都是偶项，关于状态也为仿射。首半踢另加 $O_p(r^2)$ 的确定性修正，$X_0$ 两端相同。超出未饱和区时 $R$ 始终取 32 点有界力的真实投影，在 $x$ 处才化成多项式。条件于起点，$\mathcal E_\pm$ 的 $L^p$ 范数为 $O_p(r^3)$ 乘状态的固定次多项式。此处还需要对 $\theta$ 和初始状态各作一次导数的同阶余项。32 微步固定，旋转的参数不含 $\theta$，受力一项已显式乘 $h=r^2/L$，剩下的位移及其导数的载波替换误差为 $O_p(r)$，用力的有界一、二阶导数即可得到该界。全程对 $\theta$ 求导时同时计入起点变化。

每条路径有一致固定阶状态矩。单步旋转保范，确定力有界，切向递推放大至多 $1+Ch$，源项至多 $Ch$，所以 $\|\partial_\theta X_j^\pm\|\le C K r^2=O(K^{-1})$。对 $X_j^\pm-x$ 的条件中心化增量用离散鞅矩界，对漂移直接求和，得到 $\|X_j^\pm-x\|_p=O(K^{-1/2})$。以下四个估计都对 $j\le K$ 一致，

$$
 \begin{array}{ll}
 \|E_j\|_p=O(K^{-1}),&
 \displaystyle\left\|O_j-r\sum_{i<j}G(x)z_i\right\|_p=O(K^{-3/2}),\\[2mm]
 \|\partial_\theta E_j-jr^2R(x)\|_p=O(K^{-2}),&
 \|\partial_\theta O_j\|_p=O(K^{-3/2}).
 \end{array} \tag{2}
$$

逐项说明如下。

1. 偶部收到的首阶噪声是 $rG'[O_j]z_j$，系数在本周期创新前已知，每项 $O_p(K^{-3/2})$，鞅累计为 $O_p(K^{-1})$。其余项按 $K r^2$ 控制。
2. 奇部减去工作创新后，剩余首阶噪声是 $rG'[E_j]z_j$，鞅累计 $O_p(K^{-3/2})$。二阶的奇部由起点差产生，至多 $O_p(r^2 K^{-1/2})$，求和仍同阶。三阶余项总计 $O_p(K^{-2})$。
3. 对奇部求导，首阶噪声是 $rG'[\partial_\theta E_j]z_j$，鞅累计 $O_p(K^{-3/2})$。力的显式导数之差为 $O_p(K^{-1/2})$，乘 $K r^2$ 后同阶。通过状态的导数只付出 $O_p(Kr^2/K)$。
4. 对偶部求导后，首阶噪声含上一项的 $\partial_\theta O_j$，鞅累计 $O_p(K^{-2})$。有界二阶导数给出 $\tfrac12(R(X_j^+)+R(X_j^-))-R(x)=O_p(K^{-1})$，状态的间接导数也是这个量级。乘 $Kr^2$ 后连同首半踢和三阶余项，得到式 (2) 左下角。

### 4.2　测噪分母需要单独处理

令 $P_\alpha=I-\alpha\alpha^\top/C_K$，$\nabla$ 是一阶差分矩阵。对每个模态的标准复测噪列定义

$$
 V_\ell^e=\frac{\|\nabla P_\alpha e_\ell\|^2}
                 {4(K-1)\big(1-1/(2C_KK^3)\big)},\qquad
 a_\ell=\operatorname{clip}(s_\ell V_\ell^e,a_0^2,a_1^2).
$$

要求 $K\ge3$。$E V_\ell^e=1$，因为 $\operatorname{tr}(\nabla P_\alpha\nabla^\top)=2(K-1)-(K-1)/(K^3C_K)$，每个复数有两个实分量。投影正交且噪声高斯，所以 $V^e$ 与测噪斜率、所有过程创新和静态量独立。矩阵 $\nabla P_\alpha$ 的谱范数有界，平方和是 $O(K)$。对独立标准正态作正交对角化，中心化平方和的固定阶矩给出 $\|V^e-1\|_p=O(K^{-1/2})$。两条反号轨迹共享相同的 $V^e$。

从式 (2) 和周期内解调的一阶展开得到下列估计。下标 $\mathrm{ev}$、$\mathrm{od}$ 表示两次模拟的平均与半差，

$$
 \begin{array}{ll}
 \hat x_{\mathrm{ev}}=x+O_p(K^{-1}),&
 \hat x_{\mathrm{od}}=O_p(K^{-1/2}),\\
 L_{\alpha,\mathrm{ev}}=O_p(K^{-1/2}),&
 L_{\alpha,\mathrm{od}}=L_\alpha(\widetilde Y)+O_p(K^{-1}),\\
 b^{-1}\partial_\theta L_{\alpha,\mathrm{ev}}=C_K R(x)+O_p(K^{-1}),&
 b^{-1}\partial_\theta L_{\alpha,\mathrm{od}}=O_p(K^{-1/2}),\\
 \hat s^\pm=a+O_p(K^{-1}),&
 b^{-1}\partial_\theta\hat s^\pm=O_p(K^{-3/2}).
 \end{array} \tag{3}
$$

这里有几个容易丢阶的地方。

- $\|\alpha\|_1=O(\sqrt K)$，$\|\alpha\|_2=O(1)$。本周期内的解调创新在起点条件下中心化，一阶系数 $r$，故对比后的范数为 $O_p(r)$。若逐项取绝对值相加，会多出 $\sqrt K$。均值项则由 $r^2$ 乘 $\|\alpha\|_1$ 控制。$\sum_j\alpha_j j r^2/b=C_K$。
- 物理读数的相邻差扣掉测噪后为 $O_p(K^{-1})$。同一差的参数导数为 $O_p(K^{-2})$，由每步受力、周期初态切向和时钟随机旋转量给出。对纯测噪去掉 $\alpha$ 分量时每一差分只变 $O_p(K^{-3/2})$。这些估计和截断函数的一阶 Lipschitz 性即给出分母界，不需要在截断点作形式上的二阶泰勒展开。
- 真实初态半径最多 $\sqrt{1.85}<1.6$，平均测噪和过程位移为 $O_p(K^{-1/2})$，所以 $\hat x$ 的圆盘截断被激活的概率小于任意预设幂次的常数倍。结合固定阶矩可把该事件并入余项。传感器真标准差的先验碰到两道截断边界，不能对 $\hat s$ 作相同处理。

记 $\bar Z=F(x,a)g_a$，式 (3) 代入学生特征有

$$
 Z^\pm=\pm\bar Z+Z_1+O_p(K^{-1}),\qquad
 \|Z_1\|_p=O(K^{-1/2}).
$$

$Z_1$ 两端一致，含偶部斜率和初态估计的奇扰动乘奇部斜率。对 $\partial_\theta Z$，直接斜率导数的主项来自式 (3)。通过初态估计求导时，$\partial_\theta\hat x_{\mathrm{ev}}/b=O_p(K^{-1/2})$ 乘奇部斜率，在平均时抵消，$\partial_\theta\hat x_{\mathrm{od}}/b=O_p(K^{-1})$。分母导数更小。故

$$
 \begin{split}
 S_{\mathrm{ev}}&=F(x,a)F(x,a)^\top g_a^2+O_p(K^{-1}),\\
 T_{\mathrm{ev}}&=Aq(t)\,F(x,a)I_\chi(a)+O_p(K^{-1}).
 \end{split} \tag{4}
$$

若只用自然正轨，同样两式的余项为 $O_p(K^{-1/2})$。此处的 $O_p$ 对矩阵可取 Frobenius 范数，维数始终固定。

### 4.3　全斜率投影和实际程序的关系

[gram_sensor.py](gram_sensor.py) 从整个工作观测 $\widetilde Y$ 中减去给定四维实斜率 $f=L_\alpha(\widetilde Y)$ 的高斯线性条件均值。其协方差为

$$
 \operatorname{Cov}(\widetilde Y_j,f\mid\chi)
 =\alpha_j\operatorname{diag}_\ell(s_\ell I_2)
  +r^2\sum_{i<j}\beta_i\,G G^\top .
$$

程序旋转到初态径向和切向后，对径向两个标量及切向二阶共钟矩阵分别求逆，等价于四维高斯投影。剩余向量 $v$ 在给定 $\chi$ 后与 $f$ 独立，故基于 $v$ 的上下文和分母可以用于构造**严格居中**的条件二次项。工作模型不必等于真实微步的条件分布。

从 $r^2\beta_i=O(K^{-3/2})$ 可见相邻投影量的差为 $O_p(K^{-3/2})$，$\nabla\widetilde Y$ 中的过程贡献为 $O_p(K^{-1})$。因此其方差估计与第 4.2 节的 $a$ 相差 $O_p(K^{-1})$。用残差均值更新初态时，扰动为 $O_p(K^{-1/2})$ 且在反号后严格换号，把两端条件控制相加平均即可消去首阶扰动。由此式 (4) 同样适用于这套全斜率控制。

原程序还用静态有效分母 $s+Q$，其中 $Q_\ell=\lambda(2E[d_\ell]+\nu_\ell^2|x_\ell|^2)/(6K^2)$。它是工作近似，$Q$ 对 $\chi$ 可见且与两模真测噪尺度独立。这里需要的是 $Q=O(K^{-2})$ 及分母下界。只要同一个 $Q$ 用于控制与先验积分，就不会通过这项引入物理模型偏差。

## 5　补偿随机分母与截断边界

### 5.1　双矩控制

原始样本矩为 $(S,T)$。令 $a$ 由第 4 节的正交测噪残差给出。先减去两个条件均值为零的项，

$$
 \begin{split}
 C_S&=F(x,a)F(x,a)^\top\big[g_a^2-V_\chi(a)\big],\\
 C_T&=A(q(t)-1/3)F(x,a) I_\chi(a).
 \end{split}
$$

第一个条件于 $\chi,a$ 用高斯二阶矩，第二个用 $E q(t)=1/3$。代入式 (4)，配对样本的剩余矩为 $\mathcal H(\chi,a)+O_p(K^{-1})$。上节的全斜率投影版本把条件期望改为其自己的均值和分母，给予同样的阶。再减去 $\mathcal H(\chi,s+Q)-E\mathcal H(\chi,s+Q)$。若在这里停止，$\mathcal H(\chi,a)-\mathcal H(\chi,s+Q)$ 仍有 $O_p(K^{-1/2})$ 的偶扰动。仅仅把自然创新反号会把这一项复制两次，在相同预算下可能增大方差。

### 5.2　一次修正及边界调换

先看一模。将 $V=V_\ell^e$，$s=\sigma^2$，$Q=Q_\ell$，$a_{\rm lo}=a_0^2,\ a_{\rm hi}=a_1^2$。定义

$$
 o(s,V,Q)=\operatorname{clip}(sV+Q,a_{\rm lo},a_{\rm hi})-(sV+Q).
$$

$J_\ell(\chi)$ 是矩对 $\mathcal H(\chi,a)$ 对**学生分母** $a_\ell$ 的偏导，在 $a=s+Q$ 处取值，保留第一实参中的真测噪方差。去掉 $J_\ell(\chi)s_\ell(V_\ell^e-1)$ 精确居中。只减一次项会留下截断误差 $J_\ell o$。靠近边界时其幅度可以达到 $K^{-1/2}$，发生概率也可为 $K^{-1/2}$，单纯截断余项的二阶矩一般只能保证 $O(K^{-3/2})$。

效果来自对这个窄区间重新积分。给定 $V,Q$ 和其他静态量，$\sigma$ 仍在 $[a_0,a_1]$ 上均匀。设触发区间为 $I_c$，长度占比为 $p_c$。对于 $Q\ge0$，下界触发需要 $V<1-Q/a_0^2$，上界触发需要 $V>1-Q/a_1^2$，二者互斥。将原始秩 $u=(\sigma-a_0)/(a_1-a_0)$ 映到 $I_c$ 内同一秩，得 $\sigma'$，其他静态量不变，记更新后静态量为 $\chi'$。则

$$
 C_{\rm clip}=J_\ell(\chi)o(s,V,Q)-p_c J_\ell(\chi')o((\sigma')^2,V,Q)
$$

在给定其余静态量和 $V$ 后均值为零。$p_c\le C(|V-1|+Q)$ 且 $|o|\le C(|V-1|+Q)$。前者可由 $V$ 在一附近时区间端点 $\sqrt{(a_{\rm lo,hi}-Q)_+/V}$ 的局部 Lipschitz 性及其余情形 $p_c\le1$ 得到。因此第二项在 $L^p$ 中为 $O(K^{-1})$。对 $\mathcal H$ 在正下界的分母上作一次泰勒展开，剩余二次项也为 $O_p(K^{-1})$。用 $sV+Q$ 替代 $sV$ 对工作矩仅有 $O_p(K^{-2})$ 的影响。对两模相加得到配对矩的 $O_p(K^{-1})$ 误差。

[第一版实现](gramaudit_anti.py)和[含有效分母的实现](gramaudit_aug.py)分别使用 $Q=0$ 和原主线的 $Q$。这里的分母修正依赖已知的独立均匀先验。如果传感器标准差对每个实验固定而未知，从全区间重排到截断区间会改变目标，该步不再成立。

### 5.3　不线性化分母响应的控制

用于独立验证的主版本还把完整非线性变化纳入条件积分。每次只变一个分母，依照第一模、第二模顺序把 $s+Q$ 改成 $\operatorname{clip}(s V^e+Q)$。写 $\Delta_\ell(\sigma,V)$ 为该步前后的 $\mathcal H$ 之差。保持其余参数不变，$J_\ell(\sigma)$ 取该步起点的分母导数。$J_\ell$ 可依赖已改变的前一模尺度，仍独立于当前 $V=V_\ell^e$。

将当前 $\sigma$ 轴分成触发区间及未触发区间，后者再等分成两段。区间 $I_i$ 的长度占比为 $p_i$，$\sigma_i$ 是原始秩在 $I_i$ 中的对应点。使用

$$
 C_\ell^{\mathrm{full}}
 =\Delta_\ell(\sigma,V)-
 \sum_i p_i\left[\Delta_\ell(\sigma_i,V)
        -J_\ell(\sigma_i)\sigma_i^2(V-1)\right]. \tag{5}
$$

按 $\sigma$ 积分，所有区间中同秩点的加权平均恰好恢复该分布的积分。故给定 $V$ 和其他量后右侧均值为 $(V-1) E_\sigma[J_\ell(\sigma)\sigma^2]$。再对 $V$ 积分即得零。不能在取第一步条件期望之后就宣称零。每个未触发区间的括号是二阶余项，触发区间按长度付出额外一阶，因此加权和为 $O_p(K^{-1})$。这一步只对静态矩作评估，不需要额外求解原始动力学。

### 5.4　解析基线会有多强

式 (4) 加上精确居中的式 (5) 立即推出

$$
 (M_K,B_K)=E\mathcal H(\chi,s+Q)+O(K^{-1})
          =(M^0_K,B^0_K)+O(K^{-1}).
$$

两个 $O(\cdot)$ 都是固定范数下的确定性界。由式 (1) 的特征值下界得到 $\|v_K-v^0_K\|=O(K^{-1})$。即使不采用本次的配对训练，这个偏差界仍说明原工作先验如何随 $K$ 变准。若 $n$ 小、解析读出已经接近总体最优，训练只会有很小的潜在收益。

### 5.5　在哪些条件下训练确实能超过解析读出

还需回答一个比降低训练方差更强的问题。如果解析读出已经足够准，训练是否值得。下面给出一个可证的正例。设 $\delta=\sqrt{\lambda}$，限制 $0<\delta\le1$，所有 $O(\cdot)$ 均对这一区间一致。$m=1,2,3$，一维或五维读出均可。令 $\mathbf e_0$ 为常数分量，$v^0_K$ 可以取式 (1) 的读出，或有效分母 $s+Q$ 的精确积分读出。记 $\partial_r R_\ell$ 为第 $r$ 个模态对应的复导数。出现共轭变量的分量对共轭变量求导，常数分量记为零。将证明

$$
 \begin{split}
 K\mathbf e_0^\top(M_K v^0_K-B_K)
  &=D_m+O(\sqrt\lambda)+o(1),\\
 D_m&=\frac A{36}
 \left(\frac{45}{16}E h_\chi+
       2E\sum_{\ell,r}\frac{s_r}{s_\ell}\left|\partial_rR_\ell(x)\right|^2\right)>0.
 \end{split} \tag{5a}
$$

式中 $o(1)$ 随 $K\to\infty$。该式没有将 $\lambda=0$ 定义成一个训练任务，因为 $b$ 在零点消失。先取足够小的固定正 $\lambda$，再令 $K$ 足够大即可得到读出误差的严格下界。

**对小参数一致的奇偶展开。** 将第 4 节的 $r$ 写成 $\delta/K$。先记测噪均值为 $\eta=\sigma\bar e$、测噪斜率为 $f_0=\sigma\sum\alpha_j e_j$，再记 $f_\delta=L_\alpha(\widetilde Y)=f_0+O_p(\delta)$，$a=\operatorname{clip}(s V^e)$。用 $D=b^{-1}\partial_\theta$ 标记归一化导数。重做式 (2) 至 (3) 的估计，保留 $\delta$ 后得到

$$
\begin{array}{ll}
 \hat x_{\rm ev}=x+O_p(\delta^2/K+K^{-2}),&
 \hat x_{\rm od}=\eta+O_p(\delta/\sqrt K+K^{-2}),\\
 L_{\alpha,\rm ev}=O_p(\delta^2/\sqrt K),&
 L_{\alpha,\rm od}=f_\delta+O_p(\delta/K),\\
 D\hat x_{\rm ev}=R(x)/(2\sqrt K)+O_p(K^{-3/2}),&
 D\hat x_{\rm od}=O_p(\delta/K+K^{-2}),\\
 D L_{\alpha,\rm ev}=C_K R(x)+O_p(\delta^2/K+K^{-2}),&
 D L_{\alpha,\rm od}=O_p(\delta/\sqrt K),\\
 \hat s^\pm=a+O_p(\delta/K+K^{-3/2}),&
 D\hat s^\pm=O_p(K^{-3/2}).
\end{array}
$$

这里需特别检查 $D L_{\alpha,\rm ev}$ 的常数项。对任一周期及其内部的读数，将无测噪物理位移对 $\theta$ 的导数先除以 $\delta^2/K^2$。参数只在带 $\delta^2/K^2$ 的力项中出现，所以这一步不引入发散常数。纯载波情况下，第 $j$ 个周期的归一化切向读数为 $jR(x)+d(x)+d_0(x)\mathbf1_{j=0}$。固定相位下每周期内部的受力偏移相同，首半踢对随后全部周期提供同一偏移，故只余常数和首个周期的差别。两项被中心斜率消掉或压到 $O(K^{-2})$，后者使用 $\alpha_0=O(K^{-1/2})$ 和 $(\delta^2/K^2)/b=K^{-3/2}$。对非零过程扰动，状态奇部是 $O_p(\delta/\sqrt K)$，偶部相对 $x$ 为 $O_p(\delta^2/K)$。切向奇扰动的原始量级为 $O_p(\delta^3/K^{3/2})$，切向偶扰动扣掉纯载波响应后为 $O_p(\delta^4/K^2)$。具体地，奇部由 $\delta/K$ 乘已累积的 $O_p(\delta^2/K)$ 切向并鞅求和，或由 $\delta^2/K^2$ 乘状态奇部再求和得到。偶部再多一次奇扰动，或者由 $\delta^2/K^2$ 乘状态偶偏移和力的二阶余项得到。单周期第三阶 Taylor 项是三次或一次创新，在两端相加时奇项消去。等价地，可在每个微步直接将旋转写成确定旋转乘 $\cos(\delta z/K)$ 与 $\sin(\delta z/K)$ 两项，偶项偏移受 $C\delta^2z^2/K^2$ 控制，奇项中心化且为 $O_p(\delta/K)$。这也处理了当前周期内部的读数。测噪差分投影仍只花 $O_p(K^{-3/2})$，物理相邻增量变成 $O_p(\delta/K)$。圆盘截断事件可对所有所需阶数统一忽略。

**截距正规方程。** 给定静态量，$\eta$ 与 $(f_0,V^e)$ 独立，后两个也独立。$R_\ell(x)$ 对每个复模态分别是全纯或反全纯的多项式，圆对称高斯的非零纯幂均值为零。因此

$$
 E[R_\ell(x+\eta)\mid\chi]=R_\ell(x),\quad
 E[|R_\ell(x+\eta)|^2\mid\chi]
 =|R_\ell(x)|^2+\frac2K\sum_r s_r|\partial_rR_\ell(x)|^2+O(K^{-2}).
$$

对 $g^2$ 和 $Dg$ 使用上表。第一项保留 $f_\delta$ 的精确过程交叉协方差。其余涉及初态扰动的期望中，单个奇扰动与奇斜率平方相乘会在配对平均后消去。两个初态奇扰动与奇斜率平方相乘的项为 $O_p(K^{-1})$，只在这些二阶项内将 $\hat x_{\rm od}$ 换为 $\eta$、$f_\delta$ 换为 $f_0$，代价 $O_p(\delta/K+K^{-3/2})$。初态偶偏移、斜率奇误差、真实分母残差均在该误差内。偶斜率的平方为 $O_p(\delta^4/K)$，它与主奇斜率的交叉需再乘一个奇扰动才能留下。对于 $Dg$，$D\hat x_{\rm ev}$ 乘主奇斜率的项在两端消去，余下的二阶项在传感极限含 $f_0$ 的一次幂，独立中心化使其均值为零。$DL_{\alpha,\rm od}$ 也需要与一个奇扰动相乘，故误差至多 $O_p(\delta/K)$。$D\hat s$ 可直接忽略到指定阶。计算 $B_K$ 时乘 $Aq(t)$，上表的主要项均与 $t$ 独立。得到

$$
 \begin{split}
 \mathbf e_0^\top M_K\mathbf e_0
  &=E V_\chi(a)
   +\frac{2C_K}{K}E\sum_{\ell,r}
      \frac{s_\ell s_r}{a_\ell^2}|\partial_rR_\ell(x)|^2
   +O(\delta/K+K^{-3/2}),\\
 \mathbf e_0^\top B_K
  &=(A/3)E I_\chi(a)+O(\delta/K+K^{-3/2}).
 \end{split}
$$

用 $a$ 替代 $s$ 时，一次中心项的期望为零，二阶余项及边界项的均值为 $O(K^{-1})$。故 $E[J_\chi(a)-J_\chi(s)]=O(K^{-1})$，该过程项在正规方程中还乘 $\delta^2 H_K$。同一论证给出全矩差 $O(K^{-1})$ 并对上述小参数区间一致。由 $v_K^0=(A/3)\mathbf e_0+O(\delta^2)$，只需计算截距的测噪项。$Q=O(\delta^2/K^2)$ 对式 (5a) 无影响。

**边界常数。** 单模令 $s=\sigma^2$，$\sigma$ 在 $[a_0,a_1]$ 上均匀，$V=V^e$，$a=\operatorname{clip}(sV)$。$V$ 是两个独立实高斯二次型之和经归一化后的变量。未投影差分 Gram 的平方迹为 $6K-8$，去掉一个斜率方向只改变 $O(1)$。所有特征值一致有界，故 $\sqrt K(V-1)\Rightarrow N(0,3/2)$，二阶矩也收敛。这可由对角化后的独立加权 $\chi^2_2$ 变量直接应用 Lyapunov 中心极限定理。由第 4 节的高阶矩界，正负两半的二阶矩都趋于 $3/4$。

用 $\Delta=a-s$ 展开，

$$
 \frac{s}{a^2}-\frac1a=-\frac{\Delta}{s^2}
      +\frac{2\Delta^2}{s^3}+O(|\Delta|^3).
$$

第一项中 $\Delta$ 的内部部分 $s(V-1)$ 均值为零。设 $u=a_0^2,\ v=a_1^2$，真实方差密度 $p_s(r)=1/(2(a_1-a_0)\sqrt r)$。固定 $V$ 在一的邻域，将边界外溢量按真方差积分，在两道边界上分别得到

$$
 E_s[(a-sV)/s^2]
 =\tfrac12 p_s(u)(V-1)_-^2-\tfrac12 p_s(v)(V-1)_+^2+O(|V-1|^3).
$$

例如下边界触发区间为 $[u,u/V]$，区间长与最大外溢量分别是一阶，积分给出三角形面积中的 $1/2$。远离一的事件用高阶矩控制。因 $p_s(u)-p_s(v)=1/(2a_0a_1)=E[s^{-1}]/2$，第一项乘 $K$ 后贡献 $-3E[s^{-1}]/16$。第二项的截断只改变三阶，乘 $K$ 后贡献 $3E[s^{-1}]$。于是

$$
 K E[s/a^2-1/a]\ \longrightarrow\ (45/16)E[s^{-1}].
$$

将此式代入截距正规方程即得式 (5a)。由总体谱上下界，存在正的 $\lambda_0$，使每个固定 $0<\lambda<\lambda_0$ 都满足 $\|v_K^0-v_K\|\asymp K^{-1}$。这里没有给出可直接用于实验分组的 $\lambda_0$ 数值。结合下一节的配对上界，可以在这些工况上用足够大的固定训练预算，严格改善未训练解析读出的总体期望风险。该结论针对这里的零阶工作读出。若另行构造含首阶偏差校正的解析读出，比较需重做。

## 6　从矩的误差到读出的风险

### 6.1　固定系数和交叉拟合

把第 5 节的校正全部用系数一减去，得到单个样本或单个图对的校正矩 $(\tilde S,\tilde T)$，均值为 $(M_K,B_K)$。用 $p$ 阶矩记

$$
 \|\tilde S-M_K\|_p+\|\tilde T-B_K\|_p\le C_p a_K,\qquad
 a_K=K^{-1/2}\ \text{或}\ K^{-1}.
$$

前者对应原单轨版，后者对应本次完整反号与分母修正版。图对之间独立，固定全控制的矩均方误差至多为 $C a_K^2/n$，成本为二时把常数乘二。

在 [gram_fit.py](gram_fit.py) 的主拟合中，四个控制的参数是在另一折上学得。训练折的原始矩先给出读出 $v$ 和非负度量矩阵 $P$。原始 Gram 的经验均值做固定谱下限，因此 $P$ 的范数有统一上界，$v$ 也有统一固定阶矩。将控制记作 $(A_c,X_c,W_c,R_c)$，定义

$$
 D=(W_c,R_c,-A_c v,-X_c v),\qquad U=T-S v .
$$

各列是向量。拟合使用样本中心化后的 $D,U$，目标为 $P$ 度量下的残差平方加朝 $\mathbf1$ 收缩的正岭惩罚。程序的每坐标惩罚权重至少为 $.002\times.001$。把最优目标与取 $\mathbf1$ 的目标相比，

$$
 c\|\widehat\alpha-\mathbf1\|^2
 \le C\,\overline{\|(\tilde T-B_K)-(\tilde S-M_K)v\|^2}.
$$

样本均值中心化的平方和不超过减任意常数后的平方和，所以右侧可减去总体中心。用 Cauchy–Schwarz 和四阶矩，即使 $v$ 来自同一折，也得到 $E\|\widehat\alpha-\mathbf1\|^2=O(a_K^2)$。截断到包含一的区间保持该界。含分母修正时，把对应矩校正放进 $A_c,W_c$ 即可。

在作用折上，这个偏移乘以独立的零均值控制样本平均，二阶矩为 $O(a_K^2/n)$。两折结果互相依赖，不影响用三角不等式合并。若岭系数随 $K$ 消失、中心改为零、权重区间排除一，或引入另外的偏差标签，不能直接套用这个论证。

### 6.2　谱下限与积分精度

校正后经验 Gram 可能有负特征值。对称阵的特征值截到 $[\epsilon_0,\infty)$ 等于 Frobenius 范数下投影到闭凸集 $\{M\succeq\epsilon_0 I\}$，对足够大的 $K$ 该集合包含 $M_K$。程序采用 $\max(10^{-7},.08\lambda_{\min}(M_{\rm ref}))$，这里 $M_{\rm ref}=E\mathcal H_S(\chi,s+Q)$，固定 $\lambda$ 时下界正且小于总体最小特征值。写 $\Pi$ 为投影，则

$$
 \|\widehat v-v_K\|\le\epsilon_0^{-1}\left[
 \|\widehat B-B_K\|+\|\Pi(\widehat M)-M_K\|\|v_K\|\right],
 \qquad nE\|\widehat v-v_K\|^2=O(a_K^2). \tag{6}
$$

由此得到第 2 节的两条训练上界。无谱保护的带符号经验 Gram 不能仅凭均值接近就保证逆矩。

若先验矩求积有确定性误差 $\zeta$，受限强度下式 (6) 的右侧改为 $O(a_K^2+n\zeta^2)$。要作无限维数或无限样本的陈述，需精确中心或令 $\zeta=O(a_K/\sqrt n)$。当前程序用固定有限阶规则，只对所算窗口核对求积误差。实际浮点运算也不能支持无限小的误差阶。

### 6.3　向解析读出收缩的变体

[gram_safe.py](gram_safe.py)把校正样本记为 $(M_i,B_i)$，$Q=M_{\rm ref}^{-1/2}$，$v^0=M_{\rm ref}^{-1}B_{\rm ref}$。设 $e_i=Q(B_i-M_i v^0)$，$d$ 为其平均，$q=Q\bar M Q$。设 $q_f$ 将相对谱截断到固定下限 $0<f<1$，并令

$$
 \widehat \sigma^2=\frac{\sum_i\|e_i-d\|^2}{n(n-1)},\quad
 \rho_s=\left(1-\frac{\kappa_s\widehat \sigma^2}{\|d\|^2}\right)_+,\quad
 \widehat v_s=v^0+\rho_s Q q_f^{-1}d .
$$

$d=0$ 时将增量直接定为零。$\kappa_s\ge0$ 固定。对 $q$ 的总体形式有 $QM_KQ\to I$，因此第 6.2 节的闭凸投影论证也适用于不收缩版本。由 $(1-\rho_s)^2\|d\|^2\le\kappa_s\widehat\sigma^2$，两种解的差平方至多为 $C\kappa_s\widehat\sigma^2$。即使两折之间存在依赖，取固定中心 $Q(B_K-M_K v^0)$，第 6.1 节的逐个样本二阶矩界仍给出 $E\widehat \sigma^2=O(a_K^2/n)$。每一组有相同数量样本的八组版也成立，把组内样本按所属作用折拆开，对每一部分利用独立于拟合折的样本平均，再用三角不等式合并即可。

因此该收缩保留第 6.2 节的渐近阶。它可能以有限样本偏差换取更低风险。上述证明不给出有限样本逐点优越性，也没有把两折相关数据的 $\widehat\sigma^2$ 当成严格无偏的训练误差。

### 6.4　两个可推广条件

若修改学生，使真实测噪支持与截断位置保持固定间隔，例如将截断界放宽至 $[a_0^2/2,2a_1^2]$，则由 $V^e-1$ 的全阶矩可将触发概率压到任意固定的逆幂次。此时减去一次修正 $J_\ell s_\ell(V_\ell^e-1)$ 即可得到相同的配对阶。第 1 节独立验证仍使用原先的硬边界。

若取神经读出 $b\,g\,f_\phi(\hat\Gamma)$，$\hat\Gamma$ 为两个作用量和两测噪估计，$f_\phi$ 在这些量上有一致有界的光滑导数。对固定 $\phi$，归一化风险一半的梯度是

$$
 E\left[g^2 f_\phi\nabla_\phi f_\phi
  -\frac{A q(t)}b\,\partial_\theta(g\nabla_\phi f_\phi)\right] .
$$

将第 3 至 5 节中控制矩的 $F F^\top$ 换为 $f_\phi\nabla_\phi f_\phi$，$F$ 换为 $\nabla_\phi f_\phi$，同时对分母修正使用新函数的真实导数。若函数及所需混合偏导在测噪和作用量紧区间上有界，工作矩期望能精确计算，则对固定参数，校正梯度保持有限步无偏，单轨和反号的每批均方误差上界分别为 $O(1/(nK))$ 和 $O(1/(nK^2))$。该陈述对使用新独立样本的一步梯度成立。反复用同一批路径拟合网络、改用包含时序通道的网络，或以非凸训练后的泛化风险为目标时，都需另行论证。

## 7　为何精确后验训练的普通最小二乘仍有误差下界

### 7.1　一个只用可见读数的立方对比

以下固定 $\lambda>0$，不能把常数一致地延伸到 $\lambda=0$。定义

$$
 \gamma_j=\frac{u_j^3-c_Ku_j}{\sqrt K},\quad c_K=\frac{3K^2-7}{20K^2},\quad
 P_K=\prod_{a=1}^3(1-a^2/K^2),\qquad
 \beta_j^\gamma=\sum_{i>j}\gamma_i .
$$

直接按整数幂求和，

$$
 \mathbf1^\top\gamma=\alpha^\top\gamma=0,\quad
 \|\gamma\|^2=P_K/2800,\quad
 \beta^\top\beta^\gamma/K^2=-P_K/16800,\quad
 \|\beta^\gamma\|^2/K^2=P_K(1+11/K^2)/252000. \tag{7}
$$

$K=2,3$ 时此对比退化，$K\ge4$ 时非零。用 $\gamma$ 替代 $\alpha$ 得到可见统计量 $g_3$，初态估计、分母和共振方向都保持不变。其工作模型对应量为 $g_3^0=\langle R(x)/s,\sum\gamma_j\widetilde Y_j\rangle$。同理定义 $g^0$。由第 4 节的单轨估计可得 $g_3-g_3^0=O_p(K^{-1/2})$。由于 $\gamma$ 还与仿射时间趋势正交，$\partial_\theta g_3/b=O_p(K^{-1/2})$，因此

$$
 E[\eta_K(Y)g_3]/b=E[tg_3]/b=A E[q(t)\partial_\theta g_3]/b\longrightarrow0.
$$

与此相对，白测噪对两个对比的协方差为零，累计过程激励经由 $\min(s,t)$ 核留下的协方差为

$$
 E[g^0g_3^0\mid\chi]=-\lambda P_K j_\chi/16800 .
$$

令 $v_\infty=(A/3)(\mathcal I+(\lambda/10)\mathcal U)^{-1}\mathcal I\mathbf e_0$，由式 (1) 和第 5.4 节知 $v_K\to v_\infty$。记 $r_K=\eta_K(Y)/b-Z^\top v_K$。则

$$
 E[r_K g_3]\longrightarrow \frac{\lambda}{16800}v_\infty^\top\mathcal U\mathbf e_0>0. \tag{8}
$$

严格性需要考虑所有上下文方向的符号，不能仅由 $\mathcal U$ 正定直接推出。取 $a=\lambda/10>0$，

$$
 \mathcal I(\mathcal I+a\mathcal U)^{-1}\mathcal U
  =(\mathcal U^{-1}+a\mathcal I^{-1})^{-1}\succ0.
$$

因此式 (8) 中的二次型在 $\mathbf e_0$ 上严格为正。一维读出只需将两个矩阵换成各自的左上元素。

### 7.2　统一矩界与近零截断

为了把式 (8) 变成读出影响方差的正下界，先说明 $\eta_K(Y)/b$ 的一致矩界。将物理创新和静态量都固定，只看测噪。对任意 $|t|\le1$，同一创新下的两条无测噪物理读数之差在白化空间的总长度不超过 $Cb$。这是因为有界力、旋转保范和固定的测噪下界给出单个周期至多 $C\tau$ 的参数差。相对零参数的联合似然比为 $\exp(d_t^\top e-\|d_t\|^2/2)$，$\|d_t\|\le Cb$。对固定阶 $p$，它与一的 $L^p$ 距离为 $O(b)$，并且任意固定正负阶矩有界。

条件于观测、再对先验平均，记边际混合密度比为 $D$，带权 $t$ 的密度比为 $N$。条件 Jensen 得到 $E_0 D^{-p}\le C_p$，且 $\|N\|_{p,0}=O(b)$，后者用 $E t=0$。所以 $E|\eta_K/b|^p=b^{-p}E_0[|N|^p D^{1-p}]\le C_p$。全部固定阶的 $g,g_3,Z,r_K$ 矩也有界。

给定 $\chi$，$g^0$ 是中心正态，方差至少为 $C_Kh_\chi\ge c>0$。由 $g-g^0=O_2(K^{-1/2})$，

$$
 P(|g|<\delta_0)\le C\delta_0+C/(K\delta_0^2).
$$

先取足够小的固定 $\delta_0>0$，再取充分大的 $K$。由 Hölder，$E[r_K g_3\mathbf1_{|g|<\delta_0}]$ 的绝对值小于式 (8) 极限的一半。在补集上用 $g_3/g$ 检验，Cauchy–Schwarz 给出

$$
 c_\lambda\le
 \|g r_K\|_2\left\|(g_3/g)\mathbf1_{|g|\ge\delta_0}\right\|_2
 \le \|g r_K\|_2\,\|g_3\|_2/\delta_0 .
$$

故 $E\|Z r_K\|^2\ge E[g^2 r_K^2]\ge c'_\lambda>0$。这个截断步骤很重要，因为直接用 $1/g$ 的二阶矩一般发散。

### 7.3　有限样本的普通最小二乘

用精确标签做普通最小二乘，记经验 Gram 为 $M_n$，记 $D_n=n^{-1}\sum_i Z_i r_{K,i}$。正规方程保证 $E D_n=0$。有

$$
 n E\|D_n\|^2\ge c'_\lambda,\qquad
 E\|D_n\|^4\le C_\lambda/n^2.
$$

取事件 $G_n$ 为 $M_n$ 的谱在一个固定紧正区间内，区间下端严格大于谱下限且小于总体最小特征值。固定维数和一致矩界给出 $P(G_n^c)=O(1/n)$。用 Cauchy–Schwarz，$nE[\|D_n\|^2\mathbf1_{G_n^c}]=O(n^{-1/2})$。在 $G_n$ 上 $\widehat v-v_K=M_n^{-1}D_n$，且 $M_n$ 最大特征值一致有界。于是对充分大的 $n,K$ 有

$$
 n E\|\widehat v-v_K\|^2\ge c''_\lambda>0. \tag{9}
$$

这一论证也允许经验谱太小时使用预先规定的回退。$\lambda=0$、读出包含能精确表达后验的特征、或学生改用足够丰富的非线性函数类时，式 (8) 都可能失效。真实场景中能否获得已知先验、模拟器创新与解析积分，是这些效率比较的条件。

### 7.4　加强结论。用四阶见证消去小分母

上一证明只用了可见的 $g_3$。下面给出不除以 $g$ 的第二条证明，可处理所有样本量下的普通最小二乘，并可算出风险下界常数。这里只使用工作模型的高斯四阶矩，无须对后验的高阶矩作假设。

记 $\Gamma=(|x_1|^2,|x_2|^2,s_1,s_2)$，$\hat\Gamma$ 由观测均值和测噪估计代入。$F_0=F(\Gamma)$，$h=h_\chi$ 都只依赖 $\Gamma$。对这些量给定后，保留共振角、热强度、时钟速度及共钟标记的随机性。令

$$
 \bar j=E[j_\chi\mid\Gamma],\quad j_v=\operatorname{Var}(j_\chi\mid\Gamma),\quad
 C=1/12,\ H=1/120,\ L=1/2800,\ \kappa=-1/16800,\ H_3=1/252000 .
$$

这些条件矩有闭式。设 $p=|x_1|^2,u=|x_2|^2$，$a=|R_1|^2/s_1^2$，$d=|R_2|^2/s_2^2$，$y=2^{-m-1}m^2p^m u$，$k=s_1^{-2}+s_2^{-2}+(s_1s_2)^{-1}$，$z=(s_1s_2)^{-1}$。则

$$
 \begin{split}
 \bar j &= E[d_\ell]\,(a+d)+\tfrac12 y E[\nu_1^2]k,\\
 j_v &= \operatorname{Var}(d_\ell)(a^2+d^2)
      +\tfrac38 y^2 E[\nu_1^4]\,(k^2+z^2)
      -\tfrac14 y^2(E[\nu_1^2])^2 k^2 .
 \end{split}
$$

这是对热强度的独立性、共钟的二点混合及 $\cos^2,\cos^4$ 的相位平均分别计算所得。$d$ 为本式中的无量纲系数，$d_\ell$ 为热扩散。定义

$$
 \bar V=C h+\lambda H\bar j,\quad
 \bar W=L h+\lambda H_3\bar j,\quad
 \bar c=\lambda\kappa\bar j,\qquad
 M=M_\infty,\quad R_*=v_\infty^\top M v_\infty>0.
$$

取任意在先验区间上光滑且有界的标量 $f(\Gamma)$。为保证观测代入时分母有界，可先把估计作用量截到 $[.3,2.3]$，真作用量仍在内区间。可见统计量取

$$
 \zeta_f=f(\hat\Gamma)\big(g g_3-2\bar c(\hat\Gamma)\big).
$$

用 $E[\eta_K Z\zeta_f]/b=AE[q(t)\partial_\theta(Z\zeta_f)]/b$。式 (3) 给出 $\partial_\theta \hat\Gamma/b=O_p(K^{-1/2})$，$\partial_\theta g/b=C h+O_p(K^{-1/2})$，$\partial_\theta g_3/b=O_p(K^{-1/2})$。乘积求导的主项是 $F_0 f C h(2g^0g_3^0-2\bar c)$，其条件均值趋于零。因而

$$
 E[\eta_K Z\zeta_f]/b\longrightarrow0 .
$$

对固定 $\chi$，工作模型的两个对比是联合高斯。记极限条件方差为 $V=C h+\lambda H j_\chi,\ W=L h+\lambda H_3j_\chi$，交叉协方差为 $c=\lambda\kappa j_\chi$。四阶矩公式给 $E[(g^0)^3g_3^0\mid\chi]\to3Vc$ 和 $E[(g^0g_3^0)^2\mid\chi]\to VW+2c^2$。再对 $\Gamma$ 条件化，得

$$
 \begin{split}
 k_0&=-(\bar V\bar c+3\lambda^2\kappa H j_v)>0,\\
 d_0&=(v_\infty^\top F_0) k_0 F_0,\qquad
 Q_0=\bar V\bar W+2\bar c^2+\lambda^2(HH_3+2\kappa^2)j_v,\\
 E[Z r_K\zeta_f]&\longrightarrow E[d_0 f],\qquad
 \operatorname{Var}(\zeta_f)\longrightarrow E[Q_0 f^2]-(E[\bar c f])^2 .
 \end{split} \tag{10}
$$

这里 $Q_0=E[(g^0g_3^0-2\bar c)^2\mid\Gamma]$ 取了极限。$k_0$ 的方差项系数为三，因为有三种高斯配对。选 $f=-1/\bar c$，所得统计量仅比 $-g g_3/\bar c$ 多一个常量。它的极限方差记为 $V_\zeta=E[Q_0/\bar c^2]-1$。在真先验区间上 $\bar j$ 有正下界，固定 $\lambda>0$ 时 $V_\zeta$ 有限，且

$$
 \rho=\lim E[v_K^\top Z r_K\zeta_f]
 = R_*+3\lambda H E\left[(v_\infty^\top F_0)^2 j_v/\bar j\right]\ge R_*.
$$

若 $\widehat v$ 是**任意**普通最小二乘解，即使经验 Gram 奇异，仍有 $M_n(\widehat v-v_K)=D_n$。记 $\bar\zeta_{f,n}$ 为该见证减总体均值之后的样本平均。独立性和 $E[Z r_K]=0$ 给出

$$
 E[v_K^\top M_n(\widehat v-v_K)\bar\zeta_{f,n}]
  =E[v_K^\top Z r_K\zeta_f]/n .
$$

又有 $E[\|M_n v_K\|^2\bar\zeta_{f,n}^2]=O(1/n)$，这里只用可见特征和见证的一致四阶矩。因此对充分大的 $K$ 和**所有 $n\ge1$**，普通最小二乘均满足 $n E\|\widehat v-v_K\|^2\ge c_\lambda$。该结论包括伪逆。对固定相对谱下限且总体谱有正间隙的回归，写 $\Pi(M_n)(\widehat v-v_K)=D_n-(\Pi(M_n)-M_n)v_K$。截断启用需要 $\|M_n-M_K\|$ 超过某个固定常数。用四阶矩界得 $\|\Pi(M_n)-M_n\|_{L^2}=O(1/n)$，故见证等式仅多出 $O(n^{-3/2})$，结论对充分大 $n$ 成立。任意回退仍以第 7.3 节的论证为准。

同时令 $n,K\to\infty$，用 $M_K$ 范数作 Cauchy–Schwarz。因为 $E\|M_n-M_K\|^4=O(n^{-2})$ 和 $E|\bar\zeta_{f,n}|^4=O(n^{-2})$，有 $nE[\|M_K^{-1/2}M_n v_K\|^2\bar\zeta_{f,n}^2]\to R_*V_\zeta$。于是

$$
 \liminf \frac{n E[\mathcal R(\widehat v)-\mathcal R(v_K)]}{b^2R_*}
 \ \ge \frac{\rho^2}{R_*^2 V_\zeta}\ \ge \frac1{V_\zeta}>0 . \tag{11}
$$

这条下界只利用一个可见统计量，不声称常数紧。对很小的 $\lambda$，$V_\zeta$ 可非常大，不能把严格渐近优势直接转写成有限窗口的实用优势。

### 7.5　同类见证中最强的向量下界

对每个坐标分别选择式 (10) 的 $f$，可以避免由单一读出方向损失信息。令

$$
 a_f=E[\bar c^2/Q_0],\qquad z_f=E[d_0\bar c/Q_0],\qquad
 T_*=E[d_0d_0^\top/Q_0]+\frac{z_f z_f^\top}{1-a_f}.
$$

$Q_0\ge3\bar c^2$，故 $a_f\le1/3$。向量函数 $f_*(\Gamma)=(d_0+\bar c z_f/(1-a_f))/Q_0$ 的各分量都满足前节条件。逐项代入即可检查 $E[d_0 f_*^\top]=T_*$，且向量见证的极限协方差也为 $T_*$。对任意向量 $l$，式 (10) 中的泛函 $f\mapsto l^\top E[d_0 f]$ 在该方差内积中由 $l^\top f_*$ 表示。因此其相关平方除方差的上确界为 $l^\top T_* l$。这只在所述见证族内最优。

令 $\Delta_n=\widehat v-v_K$。对每个坐标 $j$ 取 $l=M^{-1/2}\mathbf e_j$，将普通最小二乘正规方程乘以对应的中心化见证平均。等价地，对向量平均 $\bar\zeta_{*,n}$ 直接应用

$$
 nE[\Delta_n^\top M_n M^{-1}\bar\zeta_{*,n}]\longrightarrow
       \operatorname{tr}(M^{-1}T_*).
$$

而 $nE\|M_K^{-1/2}M_n M^{-1}\bar\zeta_{*,n}\|^2$ 趋于同一数值，理由与式 (11) 的四阶矩替换相同。Cauchy–Schwarz 给出

$$
 \liminf \frac{n E[\mathcal R(\widehat v)-\mathcal R(v_K)]}{b^2}
 \ \ge \operatorname{tr}(M^{-1}T_*)
 \ \ge \frac{v_\infty^\top T_* v_\infty}{R_*}
 \ \ge \frac{\rho^2}{R_* V_\zeta}. \tag{12}
$$

由于被积量只依赖两个作用量和两个测噪尺度，[数值下界脚本](gramaudit_bound.py)可直接作四维求积。式 (12) 是固定学生和指定估计器的风险下界，不适用于任意采用后验信息的算法。

## 8　独立实现和自检记录

[静态积分与对比公式](gramaudit_moments.py)给出的[立方恒等式](results/gramaudit_contrasts.csv)对 $K=4$ 至 $2048$ 的选定窗口最大数值误差 $8.89\times10^{-16}$。两个正定矩阵的乘积恒等式通过一维、五维及三种频比的校验。

[独立微步与分母校验](gramaudit_check.py)分开测试了传感器投影、控制项、物理轨迹和特征导数。

- [15 个组合的有限差分](results/gramaudit_local.csv)中，直接物理回放最大差 $5.53\times10^{-14}$。参数切向和特征切向相对四阶中心差分的最大绝对差分别为 $2.57\times10^{-10},3.89\times10^{-7}$。独立随机方向的特征导数相对差 $3.69\times10^{-9}$。分母导数相对差 $2.16\times10^{-10}$，斜率投影后的尺度归一化误差 $2.23\times10^{-16}$。
- [每一微步的直接伴随](results/gramaudit_micro.csv)保留真实阻尼、失谐、32 个采样位置和首半踢。测试围绕零耦合与零过程创新的原始物理切线，$\lambda=1$、三种频比、共钟与独立时钟。$K=768$ 时，斜率信号相对偏差最多 $5.13\times10^{-4}$，立方信号与斜率主量的比值最多 $1.55\times10^{-9}$，斜率与立方的交叉过程协方差相对偏差最多 $.00634$。这验证了工作矩的近似性质。
- [截断边界的分段积分](results/gramaudit_clipping.csv)将真实标准差先验在截断位置分开，固定尺度因子 $V=.001$ 至 $100$，核对一次修正的零均值。相对条件积分残差最大 $8.74\times10^{-11}$。

这里的局部自检未使用新的重训比较数据。

[全斜率与条件积分自检](gramaudit_projection_check.py)用 $4K\times4K$ 的稠密协方差直接投影，涵盖独立和共钟两种设计。[24 组投影结果](results/gramaudit_projection.csv)的残差与分块公式最大差 $1.16\times10^{-14}$，残差与斜率的交叉协方差最大绝对值 $2.44\times10^{-14}$。对两模测噪支持分段作 40 点 Gauss–Legendre 积分后，[72 组秩修正结果](results/gramaudit_nonlinear_ranks.csv)中，式 (5) 及一次版的 Gram 和梯度条件均值核对相对差分别小于 $1.14\times10^{-14},9.06\times10^{-16}$。这些检查固定 $V$ 时核对的是给定 $V$ 后的剩余一次项，随后对 $V$ 平均才为零。

[隐变量条件矩](results/gramaudit_bound_local.csv)用独立的相位、热、钟求积检验 $\bar j,j_v$，最大相对差 $4.45\times10^{-16}$。[四维积分](results/gramaudit_bound.csv)的 40 阶至 48 阶变化至多 $1.52\times10^{-13}$。下表列出[式 (12) 右侧除以 $R_*$](results/gramaudit_bound_summary.csv)，五维学生。

| $\lambda$ | $m=1$ | $m=2$ | $m=3$ |
|---|---:|---:|---:|
| .0003 | .000726 | .00370 | .00930 |
| .1 | 9.506 | 13.21 | 16.82 |
| 1 | 13.48 | 16.89 | 21.07 |
| 8.64 | 14.02 | 17.34 | 21.58 |

这是 $n$ 倍相对超额风险的渐近下界，不能作为任意给定 $n,K$ 的数值保证。下界可能超过一，因为不等式左侧乘了 $n$。这里没有用到任何计算真实后验的程序。

[分母边界脚本](gramaudit_bias.py)从固定 $V$ 时按 $\sigma$ 积分得到精确分段表达，再用[独立自适应积分](results/gramaudit_bias_check.csv)校验。对每个 $K$ 使用 65536 组新测噪，[边界常数](results/gramaudit_bias.csv)作二阶控制后，在 $K=12,48,192,768,1536,3072$ 分别为 $3.475,2.881,2.790,2.788,2.790,2.796$，$K=3072$ 组的标准误约 $.00054$。该组仍有可分辨的有限步偏差，理论极限为 $2.8125$。[式 (5a) 对应的 $D_m$](results/gramaudit_bias_coefficients.csv)分别是 $12.5524,18.5766,24.0653$。

[真实非线性立方对比](gramaudit_cubic.py)直接计算有限 $K$ 的 $E[tg_3]/b=AE[q(t)D g_3]$ 和 $E[Zg_3]$。对第二项，工作模型的纯测噪斜率与立方测噪正交。即使 $V^e$ 依赖立方测噪，斜率测噪仍独立且中心化。因而交叉过程矩可用 $\lambda\kappa_K F J_\chi(a)$ 的已知条件积分作控制，$\kappa_K=-P_K/16800$。这与第 5 节一样可以对分母做先验秩校正。[对比导数自检](results/gramaudit_cubic_local.csv)最大差 $8.81\times10^{-9}$，交叉协方差相对差低于 $3.00\times10^{-15}$。

[实际非线性估计](results/gramaudit_cubic.csv)使用独立新种子，每个设计通常取 2048 个反号锚点，$K=3072$ 时取 512 个。报告 $E[tg_3]/b-v_K^\top E[Zg_3]$ 的插入估计和一阶影响标准误，并留有两折交叉代入及固定 $v_K^0$ 的线性估计。代入逆矩并不严格无偏。$K=3072$、五维读出、$m=1,3$、$\lambda=.0003,.1,1$ 的六组中，实际估计除以正工作见证的比值约为 $.9996$ 至 $1.0017$。短窗口差别很大，$K=12,m=3,\lambda=1$ 的五维比值约为 $7.97$，标准误约 $17.17$，不足以从样本确定见证符号。

[固定强度的误差阶实验](gramaudit_rate.py)每组抽 3072 个独立锚点，按每个锚点所需物理轨迹数对方差归一化。考察的量是工作矩白化后的 $\tilde T-\tilde S v^0$ 的样本方差迹，除以工作读出能量。以下用 $K=384,768,1536,3072$ 的四个点作双对数最小二乘拟合。详见[原始结果](results/gramaudit_rate.csv)及[斜率](results/gramaudit_rate_power.csv)。

| $\lambda$ | $m$ | 原单轨 | 仅反号 | 反号加分母修正 |
|---:|---:|---:|---:|---:|
| .0003 | 1 | −.955 | −.952 | −1.955 |
| .0003 | 2 | −1.084 | −1.082 | −2.022 |
| .0003 | 3 | −.841 | −.839 | −1.808 |
| .1 | 1 | −1.021 | −1.063 | −1.859 |
| .1 | 3 | −.769 | −.941 | −2.298 |
| 1 | 1 | −1.821 | −.974 | −2.681 |
| 1 | 3 | −1.003 | −1.065 | −1.681 |

弱激励三组接近第 6 节的预期阶，直接反号未呈现额外一阶。$\lambda=1,m=1$ 的原单轨某组中一个锚点就贡献了约 82% 的方差估计，不能用拟合斜率替代理论证明。对 $\lambda=.0003,K=3072$，式 (5a) 归一化截距偏差的观测值除以 $D_m$，三个频比分别约为 $.932,.950,1.009$，相应标准误约 $.028,.038,.050$。固定小 $\lambda$ 留有 $O(\sqrt\lambda)$ 项，三者不必精确等于一。

## 9　独立训练验证

[独立复核](results/gramaudit_trial_sanity.csv)核对 15360 行原始拟合记录、100608 个不重复的输入流和参数流种子，并重算所有主检验。20 阶与 36 阶工作矩积分的最大相对差为 $2.99\times10^{-9}$。这个差值衡量中心精度，不能直接当作拟合风险误差条。以主指标比较，在 24 个设计上得到下列结果。

| 新方法 | 均值占优组数 | Holm 配对 $t$ 显著占优 | Holm 符号显著占优 | 方差比中位 | 谱下限触发数 |
|---|---:|---:|---:|---:|---:|
| 单轨加非线性分母修正 | 19 | 13 | 12 | .578 | 1 |
| 反号配对加非线性分母修正 | 16 | 11 | 10 | .459 | 9 |

每种方法共有 $24\times32\times2=1536$ 次拟合。两组 Holm 检验均没有显著负项。未显著的负项仍需保留，某些组有很大的尾部风险。单轨和反号分别有 20 组和 22 组在删去任意一个重复后仍保持均值同号。将留出端改为原单轨控制、原始物理切向、真实参数乘特征时，相对于主指标的配对差均值除以该差的标准误，最大绝对值分别为 $2.33,2.01,2.42$。这些噪声更大的留出量用于检查方向和异常，不足以逐项确认主结果。

**有限窗口反例。** $m=3,K=12,\lambda=.1$ 时，反号的训练方差约为基准的 612 倍。$m=3,\lambda=1$ 时，$K=12,48$ 分别约为 783、230 倍。这些例子已使用第 6 节的绝对谱下限，仍会因带符号 Gram 接近奇异而产生大误差。相反，$K=768,\lambda=.1$ 时，$m=1,3$ 的方差比分别约为 $.0124,.0244$。可见长窗口表现与短窗口风险明显不同。

**未训练的解析读出。** 另将两种方法与 `gram_sensor.law` 直接解比较，48 项组成独立的探索性检验族。两种方法的均值都只在 $\lambda=.0003$ 的四组超过解析读出，这四组分别通过 Holm 配对检验。另外 20 组的均值均低于解析读出，单轨有 11 组、反号有 6 组显著落后。即使在这四个正例中，未经 $b^2$ 归一化的原始平方损失改善也只有约 $5.6\times10^{-15}$ 到 $8.4\times10^{-10}$。这是检验训练方差与小信号尺度的证据，不能按绝对预测精度宣传。

[独立计时代码](gramaudit_cost.py)只调用所需的前向和切向，反号时复用同一工作高斯投影。[15 组回放](results/gramaudit_cost_check.csv)在使用同一个抽样块布局后与主验证版本读出一致。初次计时自检误把半批抽样视为整批抽样的前一半，修复了最后一个分块的随机流布局后才计时。[七轮轮换顺序](results/gramaudit_cost_raw.csv)的[中位结果](results/gramaudit_cost_summary.csv)显示，同等 1024 条物理轨迹下，单轨新法总时间约为原单轨的 $1.05$ 至 $1.26$ 倍，反号新法为 $.75$ 至 $.88$ 倍。反号节省了独立原始抽样和工作投影。计时包含先验积分并排除首次即时编译，机器上存在其他实验负载，不应外推绝对秒数。

## 10　更强解析对照与后续独立核验

### 10.1　第二轮验证方案

第 9 节正例都在传感器噪声主导的弱激励区。为检查更强的确定性积分能否消去原有优势，[有限测噪先验](gramaudit_sensor_prior.py)保留了数据均值、差分方差、斜率和分母导数之间的有限 $K$ 关系。[小规模试运行](results/gramaudit_sensor_pilot.csv)只用于确定程序可运行，以及短窗谱保护仍有必要。以下计划在第二轮完整新种子运行前固定。

- [第二轮验证程序](gramaudit_sensor_trial.py)的主要比较限定为第 9 节中四个 $\lambda=.0003$ 组。附加 $\lambda=.1,1$ 各自的 $K=192,m=1,3$ 作为机制检查。每组有 32 个独立重复、每个重复两池交叉留出，训练总成本 1024 条物理轨迹。种子 $3189700000+30000i+700u+300j+3k$，参数流再加一。
- 基准为无训练有限测噪积分读出。正差代表受训方法更好。主要方法是第 9 节两种新法，以及四种热钟和测噪反号组合等权平均的有限测噪控制 `sensor_four`，每组训练 256 个独立锚点。四组乘三法组成 12 项 Holm 双侧配对 $t$ 检验族和同样大小的符号检验族。原解析读出、单次及双次测噪控制、向先验收缩等用于解释。
- 主要留出矩用另一池的 `sensor_four` 固定修正和加密数值积分。另存原单轨物理切向、上一轮配对校正及有限测噪单次和双次留出。该轮是新问题的检验，不能替换或合并第 9 节原结果。

第二轮验证方案至此固定。

### 10.2　保留有限窗口的测噪关系

第 5.5 节给出首阶偏差，提示可将其来源直接纳入工作矩。以下给出确定性先验的推导。对单模，令 $D_\theta=b^{-1}\partial_\theta$，$e_j$ 为标准复测噪。把原始扩散强度连续地取向零，初始旋转和有界耦合在一阶的受力响应保留。无测噪的归一化切向读数有精确表达

$$
 D_\theta Y_j\big|_{0+}=d_x(x)+\alpha_j R(x),\qquad
 d_x(x)=\frac{d_{\rm first}(x)+(K-1)R(x)/2}{K^{3/2}}.
$$

$d_{\rm first}$ 为第一个周期按归一化微步 $1/L$ 并保留首半踢计算的解调切向。第 5.5 节允许的首周期额外偏移在此采样器中恰为零。原因是初相位的速度踢不影响当下的位移读数，后续自由旋转读数按同一载波解调，第一周期和以后各周期看到同一个半踢偏移。其余每个完整周期在相同相位产生 $R(x)$，对初始作用量支持上的未饱和受力这是精确的有限求和恒等式。

保留传感器均值估计和原始差分方差。令

$$
 \begin{split}
 \hat x^\sharp&=\operatorname{proj}_{1.6}(x+\sigma\bar e),\\
 V&=\|\nabla e\|^2/[4(K-1)],\qquad
 a=\operatorname{clip}(sV,a_0^2,a_1^2),\\
 f^\sharp&=\sigma\sum_j\alpha_j e_j+\frac{\sqrt\lambda}K\sum_j\beta_j W_j .
 \end{split}
$$

$V$ 是此处的原始测噪二次型，区别于第 4 节去掉斜率后独立化的 $V^e$。$D_\theta\hat x^\sharp$ 是圆盘投影对 $d_x(x)$ 的作用。取 $D_\theta f^\sharp=C_K R(x)$，$D_\theta a$ 使用上述切向读数直接微分得到。代入特征和切向的原式，得到工作矩 $S^\sharp,T^\sharp$。$\lambda>0$ 时的额外过程项只保留慢激励斜率，它与测噪独立。该工作过程与真实微步在有限 $\lambda$ 下不必同分布。若其总体矩可以精确积分，对差值加回积分仍对真实物理矩无偏。

**差分二次型与斜率的相关性。** 用正交 DCT-II 的非恒定坐标 $k=1,\ldots,K-1$，记标准复测噪系数为 $e_k^*$，$E_k=|e_k^*|^2/2$ 是独立均值一的指数变量。定义

$$
 \omega_k=\frac{4\sin^2(\pi k/(2K))}{2(K-1)},\quad
 z_k=-\frac{2\sqrt2\cos(\pi k/(2K))}{4K^2\sin^2(\pi k/(2K))}
           \mathbf1_{k\ {\rm odd}}.
$$

$\omega_k$ 为归一化差分 Gram 特征值，$z_k$ 为 $\alpha$ 的 DCT 系数，$\sum z_k^2=C_K$。于是

$$
 V=\sum\omega_k E_k,\qquad
 H_e=\sum z_k^2 E_k,\qquad
 J_e=\sum\omega_k z_k^2 E_k .
$$

给定所有 $E_k$ 后，测噪相位独立均匀，斜率测噪每个实坐标的方差为 $sH_e$。同时

$$
 D_\theta a=\mathbf1_{\rm active}\,\sigma
      \sum_k \omega_k z_k\,\operatorname{Re}[\overline{e_k^*}R(x)],
$$

其中 $\mathbf1_{\rm active}$ 指原始方差位于两道截断边界内。斜率与该导数的交叉矩正含 $sJ_e$。若把测噪分母当成同斜率独立，$H_e$ 和 $J_e$ 中这两处贡献都会出错。$E H_e=C_K$，$E J_e=1/(2K^3)$。

令 $F=F(\hat x^\sharp,a)$，$\widehat R=R(\hat x^\sharp)$，$L_\ell=\operatorname{Re}[\overline{\widehat R_\ell}R_\ell(x)]$。对非恒定测噪相位、过程激励及 $t$ 平均后，工作矩的条件形式为

$$
 \begin{split}
 E_* S^\sharp&=F F^\top
  \left[\sum_\ell s_\ell H_{e,\ell}\frac{|\widehat R_\ell|^2}{a_\ell^2}
      +\lambda H_K J_\chi(\widehat R/a)\right],\\
 E_* T^\sharp&=\frac A3\sum_\ell L_\ell
 \left[\frac{C_K F}{a_\ell}
 +\mathbf1_{{\rm active},\ell}s_\ell J_{e,\ell}
   \left(\frac{\partial_{a_\ell}F}{a_\ell}-\frac F{a_\ell^2}\right)\right].
 \end{split}
$$

这里 $J_\chi(\widehat R/a)$ 表示将第 3 节的方向 $k$ 换成 $\widehat R/a$，过程时钟方向仍由真实初态 $x$ 决定。$D_\theta\hat x^\sharp$ 所乘斜率在给定测噪均值和能量后仍中心化，因此其条件期望为零，逐样本校正时仍保留该项。

**三条一维逆变换。** 以正号特征函数约定，$V$ 的密度、由 $H_e$ 加权的密度、由 $J_e$ 加权的密度对应

$$
 \varphi(\xi)=\prod_k(1-i\xi\omega_k)^{-1},\qquad
 \varphi(\xi)\sum_k\frac{z_k^2}{1-i\xi\omega_k},\qquad
 \varphi(\xi)\sum_k\frac{\omega_k z_k^2}{1-i\xi\omega_k}.
$$

[程序](gramaudit_sensor_prior.py)对中心化标准化后的 $V$ 使用离散傅里叶逆变换。三条加权密度分别积分，避免在尾部用极小密度作除法。按真标准差分层，在两道边界宽度约 $K^{-1/2}$ 的区域增加积分点。对每个标准差节点，将作用量及均值测噪的积分与非恒定测噪积分分开。初态相位平均后，每个矩项分解为两个单模期望的乘积。例如写 $x_\ell=\sqrt{p_\ell}e^{i\varphi_\ell}$、$\hat x_\ell^\sharp=y_\ell e^{i\varphi_\ell}$，共钟交叉项包含

$$
 \frac{\sqrt{p_1p_2}|y_1|^{2m-2}\operatorname{Re}(\overline{y_1}\overline{y_2})}
      {a_1a_2}.
$$

均值测噪的虚部对称，按单模积分后可将两个实部相乘。该项的系数已含共钟概率 $1/2$。所有精确性陈述均针对连续积分。数值实现还需报告变换网格和各项求积加密误差。

### 10.3　分别翻转两类创新的控制

固定 $t$ 和静态量，让 $z=\pm1$ 翻转所有热钟创新，$e=\pm1$ 翻转所有传感器创新。此处 $e$ 用作符号。取四个组合，记对两符号的平均为 $\mathcal P$。新增的训练量是

$$
 \widetilde S^\sharp=M^\sharp+\mathcal P(S-S^\sharp),\qquad
 \widetilde T^\sharp=B^\sharp+\mathcal P(T-T^\sharp),
$$

其中 $M^\sharp=E S^\sharp,B^\sharp=E T^\sharp$。每个锚点成本四次前向与切向。各个符号保持原边际，故中心精确时任意有限 $K$ 都能无偏估计两个矩。还可只使用 $(+,+)$ 或两个同时反号的组合。四次版要检验的是额外消去过程与测噪交叉项的价值。

下面补充小 $\lambda$ 的误差界。令 $\delta=\sqrt\lambda\le1$，$K\ge12$。忽略概率小于任意固定逆幂的圆盘截断事件。令 $x_0=x+e\eta$，$L_0=e f_0+z f_p$，其中 $f_0$ 是纯测噪斜率，$f_p=O_p(\delta)$ 是工作过程的斜率。第 5.5 节对原始微步的奇偶分解改为只对过程作奇偶分解，可写成

$$
 \begin{array}{lll}
 \hat x=x_0+z u_1+u_2,& u_1=O_p(\delta/\sqrt K),& u_2=O_p(\delta^2/K),\\
 L_\alpha=L_0+z l_1+l_2,&l_1=O_p(\delta/K),&l_2=O_p(\delta^2/\sqrt K),\\
 D_\theta\hat x=d_x+z w_1+w_2,&w_1=O_p(\delta/K),&w_2=O_p(\delta^2/K^{3/2}),\\
 D_\theta L_\alpha=C_K R+z h_1+h_2,&h_1=O_p(\delta/\sqrt K),&h_2=O_p(\delta^2/K).
 \end{array}
$$

这些系数与两种符号无关。相邻周期的无测噪位移差，奇部为 $O_p(\delta/K)$，偶部为 $O_p(\delta^2/K^{3/2})$。其归一化切向在减去 $K^{-3/2}R$ 后，奇部为 $O_p(\delta/K^{3/2})$，偶部为 $O_p(\delta^2/K^2)$。这些差分界分别来自每周期一次随机旋转量乘状态或已累积切向，以及本周期的直接受力。因而原始未截断的方差相对 $sV$ 有如下四项分解，

$$
 ze\,O_p(\delta/K)+e\,O_p(\delta^2/K^{3/2})
      +z\,O_p(\delta^3/K^{5/2})+O_p(\delta^2/K^2).
$$

原始方差切向扣除 $eD_\theta(sV)^\sharp$ 后，同样四项依次为 $O_p(\delta/K^{3/2}),O_p(\delta^2/K^2),O_p(\delta/K^{5/2}),O_p(\delta^2/K^{5/2})$。其中 $D_\theta(sV)^\sharp$ 指利用位移切向对原始测噪读数计算的切向，等于 $\sigma\operatorname{Re}[(e_{K-1}-e_0)^*R(x)]/[2(K-1)K^{3/2}]$，量级 $O_p(K^{-5/2})$。

若没有跨越硬截断边界，写 $Z=A(\hat x,\hat s)L_\alpha$，即 $A$ 包含响应、分母和上下文，均为有界光滑函数。用上表作一阶 Taylor 展开，二阶余项的 $L^2$ 范数至多为 $C\delta^2/K$。在 $S$ 中单个 $z$ 奇项平均为零。还需检查两个较大的交叉项。$l_2$ 乘 $e f_0$ 的项需要再乘 $A(x_0,a)$ 中关于 $e$ 的奇部，代价 $K^{-1/2}$。$z u_1$ 乘 $ez f_0 f_p$ 的项也有同一代价。剩余项至少是 $\delta^2/K$ 量级的小量，例如 $l_1 f_p$ 和 $u_1^2$。对切向使用
$D_\theta Z=A D_\theta L_\alpha+(A_xD_\theta\hat x+A_sD_\theta\hat s)L_\alpha$。
其中 $h_1$ 需要再乘 $u_1$ 或方差扰动，$w_1$ 需要再乘 $f_p$，$l_2$ 已乘 $d_x=O(K^{-1/2})$。故这一部分的平均差也为 $O_2(\delta^2/K)$。

最后处理跨越截断边界。把上面各余项的绝对值按相应量级除去，取一个统一上界 $U\ge1$。可选 $U$ 不依赖两模真标准差并且各固定阶矩一致有界，因为无测噪微步与标准差独立，测噪只按有界标准差作线性缩放。若跨界，某模的 $sV$ 与一条边界相差至多 $C\delta U/K$。当此宽度小于下边界的一半，$V$ 有正下界，故对给定其余创新的均匀标准差，跨界条件概率至多 $C\delta U/K$。宽度较大时用概率至多一也能得到同一界。截断值的一阶展开残差至多 $C\delta U/K$，只在跨界时出现，其 $L^2$ 范数为 $O((\delta/K)^{3/2})$。切向在跨界时还可能损失 $O_p(K^{-5/2})$ 的初始项，同样的条件积分给出 $O(\sqrt\delta/K^3)$。圆盘截断贡献可对任意指定 $N$ 压到 $O_N(K^{-N})$。合并可得有限测噪四次校正的矩方差界

$$
 E\|\widetilde S^\sharp-M_K\|^2+E\|\widetilde T^\sharp-B_K\|^2
 \le C\left(\frac{\lambda^2}{K^2}+\frac{\lambda^{3/2}}{K^3}
           +\frac{\sqrt\lambda}{K^6}\right)+C_N K^{-N}.
$$

对精确中心、独立锚点和第 6 节的谱下限，读出均方误差再除以锚点数 $n/4$。对固定正 $\lambda$，这个推导主要改善小 $\lambda$ 时的常数，$K$ 的保证仍为二次。它也表明有限测噪先验本身更接近真实物理矩，因此有限预算下训练能比其提高多少需要重新检验。

### 10.4　独立自检与第二轮结果

[传感器局部自检](gramaudit_sensor_check.py)把零过程切向按 32 微步直接回放。条件于均值及各非恒定 DCT 模的能量后，用独立傅里叶相位正交表直接积分斜率平方与导数，另以拉普拉斯变换核验三条密度。[36 组结果](results/gramaudit_sensor_local.csv)的去均值切向、Gram、梯度和密度变换误差分别低于 $1.70\times10^{-14},3.40\times10^{-15},1.19\times10^{-14},1.32\times10^{-14}$。

[独立离散联合积分](gramaudit_sensor_joint.py)另外构造 13 个三元组，包含作用量、传感器标准差和加权能量，枚举两模组合、共轭测噪均值、相位和共钟项。用[45 组结果](results/gramaudit_sensor_joint.csv)检查单模分解，两个矩的最大相对差分别约为 $8.23\times10^{-16},1.14\times10^{-14}$。[逐样本回放](results/gramaudit_sensor_control.csv)核对[有限传感器控制](gramaudit_sensor_control.py)的特征、切向和四种反号，最大差小于 $3.77\times10^{-13}$。

[有限测噪积分加密](results/gramaudit_sensor_prior_check.csv)将工作网格由 8192 加至 16384 点，均值测噪的每个实分量 Gauss–Hermite 积分由 10 加至 16 点，标准差分段和作用量也加密。$K=12$ 时读出的相对差最大约 $6.26\times10^{-11}$，$K=48$ 至 $3072$ 的选定窗口相对差均低于 $6.0\times10^{-13}$。初版标准差只用一个全局求积，在长窗口会错过边界薄层，分段后才达到这一精度。这些数值是两套网格的差，尚未证明严格积分误差上界。

**第二轮主要比较全部反向。** 在 [12 项预设比较](results/gramaudit_sensor_trial_primary.csv)中，原单轨修正和反号修正四组均为 0/32 胜。有限测噪四次校正也没有一组在 1024 条物理训练预算下超过无需训练的有限测噪积分基准。两种 Holm 校正都支持全部 12 项负向差异。下表取有限测噪积分基准减受训方法的平方风险差，单位为 $b^2$，正差才支持训练。

| $m,K$ | 原单轨加分母修正 | 原反号加分母修正 | 有限测噪四次校正 | 四次校正胜数 | 四次校正 Holm $p$ |
|---|---:|---:|---:|---:|---:|
| 1,12 | $-5.24\times10^{-4}$ | $-1.16\times10^{-3}$ | $-2.58\times10^{-5}$ | 2/32 | .000187 |
| 3,12 | $-3.14\times10^{-3}$ | $-6.21\times10^{-3}$ | $-5.30\times10^{-4}$ | 3/32 | .0489 |
| 1,512 | $-1.05\times10^{-6}$ | $-9.34\times10^{-7}$ | $-7.64\times10^{-9}$ | 8/32 | .00328 |
| 3,512 | $-4.24\times10^{-6}$ | $-4.43\times10^{-6}$ | $-1.53\times10^{-7}$ | 2/32 | .00328 |

改用有限测噪单次、双次留出，12 项均值同号。用上一轮配对留出时同号 11 项，直接物理切向留出时同号 9 项。直接留出的相对标准误尤其大。四次校正的 $m=3,K=12$ 组有较大离散性，配对 $t$ 结果接近 .05 阈值，符号检验 Holm 值约 $5.11\times10^{-6}$。各项估计及标准误保留在[完整结果](results/gramaudit_sensor_trial_summary.csv)，逐组数据见[分片一](results/gramaudit_sensor_trial_2_0.csv)和[分片二](results/gramaudit_sensor_trial_2_1.csv)。

这四个原有正例的训练获益，主要可由有限测噪偏差解释。给定模拟器、学生和已知先验，只证明比粗略的工作读出更好并不足以说明需要训练。将 $\lambda$ 增大也不能自动解决这个问题。机制组的 $m=3,K=192,\lambda=1$ 中，有限测噪四次校正有 8 次绝对谱下限触发，归一化平均差约 $-.352$。相对谱保护加向先验收缩后，许多更新实质为零，极小浮点差值的符号没有实际解释。

### 10.5　大样本核对解析读出还剩多少可训练空间

[另行取样核验](gramaudit_sensor_budget.py)为 $K=12$ 的每个频比取 131072 个独立锚点，$K=512$ 的每个频比取 65536 个。每个锚点四次物理模拟。这里只考察在完整测噪积分读出上做一次白化更新，不将这个估计当作第 10.4 节完整矩求逆的重训结果。为便于比较，记 $Q=(M^\sharp)^{-1/2}$，$v^\sharp=Q^2 B^\sharp$，$R_\sharp=(v^\sharp)^\top B^\sharp$，定义

$$
 C_i=Q\mathcal P(S_i-S_i^\sharp)Q,\qquad
 E_i=Q\mathcal P\big[(T_i-T_i^\sharp)-(S_i-S_i^\sharp)v^\sharp\big]/\sqrt{R_\sharp}.
$$

设 $C=E C_i,\ \mu=E E_i,\ V=\operatorname{Cov}(E_i)$。若每次训练预算为 $n$ 条物理轨迹，使用 $n/4$ 个独立锚点，记 $\bar E$ 为训练均值。对更新 $v^\sharp+Q\sqrt{R_\sharp}\bar E$，相对于 $v^\sharp$ 的期望风险改善除以 $b^2R_\sharp$，精确等于

$$
 G_n=\mu^\top(I-C)\mu-\frac4n\operatorname{tr}[(I+C)V].
$$

这是把总体平方损失在确定的工作读出处展开，再对训练集取期望得到的恒等式。它依赖精确工作积分。样本估计中用互不相同的下标计算 $E_i^\top E_k$、$E_i^\top C_j E_k$、$E_i^\top C_j E_i$ 等乘积，避免把同一个有限样本均值直接平方的正偏。独立枚举 9 个样本的全部不同下标，与快速求和公式最大差 $4.45\times10^{-16}$。大样本结果按每 1024 个锚点分组，报告删组标准误，同时保留组内分别估计再取均值的稳健性检查。

| $m,K$ | $G_\infty$ | 删组标准误 | $G_{1024}$ | $G_{65536}$ |
|---|---:|---:|---:|---:|
| 1,12 | $1.36\times10^{-6}$ | $3.44\times10^{-7}$ | $-2.84\times10^{-5}$ | $8.92\times10^{-7}$ |
| 3,12 | $1.45\times10^{-5}$ | $2.72\times10^{-6}$ | $-1.79\times10^{-4}$ | $1.15\times10^{-5}$ |
| 1,512 | $8.75\times10^{-11}$ | $8.92\times10^{-11}$ | $-1.29\times10^{-8}$ | $-1.15\times10^{-10}$ |
| 3,512 | $-7.02\times10^{-11}$ | $3.19\times10^{-10}$ | $-9.91\times10^{-8}$ | $-1.62\times10^{-9}$ |

[总体结果](results/gramaudit_sensor_budget_summary.csv)显示，$K=12$ 的两组有可测的未解释部分。由点估计得到的一步更新盈亏平衡预算约为 2.25 万、1.37 万条物理轨迹。$G_{65536}$ 的点估计虽为正，先逐组估计再合并时，两个均值均未超过各自标准误的两倍。$K=512$ 组对剩余偏差甚至没有稳定的正估计，不能给出可靠的预算阈值。无偏平方估计量可以有负数。三阶 U 统计量接近退化时，常规删组区间也不宜作精确覆盖率保证。原始充分统计量保存在[第一组](results/gramaudit_sensor_budget_0.csv)、[第二组](results/gramaudit_sensor_budget_1.csv)、[第三组](results/gramaudit_sensor_budget_2.csv)、[第四组](results/gramaudit_sensor_budget_3.csv)。

四组新的 $G_{1024}$ 均为负，支持第 10.4 节的限制。不能由此断言物理训练在任意样本量下都不可能超过这个解析基准。该结论取决于这里的物理参数收缩、固定五维读出、精确传感器先验及一阶更新选择。

## 11　与已有工作的关系

- 物理模型来自朱位秋等关于[拟可积 Hamilton 系统随机平均](https://doi.org/10.1115/1.2789009)的研究思路。弱阻尼、弱随机激励及内共振使慢作用量和共振角成为合适的描述。这里进一步保留原始创新与工作过程的逐样本配对，推导特定采样器的有限步矩界。旧有平均方程本身不提供第 4 至 7 节的学习结论。
- 最接近的回归工作是 Qian、Kang、Sella 和 Chaudhuri 的[多保真线性回归](https://www.aimsciences.org/article/doi/10.3934/fods.2024049)。其[作者版第 3 节](https://arxiv.org/pdf/2403.08627#page=8)把设计二阶矩视为已知或近似已知，主要控制设计与响应的交叉矩。当前问题的真实设计矩也未知，测量噪声、隐状态及随机分母同时进入两端。第 5 节给出了用同一次物理模拟校正两端的特定构造。
- [Dixon 等对多个统计量的控制变量协方差公式](https://doi.org/10.1137/23M1607994)和 [Maurais 等在 ICML 2023 的多保真协方差估计](https://proceedings.mlr.press/v202/maurais23a.html)说明联合控制多个矩和保持正定都有先例。后者使用对数欧氏几何。这里控制后允许样本 Gram 暂时不定，再对最终求解设置谱下限。
- [Buja 等关于回归模型近似误差的研究](https://projecteuclid.org/journals/statistical-science/volume-34/issue-4/Models-as-Approximations-II--A-Model-Free-Theory-of/10.1214/18-STS694.full)和 [Azriel 等的半监督线性回归](https://doi.org/10.1080/01621459.2021.1915320)已指出随机设计和条件均值的非线性会影响最小二乘效率。后者还证明在相应条件下使用额外设计信息可有严格渐近优势。第 7 节的具体问题是物理模拟中能否在缩短时间尺度下，仍然由可见量验出该误差，并给出明确的正下界。
- [Takahashi 和 Yoshida 的渐近展开控制变量](https://doi.org/10.14490/jjss.35.171)以及 [Giles 和 Szpruch 的随机微分方程反对偶多层 Monte Carlo 方法](https://doi.org/10.1214/13-AAP957)都早于本次构造。后者交换布朗子步。这里同时反号三类独立创新，保留物理参数，将有界先验引起的分母截断效应独立补偿。只有在该学生、观测器和先验下的误差阶得到本稿推导。

因此宜把可检验的研究贡献限定在共振慢创新如何确定同时校正两个矩的结构、有限微步误差阶、带硬边界分母的反号补偿，以及针对该学生的严格比较。控制变量、反对偶和随机设计误差都属于已有思想，本次检索也不构成全面的首创性证明。

有限传感器积分还使用了 [Strang 关于 DCT 与二阶差分谱的推导](https://doi.org/10.1137/S0036144598336745)，以及 [Imhof 对高斯二次型分布的傅里叶计算](https://doi.org/10.1093/biomet/48.3-4.419)所代表的经典方法。这里另需对斜率二阶矩和分母切向同时构造加权变换。

## 12　复查方法

在当前环境的 `resoss_adaptive` 目录执行。所有脚本均通过 `common.py` 限制数值库线程数。验证主表使用两个独立进程，各自处理一半重复。串行执行下列两条命令可生成相同的两个分片。已有完整分片会被识别并跳过，独立复跑宜在单独工作副本中保留空的同名结果目录。

```powershell
python -X utf8 -B -u -W error gramaudit_moments.py
python -X utf8 -B -u -W error gramaudit_check.py
python -X utf8 -B -u -W error gramaudit_projection_check.py
python -X utf8 -B -u -W error gramaudit_validation.py 0 2
python -X utf8 -B -u -W error gramaudit_validation.py 1 2
python -X utf8 -B -u -W error gramaudit_validation.py summary 2
python -X utf8 -B -u -W error gramaudit_sanity.py
python -X utf8 -B -u -W error gramaudit_bound.py
python -X utf8 -B -u -W error gramaudit_bias.py
python -X utf8 -B -u -W error gramaudit_rate.py
python -X utf8 -B -u -W error gramaudit_cubic.py
python -X utf8 -B -u -W error gramaudit_cost.py
```

[分片一](results/gramaudit_trial_2_0.csv)与[分片二](results/gramaudit_trial_2_1.csv)保留每个训练及留出组的分数。各行的 `elapsed_group` 是共用物理数据且包含所有算法的一组总时间，不能用作任一算法的独立速度。确认性主检验见[预设比较](results/gramaudit_trial_primary.csv)。[全部方法](results/gramaudit_trial_summary.csv)含 256 预算及机制分解。[独立重算](gramaudit_sanity.py)重新核对种子、统计单位、符号、小数尺度、方差比和 Holm 值，另将解析基线作为一个明确分开的探索性检验族。

第二轮及独立大样本复核命令如下。各分片分别写入新文件。第二轮的 `pilot` 是开发试算，独立验证无需依赖该表。

```powershell
python -X utf8 -B -u -W error gramaudit_sensor_prior.py
python -X utf8 -B -u -W error gramaudit_sensor_check.py
python -X utf8 -B -u -W error gramaudit_sensor_joint.py
python -X utf8 -B -u -W error gramaudit_sensor_control.py
python -X utf8 -B -u -W error gramaudit_sensor_trial.py pilot
python -X utf8 -B -u -W error gramaudit_sensor_trial.py 0 2
python -X utf8 -B -u -W error gramaudit_sensor_trial.py 1 2
python -X utf8 -B -u -W error gramaudit_sensor_trial.py summary 2
python -X utf8 -B -u -W error gramaudit_sensor_budget.py 0
python -X utf8 -B -u -W error gramaudit_sensor_budget.py 1
python -X utf8 -B -u -W error gramaudit_sensor_budget.py summary
```

所有风险值均针对原始模拟器、已知先验和本页指定的学生。现有证据支持压低训练方差和更精确地分析其来源，也揭示了解析对照足够强时训练收益消失的反例。
