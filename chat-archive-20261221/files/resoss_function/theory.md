# 从函数输出到小批量分配的推导

2026 年 12 月 20 日 · [实验报告](README.md) · [预先写下的实验方案](plan.md)

**问题。** 在每步能算的样本梯度数固定时，怎样分配抽样概率，才会让接下来一段时间的预测损失更小？推导顺序为真实网络输出、局部可解模型、条件最优决策，最后判断哪些快相位有理由被平均掉。学习目标在引入力学概念之前已经确定。

## 1　输出的精确离散演化

取训练集 $n$ 个输入上的输出向量 $F(\theta)\in\mathbb R^{nc}$。分类取 softmax 或 sigmoid 之前的 logits，回归取预测值。记 $\ell_i$ 为第 $i$ 个样本的损失，$g_i=\nabla_{F_i}\ell_i$，$g$ 为其堆叠，$J_i=\partial F_i/\partial\theta$，$J$ 为堆叠的 Jacobian，$K=JJ^\top/n$。目标为 $L=\sum_i\ell_i/n$。样本梯度 $h_i=J_i^\top g_i$，平均为 $\bar h$。

给定起点及过去，令第 $i$ 个样本的有放回抽取概率为 $p_i>0$，一批抽 $b$ 次，计数为 $m_i$。定义 $D=\operatorname{blockdiag}(m_i I_c/(b p_i))$。重球法每步为

$$
v_{k+1}=\beta v_k-\frac{\eta}{n}J_k^\top D_k g_k,\qquad
\theta_{k+1}=\theta_k+v_{k+1}.
$$

因此 $\mathbb E_k D_k=I$，条件平均梯度不变。概率可以是过去训练状态的函数。若一个批次内根据已经抽中的样本改概率、进行不放回重排或裁剪权重，需要重算期望。

在当前参数处定义两个输出余项

$$
R_+=F(\theta_k+v_{k+1})-F_k-J_k v_{k+1},\quad
R_-=F(\theta_k-v_k)-F_k+J_k v_k .
$$

将 $J_k v_k=F_k-F_{k-1}+R_-$ 代回，逐步严格得到

$$
\boxed{F_{k+1}=(1+\beta)F_k-\beta F_{k-1}-\eta K_kD_k g_k+R_++\beta R_- .}
$$

两项余项均取正号。若 $J$ 局部 Lipschitz，余项各自是相应位移模长的二阶量。$R_+$ 依赖本步批次，条件均值一般不为零。$J_k$ 的变化与参数中不能从当前函数值还原的状态也会影响后续。因此输出序列通常不闭合。这里没有将 SGD 噪声假设为高斯或把离散更新替换成连续白噪声。

单步有

$$
\operatorname{Cov}_k[(D-I)g]=\frac1b\left[
 \operatorname{blockdiag}\left(g_i g_i^\top/p_i\right)-gg^\top\right].
$$

这是样本抽取天然产生的、与预测残差有关的随机激励。它直接给出了可控制的量 $p_i$。

## 2　平方损失与交叉熵要分开处理

### 2.1 平方损失

取 $\ell_i=\|F_i-y_i\|^2/2$。在检查点冻结 $J$，对输出作一阶近似并保留参数速度，误差 $r=F-y$ 满足

$$
r^+=(1+\beta)r-\beta r^--\eta K D r,\qquad
L=\|r\|^2/(2n).
$$

这里 $r^-=r-Jv$ 是在当前切平面中表示的上一时刻。真实上一时刻与之相差 $R_-$。均匀全批时对称核的特征向量给出解耦模态。小批量的 $D$ 一般与核不对易，模态之间由同一批数据耦合。

### 2.2 分类损失

固定检查点 $\theta_*$ 和 $F_*=F(\theta_*)$。对每个样本的输出损失二阶展开，记 $C=\operatorname{blockdiag}(\nabla^2_{F_i}\ell_i)$。多分类交叉熵的块为 $\operatorname{diag}(\pi_i)-\pi_i\pi_i^\top$，二分类单 logit 为 $\pi_i(1-\pi_i)$。$\pi$ 是预测概率，区别于抽样概率 $p$。

当 $g_*$ 在 $C$ 的值域内时，以对称平方根和 Moore–Penrose 伪逆定义

$$
r=C^{1/2}(F-F_*)+(C^\dagger)^{1/2}g_*,
\quad S=C^{1/2}K C^{1/2}.
$$

对有限 logits 的标准交叉熵，该条件成立，多分类要去掉所有 logits 共同平移的零方向。近饱和概率会使伪逆病态。由于 $D$ 在每个样本块上是标量，和 $C$ 对易，局部模型给出

$$
L_{\rm quad}-L_*=\frac{\|r\|^2-\|r_*\|^2}{2n},\qquad
r^+=(1+\beta)r-\beta r^--\eta S D r.
$$

一般交叉熵没有“原始 NTK 模态幅值平方之和等于损失”的性质。计算时不形成伪逆。使用与 $S$ 具有相同非零谱的矩阵

$$
H=\frac1nJ^\top C J=\frac1n\sum_i H_i,\qquad H_i=J_i^\top C_iJ_i.
$$

这是广义 Gauss–Newton 矩阵，真实参数 Hessian 还包含网络输出的二阶导数项。下文所有精确性结论指向冻结的切线模型与二次任务。真实网络另行重放。

## 3　从未来损失推导当前最优抽样

设唯一可控的是当前一批的分布。之后采用事先给定的全批量更新。接下来 $T$ 步的目标是 $\sum_{t=1}^T w_t L_t$，$w_t\ge0$。定义冲激响应

$$
R_{-1}(\lambda)=0,\quad R_0(\lambda)=1,\quad
R_{s+1}=(1+\beta-\eta\lambda)R_s-\beta R_{s-1}.
$$

本步批梯度的中心化随机部分 $\xi=\sum_i m_i h_i/(b n p_i)-\bar h$ 的协方差为

$$
\Sigma(p)=\frac1b\left(\frac1{n^2}\sum_i\frac{h_i h_i^\top}{p_i}-\bar h\bar h^\top\right).
$$

相对本步全批量、随后更新相同的过程，第 $t$ 步位移差为 $-\eta R_{t-1}(H)\xi$。未来二次任务损失对这个差的一次项条件均值为零。记

$$
M_T=\sum_{t=1}^T w_t H R_{t-1}(H)^2,\qquad d_i=\sqrt{h_i^\top M_T h_i}.
$$

把二次项取期望，得到

$$
\boxed{\mathcal E_T(p)=\frac{\eta^2}{2b}\left[
\frac1{n^2}\sum_i\frac{d_i^2}{p_i}-\bar h^\top M_T\bar h
\right].}
$$

这是相对于本步使用全梯度的**额外训练损失**，也等于 $\eta^2\operatorname{tr}(M_T\Sigma(p))/2$。本轮取 $T=16,w_t=1/16$。在函数空间中，$d_i^2$ 等于沿 $h_i$ 扰动后传播到未来各步的曲率加权输出变化平方和除以 $n$，所以该量可从预测任务导出。

由 Cauchy–Schwarz 不等式，若 $A=\sum_i d_i>0$ 且分数正，则

$$
p_i^*=\frac{d_i}{A},\qquad
\mathcal E_T(p)-\mathcal E_T(p^*)=
\frac{\eta^2}{2b}\left(\frac{A}{n}\right)^2
\underbrace{\sum_i\frac{(p_i^*-p_i)^2}{p_i}}_{\chi^2(p^*\Vert p)} .
$$

有零分数且需要所有概率严格为正时，上式的最优值可按下确界理解。全部为零时任意分布等价。若要求 $p_i\ge p_{\min}$，KKT 解为 $p_i=\max(p_{\min},c d_i)$，按总和归一。实际算法在所有重要性抽样法中混入 25% 均匀概率，使逆概率因子不超过 4。这是便于比较的保护措施，与上述带下限最优解有区别。

### 3.1 为什么难以明显超过梯度范数抽样

记 $a_i=\|h_i\|,\ q_i=a_i/\sum a_j,\ s_i=d_i/a_i$，零梯度方向略去。严格有

$$
\mathcal E_T(q)-\mathcal E_T(p^*)=
\frac{\eta^2}{2b}\left(\frac{\sum a_i}{n}\right)^2\operatorname{Var}_{q}(s_i).
$$

因此，只有**不同样本的单位梯度在未来任务上的放大倍数确实不同**时，动力学信息才给梯度范数带来额外的抽样价值。即使样本梯度范数本身相差极大，也不能推出这种额外价值大。报告中的“未中心化二阶项相对可降比例”即 $\chi^2/(1+\chi^2)$。它不等于中心化方差降幅，也不等于测试损失降幅。

在稳定的正特征值方向，$0<\eta\lambda<2(1+\beta)$，对未归一化的无限累计窗口，冲激响应的几何级数给出

$$
\lambda\sum_{s\ge0} R_s(\lambda)^2=
\frac{1+\beta}{\eta(1-\beta)[2(1+\beta)-\eta\lambda]}.
$$

也可将标量二阶递推乘以相邻两项分别求和消去交叉积。若 $\eta\lambda_{\max}\ll 2(1+\beta)$，且样本梯度在正谱子空间，右侧近似常数。此时未来损失最优抽样自然逼近梯度范数抽样。零模态对输出二次损失的贡献为零，不能把上式的右极限直接用在 $\lambda=0$。有限时距也不能用该极限代替实测。

## 4　朱位秋的理论在哪一步自然出现

[朱位秋 1995 年关于拟 Hamilton 系统的随机平均](https://www.sciengine.com/doi/pdf/011574ec04624880b40983f8cba6c7d8#page=1)强调弱扰动下按结构选择慢变量，共振时要保留适当的角组合。[后续研究](https://www.sciencedirect.com/science/article/abs/pii/S0022460X04005875)也区分共振和非共振约化。该思想在这里对应一个具体问题，哪些模态响应可以省掉绝对相位而不影响抽样决策？

局部振荡必须满足 $|1+\beta-\eta\lambda|<2\sqrt{\beta}$。令 $\cos\phi=(1+\beta-\eta\lambda)/(2\sqrt\beta)$，则
$$
R_{t-1}=\beta^{(t-1)/2}\frac{\sin(t\phi)}{\sin\phi}.
$$
将 $\sin^2(t\phi)$ 用 $1/2$ 代替得到单模态的相位平均近似 $\bar M_\lambda=\lambda\sum w_t\beta^{t-1}/(2\sin^2\phi)$，其相对余项严格满足

$$
\frac{|M_\lambda-\bar M_\lambda|}{\bar M_\lambda}\leq
\epsilon_\lambda=
\frac{\left|\sum_t w_t\beta^{t-1}e^{2\mathrm i t\phi}\right|}{\sum_t w_t\beta^{t-1}}.
$$

单终点时该界为 1。弱阻尼也未必允许去掉慢模态的相位。只对 $\epsilon_\lambda\leq\epsilon<1$ 的振荡模态平均，其余保留精确递推，得到 $(1-\epsilon)\bar M\preceq M\preceq(1+\epsilon)\bar M$。设 $\bar p_i\propto\bar d_i$，则 $s=d_i/\bar d_i\in[l,u]=[\sqrt{1-\epsilon},\sqrt{1+\epsilon}]$。由 $(u-s)(s-l)\ge0$ 对 $\bar p$ 取期望并对 $\mathbb E s$ 最大化得

$$
\chi^2(p^*\Vert \bar p)
=\frac{\mathbb E_{\bar p}s^2}{(\mathbb E_{\bar p}s)^2}-1
\leq\frac{(u-l)^2}{4ul}
=\frac12\left(\frac1{\sqrt{1-\epsilon^2}}-1\right).
$$

取 $\epsilon=0.2$ 得上界 0.01031 左右。这是相对精确无混合最优解的未中心化项超额上界，适用于这一冻结问题。实际 25% 混合、随机低秩近似和整段训练不继承这个保证。

**理论归属。** 采用选择性保留相位的思路，有限窗公式由离散振子的精确三角和得到。它既不要求先假定全网络为拟哈密顿系统，也没有证明真实网络满足朱位秋连续随机平均定理。这里的代码为了做消融仍计算了精确递推，再选择性替换，不能据此声称节省时间。对角可解模型的三角和本身也有闭式解。

## 5　后续也有随机批次，是否必须保留模态耦合

这部分在看到首轮结果后追加。后续各批均匀、独立、有放回。本步的分配不改变后续抽样规则。对两个具有相同后续抽样的冻结模型，状态差按

$$
A_D=\begin{pmatrix} I-\eta H_D & \beta I\\ -\eta H_D&\beta I\end{pmatrix},\qquad
B_0=\begin{pmatrix}I\\ I\end{pmatrix},\qquad W=\begin{pmatrix}H&0\\0&0\end{pmatrix}
$$

传播，$H_D$ 是未来某个小批量的平均 $H_i$。同一批的梯度与曲率可以相关，批次的仿射项在两轨迹相减后消失。给定全部未来批次，本步扰动仍条件中心化，交叉项在对本步取期望时消失。对等权窗口反向递推

$$
P_1=W,\qquad P_{t+1}=W+\mathbb E_D[A_D^\top P_t A_D],
\qquad M_T^{\rm rnd}=B_0^\top P_T B_0/T.
$$

于是第 3 节分配公式原样成立，只需替换 $M_T$。这个最优性只针对起点的一批。若未来继续用依赖分支状态的自适应概率，条件独立性被改变，不能称为全程最优。

令 $A=\mathbb E A_D$，$M=B_0^\top P_t B_0$。独立中心化后，反向算子等于 $A^\top P_t A$ 加仅在左上块非零的修正

$$
\frac{\eta^2}{b}\left(\frac1n\sum_i H_i M H_i-H M H\right)
=\frac{\eta^2}{bn}\sum_i(H_i-H)M(H_i-H)\succeq0.
$$

只要不同样本的切线曲率不能同时对角化，这个修正就可能产生非对角块。在不同模态的响应乘积中，$\sin(t\phi_j)\sin(t\phi_k)$ 产生差频和和频。慢差频是有理由保留相对相位的候选。还必须有足够大的激励、任务权重及可辨别的时间尺度。非对角矩阵本身不证明内共振。实验对角消融在固定的 $H$ 特征基下逐步去除跨模态块，保留对角能量的相互影响。简并子空间内该消融依赖基的选择。

## 6　与已有理论的关系

- [Jacot 等，NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html)建立 NTK 视角。[Bu 等，AISTATS 2021](https://proceedings.mlr.press/v130/bu21a.html)和 [Wang 等，ICML 2021](https://proceedings.mlr.press/v139/wang21n.html)已有动量方法的预测误差动力学及宽网络分析。写出二阶误差方程本身不足以主张创新。
- [Velikanov 等，命题 1](https://arxiv.org/pdf/2206.11124#page=3)已有小批量动量法在线性平方损失下的联合矩递推。此处把二阶矩用于比较当前抽样动作造成的有限时距损失。
- [Katharopoulos 与 Fleuret，ICML 2018](https://proceedings.mlr.press/v80/katharopoulos18a.html)研究降低随机梯度方差的深度网络重要性抽样。实验直接计算逐样本梯度范数用于强对照，未复刻该论文的全套加速实现。
- 本轮的目标是验证这一结合是否有必要。这里不声称这些公式首次出现，实验也不支持通用最优性。
