# 从最危险扰动到实际梯度驱动的有限步损失

[研究报告](README.md) · [锚点系数的动态规划证明](bellman.md) · [独立研究记录](../神经网络训练的随机动力学_研究记录.md)

## 1　为什么换目标

[朱位秋、应祖光，2013](https://pubs.cstam.org.cn/article/doi/10.6052/1000-0992-12-045?viewType=HTML)把随机稳定化与响应极小化列为不同的控制问题。上一阶段研究同批次驱动的两轨迹之差能否衰减，样本梯度中的常数项在相减时消失。现在以第 $T$ 步真实任务损失为目标，初始速度、均值驱动和状态相关噪声都要保留。用冻结切线二次模型把问题变成离散的、受加性与乘性激励的有限步控制问题。

记 $F_i$ 为网络输出，在检查点 $\theta_0$ 处，$J_i=\partial_\theta F_i$，$C_i$ 为损失对输出的 Hessian。令 $x_t=\theta_t-\theta_0$，固定各样本梯度模型

$$
h_i+H_i x_t,\qquad h_i=J_i^\top\nabla_{F_i}\ell_i,\qquad H_i=J_i^\top C_i J_i .
$$

定义 $g=\mathbb E_i h_i,\ H=\mathbb E_i H_i,\ u_i=h_i-g,\ \Delta_i=H_i-H$。期望是训练集均匀平均。输出一阶、任务二阶展开使平均任务成为 $\ell_0+g^\top x+x^\top Hx/2$。一般神经网络参数 Hessian 还包含输出二阶项，未进入此模型。保留所有参数方向，包括曲率零方向。

每次以均匀有放回方式独立抽取 $b$ 个样本。下标 $B$ 表示批均值。令 $P$ 为预先固定且含学习率的对称预条件器，更新为

$$
x_{t+1}=[(1+\beta)I-PH]x_t-\beta x_{t-1}-Pg-P(u_B+\Delta_B x_t).
$$

初值 $x_0=0,\ x_{-1}=-v_0$。同一批次给出 $u_B$ 和 $\Delta_B$。与过往独立不代表同批梯度和曲率独立。这里无需白噪声近似。

## 2　精确区分三种来源

记 $s_t=(x_t,x_{t-1})$ 为列向量，$E=[I,0]$，$G=[P;0]$ 为纵向堆叠，$A$ 的首行分块为 $[(1+\beta)I-PH,-\beta I]$，次行为 $[I,0]$。令 $\mu_t=\mathbb E s_t,\ m_t=E\mu_t,\ \Sigma_t=\mathrm{Cov}(s_t),\ V_t=E\Sigma_t E^\top$。定义

$$
F(m)=\frac1b\mathbb E_i[(u_i+\Delta_i m)(u_i+\Delta_i m)^\top],\qquad
\mathcal N(V)=\frac1b\mathbb E_i[\Delta_i V\Delta_i].
$$

给定过去，当前噪声均值为零。先对新批次取条件期望，再用 $\mathbb E(x_t-m_t)=0$，可得

$$
\begin{aligned}
\mu_{t+1}&=A\mu_t-Gg,\\
\Sigma_{t+1}&=A\Sigma_t A^\top+G[F(m_t)+\mathcal N(V_t)]G^\top,\\
J_T&=\ell_0+g^\top m_T+\tfrac12 m_T^\top Hm_T+\tfrac12\mathrm{tr}(HV_T).
\end{aligned}
$$

令 $L=E^\top HE/2$，$D_t^0=G^\top(A^{T-1-t})^\top L A^{T-1-t}G$。展开最后一项，得到

$$
\boxed{
J_T=J_{\rm det}+
\sum_{t=0}^{T-1}\mathrm{tr}(D_t^0 F(m_t))+
\sum_{t=0}^{T-1}\mathrm{tr}(D_t^0\mathcal N(V_t)).
}
$$

后两项均非负。第一项是确定性驱动，第二项是沿均值路径变化的随机激励，第三项才是轨迹偏差引入的额外随机曲率反馈。初始协方差为零，第三项最早在第二步损失中出现。$F(m_t)$ 中的同批交叉项可能为负，所以相对固定初始噪声 $F(0)$ 的差值可正可负。

**何时值得算完整反馈。** 设有限候选动作 $p$ 的前两项和为 $J_0(p)$，第三项为 $B(p)$。令 $p_0$ 最小化 $J_0$，$p_*$ 最小化完整目标，则

$$
0\le J_T(p_0)-J_T(p_*)\le B(p_0)-\min_p B(p)\le B(p_0).
$$

若不计反馈的最优动作领先第二名的差距超过 $B(p_0)$，则精确计算其余动作的反馈也不会改变决策。上界约束的是冻结模型中的训练目标，未对测试损失作保证。

## 3　模态信息会通过什么途径影响损失

本轮 $P=\eta[I+(r-1)UU^\top]$，$U$ 取 $H$ 最大的四个特征方向，故二者可同时对角化。记特征值为 $\lambda_j,p_j$，脉冲响应满足

$$
R_{j,-1}=0,\quad R_{j,0}=1,\quad
R_{j,k+1}=(1+\beta-p_j\lambda_j)R_{j,k}-\beta R_{j,k-1}.
$$

于是 $D_t^0$ 是对角矩阵，第 $j$ 项为 $\lambda_j p_j^2 R_{j,T-1-t}^2/2$。这带来一个精确限制。

**若只保留均值路径激励而关闭偏差反馈，跨模态激励协方差不会直接改变同一训练二次损失。** 真正可能用到它的是 $\mathcal N(V_t)$ 把模态对协方差重新送回对角方差。若改用另一验证集的不同曲率作为终端权重，上述结论不自动成立。

振荡模态有 $R_{j,k}=\beta^{k/2}\sin((k+1)\phi_j)/\sin\phi_j$。两模态响应相乘才产生相对相位。朱位秋随机平均关于保留慢角的思想在此给出可检验的问题，即保留相对相位能否改变动作。为此用只保留单模态位置与历史位置的二阶矩作为对照，仍允许 $\mathbb E_i(\Delta_{i,jk}^2)/b$ 在不同模态间传输方差。这个对照没有把任何单模态相位强行取平均。完整与对角的差不能单独解释为内共振。

完整计算避免了路径枚举。取 $R_T=L$，从末端反推

$$
D_t=G^\top R_{t+1}G,\qquad
R_t=A^\top R_{t+1}A+E^\top\mathcal N(D_t)E .
$$

由于 $\mathcal N$ 自伴，迹内积望远镜求和得到 $J_T=J_{\rm det}+\sum_t\mathrm{tr}(D_t F(m_t))$。代码以 $H_i=Q_i^\top Q_i$ 的输出因子计算 $\mathcal N$，不截断参数谱。

## 4　干预真实网络中的随机激励

对每种动作先沿全批梯度推进一条参考轨迹 $\bar\theta_t$。原分支采用 $g_B(\theta_t)$，在对照分支中采用

$$
g(\theta_t)+g_B(\bar\theta_t)-g(\bar\theta_t).
$$

两个更新在给定同一位置时有相同的条件漂移，第一次梯度逐样本一致。后者只从参考路径上取随机激励。在冻结仿射问题中，这精确对应只用 $F(m_t)$ 的对照。真实网络中 $\bar\theta_t$ 通常不等于随机轨迹均值，因此此项是一次机制干预。它不承担低成本训练算法的角色。

## 5　与已有研究的边界

- [Wu 等，ICLR 2018](https://arxiv.org/pdf/1803.02021#page=5)研究有限时域的学习率和动量选择。[Velikanov 等，ICLR 2023](https://arxiv.org/pdf/2206.11124#page=3)已有动量与线性模型的矩递推。[Mulayoff 和 Michaeli，COLT 2024，附录 B.3](https://proceedings.mlr.press/v247/mulayoff24a/mulayoff24a.pdf#page=20)保留了非插值问题的混合项。
- [Zakarin 与 Singh，2025](https://arxiv.org/html/2505.11972v1#S4.SS1)研究尖锐与平坦方向分别调速。本轮要验证的是随机反馈能否改善方向步长的选择。
- [Yin 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/82c4ad0c3d3d4898a77be5df7b2ede3a-Paper-Conference.pdf#page=4)已研究 SVRG 系数和即时方差控制。[Gower 等，AISTATS 2018](https://proceedings.mlr.press/v84/gower18a.html)则用曲率修正控制变量本身。我们的[追加推导](bellman.md)把标量系数的目标换成未来任务损失。不主张首次提出控制变量或发现混合项。
- 朱位秋等人的理论启发了目标选择和慢变量必要性检验。这里给出的精确结果来自离散矩方程与随机动态规划，没有调用连续随机平均定理，也没有证明平均后网络训练更好。
