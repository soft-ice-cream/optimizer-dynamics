# 神经网络训练的随机动力学：第六阶段可执行研究规格书（Agent 执行版）

2026 年 12 月 28 日 · 工作根目录 `C:\Users\Laplace\Documents\ChatGPT\VIB_SURELET\vit_phase2_1226`

> [!IMPORTANT]
> **给执行 Agent 的最高优先级指令（必读）：**
> 1. **历史归档只读锁**：`phase1/` 至 `phase5/`（含 `phase5/HANDOFF.md` 与 `phase5/NEXT.md`）属于已封存历史归档，**严禁修改、覆盖或删除其中任何文件**，且**不执行** `phase5/NEXT.md`。第六阶段全部代码、配置、摘要与报告必须严格写入新建的 `phase6/` 目录（及新增的独立 `.github/workflows/phase6-*.yml`）。运行前后 `python -B -m phase5.verify --check` 必须保持通过。
> 2. **复用既有模型与数据底座**：必须直接复用仓库 `phase1` 既有的 12 层 Pre-LN ViT-Tiny 结构（约 536 万参数）、初始化规则、CIFAR-10 的 `45,000 / 5,000` 训练/验证划分、批量 `200`（`8 × 25` 微批累加）、图像增强管线、FP32（禁用 TF32，`torch.backends.cuda.matmul.allow_tf32 = False`，`torch.backends.cudnn.allow_tf32 = False`）以及终端双精度（FP64）未平滑交叉熵读出。**严禁自行重写另一版不同结构的 ViT 或更改数据归一化。**
> 3. **严格的三步防泄漏锁**：必须严格按 **“校准集运行（`7501–7504`） $\to$ 拟合并冻结参数文件 `phase6/frozen_config.json`（记录校准摘要 SHA-256） $\to$ 盲测集只读评测（`7601–7608`）”** 顺序推进。在 `frozen_config.json` 锁定之前，程序不得生成或读取任何 `76xx` 盲测轨迹。

---

## 一、研究目标与路线转向背景

前五阶段已完成对“固定早期微观切向量递推”与“短窗轨迹预演/单批自由响应择优”的完整证伪：
- 第一阶段发现 ViT-Tiny 在第 `1–32` 步若缺少预热，首步内部复合非线性恶化占比达 `69.1%`，在第 `675` 步留下 `4.62–6.34 pp` 精度退化；
- 第二阶段测得第 33 步 4 维切向量子空间单步逸出 `59.0%–76.2%`，名义阻尼周期仅 `0.080–0.722 < 1` 周（强耗散、无多周期拟哈密顿快振动）；
- 第三、四阶段证明 15 步离散伴随单次/双次预演选向（耗时 `3.8–4.5×`）未稳定胜过静态对照；
- 第五阶段证明第 34 步单批次激励虽有函数空间记忆，但 14 步后 `>86%` 旋出两个早期切向量子空间，零梯度自由演化幅度高估 `7.76–8.54×`，且单批交叉熵择优的神谕理论上界 $V_* \le \sqrt{M/3}$ 接近零（预热 AdamW 约 `0.00129` nats/图且置信区间跨零，RAdam $\widehat{M} < 0$）。

**第六阶段核心任务**：彻底放弃双分支微观切向量递推，转向**单条训练轨迹上的旋转不变宏观慢状态约化与闭环随机稳定状态反馈控制**。在不设 `warmup_steps` 超参的前提下，正面检验闭环状态控制器能否在完整 **30 轮（`6,750` 步）宽学习率区间** 与 **训练中途非平稳冲击** 下，稳定超越无预热 `AdamW`、纯时间开环整流 `RAdam` 以及纯几何静态相对步幅裁剪 `Static-RelClip`。

---

## 二、精确离散更新方程、基础日程与五类功能组划分

### 2.1　参数功能组穷尽划分（严禁改变权重衰减分组）

对 12 层 Pre-LN ViT-Tiny 的全体可训练参数，建立一套**仅用于状态观测与组级步幅限幅**的五组穷尽划分 $g \in \mathcal{G} = \{\text{embed\_tokens}, \text{patch\_embed}, \text{attn}, \text{mlp}, \text{norm\_head}\}$：

1. `embed_tokens`：`cls_token` 与 `pos_embed`；
2. `patch_embed`：`patch_embed` 模块下的全部权重与偏置；
3. `attn`：`blocks.*.attn.*` 下的全部权重与偏置；
4. `mlp`：`blocks.*.mlp.*` 下的全部权重与偏置；
5. `norm_head`：所有 LayerNorm 参数（`blocks.*.norm*`、末端 `norm.*`）与分类头 `head.*` 的权重及偏置。

**强制核验断言（防分组漏项或破坏正则化）**：
- 启动时必须执行断言：五个集合两两互斥，且 $\sum_{g\in\mathcal{G}} |I_g| = N_{\mathrm{total}}$（零遗漏、零重复）；
- **权重衰减解耦隔离铁律**：上述 $\mathcal{G}$ **不得改变**原模型每个参数坐标自身的解耦权重衰减系数 $\lambda_i \in \{0, 0.05\}$（原模型中所有一维张量、偏置、LayerNorm、`cls_token`、`pos_embed` 保持 $\lambda_i = 0$，其余二维及以上权重保持 $\lambda_i = 0.05$）。

### 2.2　统一基础学习率包络与五种对比方法精确定义

步数以已完成更新步 $t \in \{1, 2, \dots, 6750\}$ 编号（每轮 `45000 / 200 = 225` 步，30 轮共 `6750` 步）。为彻底消除不同方法在余弦退火阶段的相位偏移混淆，定义所有方法共用的**基础日程包络** $\eta_{\mathrm{base}}(t; \eta_{\max})$（与第一阶段“第 225 步后共用余弦尾”严格一致）：

$$
\eta_{\mathrm{base}}(t; \eta_{\max}) =
\begin{cases}
\eta_{\max}, & 1 \le t \le 225,\\[4pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi\dfrac{t - 225}{6750 - 225}\right)\right), & 226 \le t \le 6750,
\end{cases}
$$

其中 $\eta_{\min} = 1.0 \times 10^{-5}$（若 `phase1` 原代码余弦终点为 `0.0`，则以 `phase1` 原余弦尾函数为准，但所有对比臂在第 `226..6750` 步必须逐点共享完全相同的 $\eta_{\mathrm{base}}(t)$）。

在步 $t$，先用当步全批真实梯度 $g_t = \nabla L_{B_t}^{\mathrm{train}}(\theta_{t-1})$（训练损失含 `label_smoothing = 0.1`）按标准公式更新原始一阶矩与二阶矩（$\beta_1 = 0.9, \beta_2 = 0.999$，**所有方法均将未经缩放的真实 $m_t, v_t$ 写回状态，绝不清零或篡改矩更新**）：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2.
$$

记偏差校正矩为 $\hat{m}_t = \dfrac{m_t}{1 - \beta_1^t}$、$\hat{v}_t = \dfrac{v_t}{1 - \beta_2^t}$，AdamW 未控随机步位移（不含权重衰减）逐坐标为

$$
w_{i,t}^{\mathrm{raw}} = -\eta_{\mathrm{base}}(t)\frac{\hat{m}_{i,t}}{\sqrt{\hat{v}_{i,t}} + 10^{-8}}
= -\eta_{\mathrm{base}}(t)\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}\frac{m_{i,t}}{\sqrt{v_{i,t}} + 10^{-8}\sqrt{1-\beta_2^t}}.
$$

五种对比方法的参数写回规则严格定义如下：

1. **`Cold-AdamW`（无预热基线）**：取 $u_{g,t} \equiv 1$，逐坐标更新 $\theta_{i,t} = (1 - \eta_{\mathrm{base}}(t)\lambda_i)\theta_{i,t-1} + w_{i,t}^{\mathrm{raw}}$。
2. **`Warm225-AdamW`（标准开环线性预热基线）**：取 $u_{g,t} = \min(1, t/225)$，有效步长 $\eta_{\mathrm{eff}}(t) = u_{g,t}\eta_{\mathrm{base}}(t)$，逐坐标更新 $\theta_{i,t} = (1 - \eta_{\mathrm{eff}}(t)\lambda_i)\theta_{i,t-1} + u_{g,t} w_{i,t}^{\mathrm{raw}}$。
3. **`RAdam`（解析自由度开环整流基线，须严格处理 $\nu_t \le 5$ 分支！）**：
   > [!CAUTION]
   > **严禁将 `phase5` 第 34–48 步的 $\nu_t > 5$ 公式直接用于 $t = 1\dots 5$！** 当 $\beta_2 = 0.999$ 时，$t = 1\dots 5$ 满足 $\nu_t \le 5$（其中 $t=3$ 时 $(\nu_3-4)(\nu_3-2) < 0$，直接开方会产生 `NaN`）。必须严格对齐 PyTorch 2.8 `torch.optim.RAdam(..., lr=eta_base(t), betas=(0.9, 0.999), eps=1e-8, weight_decay=..., decoupled_weight_decay=True)`：
   $$
   \nu_\infty = \frac{2}{1-\beta_2} - 1 = 1999, \qquad \nu_t = \nu_\infty - \frac{2 t \beta_2^t}{1 - \beta_2^t},
   $$
   - 当 $\nu_t > 5$（即 $t \ge 6$）：$r_t = \sqrt{\dfrac{(\nu_t - 4)(\nu_t - 2)\nu_\infty}{(\nu_\infty - 4)(\nu_\infty - 2)\nu_t}}$，$\theta_{i,t} = (1 - \eta_{\mathrm{base}}(t)\lambda_i)\theta_{i,t-1} - \eta_{\mathrm{base}}(t) r_t \dfrac{\hat{m}_{i,t}}{\sqrt{\hat{v}_{i,t}} + 10^{-8}}$；
   - 当 $\nu_t \le 5$（即 $t = 1\dots 5$）：不使用二阶矩分母，$\theta_{i,t} = (1 - \eta_{\mathrm{base}}(t)\lambda_i)\theta_{i,t-1} - \eta_{\mathrm{base}}(t)\hat{m}_{i,t}$。
4. **`Static-RelClip`（按组静态相对步幅裁剪强基线）**：
   设组级未控相对随机步幅为 $r_{g,t}^{\mathrm{raw}} = \dfrac{\|w_{g,t}^{\mathrm{raw}}\|_2}{\max(\|\theta_{g,t-1}\|_2, 10^{-3})}$，取组增益
   $$
   u_{g,t}^{\mathrm{clip}} = \min\!\left(1,\; \frac{r_0}{\max(r_{g,t}^{\mathrm{raw}}, 10^{-12})}\right),
   $$
   对 $i \in I_g$ 更新 $\theta_{i,t} = (1 - u_{g,t}^{\mathrm{clip}}\eta_{\mathrm{base}}(t)\lambda_i)\theta_{i,t-1} + u_{g,t}^{\mathrm{clip}} w_{i,t}^{\mathrm{raw}}$。其中常数 $r_0$ **不得人为拍脑袋指定**，必须在校准集 `7501–7504` 上从固定五点对数网格 $r_0 \in \{0.001, 0.002, 0.005, 0.01, 0.02\}$ 中按平均终局验证损失唯一选出最优值 $r_0^*$ 并写入 `frozen_config.json`。
5. **`ClosedLoop-SC`（第六阶段闭环随机稳定状态反馈控制器）**：由第三节定义的状态反馈律给出全局/组级增益 $u_{g,t} \in [u_{\min}, 1]$，按 $\theta_{i,t} = (1 - u_{g,t}\eta_{\mathrm{base}}(t)\lambda_i)\theta_{i,t-1} + u_{g,t} w_{i,t}^{\mathrm{raw}}$ 更新。

---

## 三、单轨迹宏观状态量的防错数值定义

在每一步 $t \ge 1$，所有状态归约统一在 `torch.float64` 下求和后转回标量记录，彻底消除 FP32 大张量归约舍入偏差，且**严禁在状态计算或诊断前向中调用任何随机数发生器**。

### 3.1　三个零额外前向开销的旋转不变状态量（每步必记）

对每个功能组 $g \in \mathcal{G}$：

1. **当步二阶矩激励响应比 $\chi_{g,t}$（防 $t=1$ 除零与死神经元 $10^{12}$ 爆炸版）**：
   $$
   \chi_{g,t} = \frac{1}{|I_g|}\sum_{i\in I_g}\frac{g_{i,t}^2}{\hat{v}_{i,t} + 10^{-16}}, \qquad \hat{v}_{i,t} = \frac{v_{i,t}}{1 - \beta_2^t}.
   $$
   > [!NOTE]
   > **为什么分母必须用当步 $\hat{v}_{i,t}$ 而严禁用上一步 $\hat{v}_{i,t-1}$**：若用 $\hat{v}_{i,t-1}$，$t=1$ 时 $v_{i,0}=0$ 无定义，且在 $t > 1$ 时任何一个此前处于 GELU 负半轴静默区的坐标一旦被唤醒，都会打出 $g_{i,t}^2 / 10^{-16} \approx 10^{12}$ 污染整组均值。使用当步 $\hat{v}_{i,t}$ 后，由 $\hat{v}_{i,t} \ge \frac{1-\beta_2}{1-\beta_2^t}g_{i,t}^2$ 可得逐坐标严格代数界 $0 \le \frac{g_{i,t}^2}{\hat{v}_{i,t}+10^{-16}} \le \frac{1-\beta_2^t}{1-\beta_2} < 1000$：数值绝对安全，平稳噪声下均值仍接近 `1`，而当 $t \gg 1$ 遭遇瞬态随机冲击（$g_t^2 \gg \hat{v}_{t-1}$）时依然灵敏跃升至 `50–900`。同时另记有效自由度因子 $\kappa_t = \frac{1-\beta_2^t}{1-\beta_2}$ 以区分 $t=1$ 与稳态。

2. **组级未控相对随机步幅 $r_{g,t}^{\mathrm{raw}}$**：
   $$
   r_{g,t}^{\mathrm{raw}} = \frac{\|w_{g,t}^{\mathrm{raw}}\|_2}{\max(\|\theta_{g,t-1}\|_2, 10^{-3})}.
   $$
   在 $t = 1$ 时 $|\hat{m}_{i,1}|/\sqrt{\hat{v}_{i,1}} \approx 1$，$\|w_{g,1}^{\mathrm{raw}}\|_2 \approx \eta_{\mathrm{base}}(1)\sqrt{|I_g|}$，$r_{g,1}^{\mathrm{raw}}$ 无需任何特殊分支即可精确捕获首步近符号更新冲击。

3. **预条件动量—梯度相干余弦 $c_{g,t}$**：
   当 $t = 1$ 时 $m_{t-1} = 0$，固定定义 $c_{g,1} = 0$；当 $t \ge 2$ 时，令 $p_{i,t} = (\sqrt{\hat{v}_{i,t}} + 10^{-8})^{-1}$，定义
   $$
   c_{g,t} = \frac{\sum_{i\in I_g} (p_{i,t} m_{i,t-1})(p_{i,t} g_{i,t})}{\sqrt{\sum_{i\in I_g}(p_{i,t} m_{i,t-1})^2}\sqrt{\sum_{i\in I_g}(p_{i,t} g_{i,t})^2} + 10^{-12}} \in [-1, 1].
   $$

### 3.2　精确全批泰勒非线性失真比 $\nu_t$（严禁微批错配与二次随机增强！）

令 $\Delta\theta_t = \theta_t - \theta_{t-1}$ 为当步**包含权重衰减在内的真实总参数位移**。在需要测量 $\nu_t$ 的步 $t$：
1. **必须缓存当步增强后的输入张量**：在当步 8 个 `25` 图微批前向计算时，直接将**已经完成随机裁剪/翻转增强后的张量** $(x_{B_t}, y_{B_t})$（形状 `(200, 3, 32, 32)`，仅占 `2.45 MB`）暂存在内存中，记录更新前全批平均训练损失 $L_{B_t}^{\mathrm{train}}(\theta_{t-1})$（使用与反向传播**完全一致的 `label_smoothing = 0.1`**，并在 FP64 下平均 8 个微批）。
2. **必须与全批梯度配对求一阶项**：在参数写回前（此时 `param.grad` 保存着精确的全批梯度 $g_t = \nabla L_{B_t}^{\mathrm{train}}(\theta_{t-1})$），在 FP64 下计算一阶方向导数
   $$
   \Delta L_{1,t} = \sum_{i=1}^{N_{\mathrm{total}}} \mathrm{ float64 }(g_{i,t}) \cdot \mathrm{ float64 }(\theta_{i,t} - \theta_{i,t-1}).
   $$
   > [!CAUTION]
   > **两条绝对禁令**：(1) **严禁**拿单微批损失差 $L_{m_1}(\theta_t) - L_{m_1}(\theta_{t-1})$ 去配全批梯度内积 $\langle g_t, \Delta\theta_t\rangle$（两者梯度不一致，会混入 $O(\|\Delta\theta_t\|)$ 抽样噪声，破坏泰勒余项阶数）；(2) **严禁**在计算 $L_{B_t}^{\mathrm{train}}(\theta_t)$ 时重新读取 DataLoader 触发新的随机增强或启用任何随机 Dropout，必须对暂存的同一块 $(x_{B_t}, y_{B_t})$ 在确定性前向下做 `torch.no_grad()` 计算！
3. **计算无量纲非线性失真比**：
   $$
   R_{2,t} = L_{B_t}^{\mathrm{train}}(\theta_t) - L_{B_t}^{\mathrm{train}}(\theta_{t-1}) - \Delta L_{1,t}, \qquad
   \nu_t = \frac{R_{2,t}}{|\Delta L_{1,t}| + 10^{-12}}.
   $$
   （诊断阶段 `6A-0` 在前 `225` 步每步必测、`226..6750` 步每 `5` 步测一次或全程每步全测；在线控制器优先测试零额外前向开销的状态闭合版 $\widehat{\nu}(X_t)$，并可对比低频/越界触发实测版。）

---

## 四、必过的五项自动化防错单元测试（`python -B -m phase6.math_check --test`）

在运行任何真实训练矩阵之前，Agent 必须先编写并通过 `phase6/math_check.py`，包含以下 5 项硬性自测（任一项失败不得启动训练）：

1. **微步泰勒二阶收敛检验**：在一个小型 Pre-LN ViT 与固定缓存批次 $(x_B, y_B)$ 上，取任意非零方向 $d$，检验步幅 $\xi \in \{10^{-2}, 10^{-3}, 10^{-4}\}$（FP64 模型下）：验证 $\big|[L_B(\theta+\xi d)-L_B(\theta)] / (\xi\langle g_B, d\rangle) - 1\big| = O(\xi)$ 且在 $\xi=10^{-4}$ 时误差 $< 10^{-6}$。
2. **随机流零干扰逐位恒等检验（Bit-Exact Stream Invariance）**：用同一种子运行 `Cold-AdamW` 与强制设 $u_{g,t} \equiv 1$（但完整执行全部状态计算与缓存 `no_grad` 泰勒探针）的 `ClosedLoop-SC` 共 `30` 步，断言每一步的批次样本索引、`theta`、`m`、`v` **逐位完全相等（`max_abs_diff == 0.0`）**。
3. **RAdam 全时程对齐检验**：在微型网络上从 $t = 1$ 连续运行至 $t = 20$（跨越 $\nu_t \le 5$ 到 $\nu_t > 5$ 的切换点 $t=5\to 6$），断言手写/封装的 `RAdam` 与 PyTorch 官方 `torch.optim.RAdam(..., decoupled_weight_decay=True)` 参数差异 $< 10^{-7}$ 且全程无 `NaN`。
4. **参数分组穷尽与权重衰减不变性检验**：断言 5 个功能组覆盖 `100%` 可训练参数且无重叠，每个参数的 $\lambda_i$ 与 `phase1` 原优化器分组逐坐标完全一致。
5. **发散兜底与统计复算合成反例检验**：构造含 `NaN` 发散轨迹与正常轨迹的合成记录，验证汇总程序不崩溃、不丢弃发散种子、且封顶损失与配对胜数计算精确。

---

## 五、分阶段实验协议与事前锁定门槛

### 5.1　发散兜底统一计分规则（防幸存者偏差）

在宽学习率扫描（尤其 $\eta_{\max} = 5\times 10^{-3}$）或中途冲击下，若某条轨迹在任意步出现非有限损失/参数（`NaN` 或 `Inf`）：
- 立即停止该轨迹后续步，写入 `diverged = true` 与 `failure_step = t`，**严禁将该种子从统计表中剔除**；
- 在计算跨种子平均终局验证交叉熵时，发散轨迹统一赋予封顶惩罚损失 $L_{\mathrm{cap}} = \max(\log 10,\; L_{\mathrm{val, last\_finite}})$（其中 $\log 10 \approx 2.30258509$ nats/图为 10 类均匀随机猜测交叉熵），准确率记为 `10.0%`；
- 同时并列报告**未发散存活率**、**中位数**与**逐起点配对胜数**（任意未发散轨迹对发散轨迹判胜；若同一起点两方法均发散，判平局 `0/0`，不计入严格获胜）。

---

### 阶段 6A-0：校准集 30 轮全程基线扫描与第 32 步状态归因

- **校准种子**：`4` 个独立初始化种子 `7501, 7502, 7503, 7504`。
- **学习率网格**：$\eta_{\max} \in \{1.0\times 10^{-3},\; 2.0\times 10^{-3},\; 3.0\times 10^{-3},\; 5.0\times 10^{-3}\}$，完整跑满 **30 轮（`6,750` 步）**。
- **运行矩阵 A（基线与 `r_0` 校准）**：
  - 在 `4` 种子 × `4` 学习率上运行 `Cold-AdamW`、`Warm225-AdamW`、`RAdam`；
  - 在同一校准网格上运行 `Static-RelClip` 的五点候选 $r_0 \in \{0.001, 0.002, 0.005, 0.01, 0.02\}$，选出使 `4 种子 × 4 学习率` 平均封顶终局验证交叉熵最小的唯一 $r_0^*$。
  - 验证集读出节点：第 `1, 32, 225, 675, 1125, 2250, 4500, 6750` 步（使用固定 `5,000` 张验证集、无随机增强、logits 转 FP64 计算未平滑交叉熵与 Top-1 准确率）。
- **运行矩阵 B（第 32 步四向解耦状态替换，跑至第 `6,750` 步）**：
  - 在 $\eta_{\max} \in \{1.0\times 10^{-3},\; 3.0\times 10^{-3}\}$ 与校准种子 `7501–7504` 上，保存第 32 步末 `Cold-AdamW` 状态 $(\theta_P, m_P, v_P)$ 与 `Warm225-AdamW` 状态 $(\theta_W, m_W, v_W)$（两者前 32 步共享完全相同的数据序列）。
  - 从第 33 步至第 `6,750` 步全部改走完全相同的 `Warm225` 学习率日程与相同后续批次（偏差校正步数保持真实步号 $t = 33\dots 6750$，因为四组均已真实经历 32 步非零梯度更新），比较四组终局交叉熵：
    $$(1)\ (\theta_W, m_W, v_W),\quad (2)\ (\theta_W, m_W, v_P),\quad (3)\ (\theta_P, m_P, v_W),\quad (4)\ (\theta_P, m_W, v_W).$$
  - 输出精确效应分解：二阶矩残留效应 $(2)-(1)$、权重不可逆表征损伤 $(4)-(1)$、一阶动量附加效应 $(3)-(4)$。

---

### 阶段 6A-1 & 6B：宏观状态闭合检验与闭环控制器参数冻结

1. **状态预测闭合检验（6A-1）**：
   - 在 `7501–7504` 校准轨迹上，构造极简旋转不变特征向量（至多 5 维，全部取对数/有界变换防止量纲失衡）：
     $$
     z_t = \Big[\log\big(1 + \max_{g} r_{g,t}^{\mathrm{raw}}\big),\; \log\big(1 + r_{\text{embed\_tokens}, t}^{\mathrm{raw}}\big),\; \log\big(1 + \max_{g}\chi_{g,t}\big),\; \log(\kappa_t),\; \min_{g} c_{g,t}\Big].
     $$
   - 采用**留一种子交叉验证（4 折）**与**留一学习率档交叉验证（4 折）**，用非负/带岭正则线性模型拟合 $\log(1 + \max(\nu_t, 0)) \approx w^\top z_t + b$，并与**纯时间开环基线** $z_t^{\mathrm{time}} = [\log t,\; \log \kappa_t,\; r_t^{\mathrm{RAdam}}]$ 比较预测 $\nu_t$ 及未来 `25` 步训练/验证损失恶化的均方误差与高失真事件（$\nu_t > 0.5$）AUROC。
2. **闭环随机状态反馈控制器综合与冻结（6B）**：
   - 定义状态反馈控制器 `ClosedLoop-SC`：在每步 $t$ 先由零额外前向开销特征算出预测非线性失真 $\widehat{\nu}_t = \max(0, \exp(w^\top z_t + b) - 1)$（同时允许定义一个低开销对比变体 `ClosedLoop-Probe`：仅当 $\widehat{\nu}_t > 0.5\nu_*$ 或 $t \le 32$ 时才触发一次缓存全批 `no_grad` 前向读取精确 $\nu_t$，总额外前向次数须 `< 15%` 步数即总墙钟开销 `< 5%`；主候选必须在冻结前二选一唯一指定为 `primary_controller`！）。
   - 计算瞬时目标安全增益与快制动、慢恢复包络（初值 $u_0 = 1$，$u_{\min} = 10^{-4}$）：
     $$
     u_t^* = \mathrm{clip}\!\left(\min\!\left(1,\; \sqrt{\frac{\nu_*}{\max(\tilde{\nu}_t, 10^{-12})}},\; \frac{r_*}{\max_{g\in\mathcal{G}} r_{g,t}^{\mathrm{raw}} + 10^{-12}}\right),\; u_{\min},\; 1\right),
     $$
     $$
     u_t = \begin{cases}
     u_t^*, & u_t^* < u_{t-1},\\[4pt]
     (1 - \lambda_{\mathrm{rec}}) u_{t-1} + \lambda_{\mathrm{rec}} u_t^*, & u_t^* \ge u_{t-1}.
     \end{cases}
     $$
   - 仅在 `7501–7504` 校准集上从固定小网格 $\nu_* \in \{0.15, 0.25, 0.40\}$、$r_* \in \{0.002, 0.005, 0.01\}$、$\lambda_{\mathrm{rec}} \in \{0.05, 0.10\}$ 中选定唯一参数组，连同回归权重 $(w, b)$、$r_0^*$ 及全部校准摘要文件的 SHA-256 一并写入 `phase6/frozen_config.json`。**生成该文件后立即执行一次校准锁定校验，此后严禁改动。**

---

### 阶段 6C：全新盲测起点 `7601–7608` 的两项正面基准对决

读取只读文件 `phase6/frozen_config.json`，在 **`8` 个从未使用的盲测种子 `7601–7608`** 上执行以下两项预注册实验：

#### 盲测实验 1：宽学习率稳健带宽与免预热 30 轮终局评测
- **网格**：`8` 盲测种子 × `4` 档峰值学习率 $\eta_{\max} \in \{10^{-3}, 2\times 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}\}$ × `5` 种方法（`Cold-AdamW`, `Warm225-AdamW`, `RAdam`, `Static-RelClip(r_0^*)`, `primary_controller`），完整跑至 `6,750` 步。
- **核心指标**：各学习率档的 `6,750` 步验证集未平滑交叉熵、Top-1 准确率、未发散存活率，以及跨 4 档学习率等权平均的**宽带稳健损失** $\overline{L}_{\mathrm{grid}}$。

#### 盲测实验 2：第 `1,126` 步非平稳余弦重热冲击测试（唯一固定协议，禁止自由裁量）
- **精确协议**：在 `8` 个盲测种子 `7601–7608` 上：
  - 第 `1..1125` 步（前 5 轮）：基础包络按 $\eta_{\max, 1} = 1.0\times 10^{-3}$ 的标准 30 轮日程运行（其中 `Warm225-AdamW` 在 `1..225` 步执行线性预热，其余无人工预热）；
  - **第 `1,126` 步起（第 6 轮首步，施加未预告非平稳冲击）**：**不重置**参数 $\theta_{1125}$、**不重置**历史矩 $(m_{1125}, v_{1125})$、**不重置**优化器步数计数器 $t = 1126$（模拟持续预训练或自动重热中优化器未知冲击时刻的真实场景），将基础学习率包络切换为从峰值 $\eta_{\mathrm{shock}} = 3.0\times 10^{-3}$ 余弦退火至第 `6,750` 步（终点 $10^{-5}$）：
    $$
    \eta_{\mathrm{base}}^{\mathrm{shock}}(t) = \eta_{\min} + \frac{1}{2}(\eta_{\mathrm{shock}} - \eta_{\min})\left(1 + \cos\!\left(\pi\frac{t - 1126}{6750 - 1126}\right)\right), \qquad 1126 \le t \le 6750.
    $$
  - 对比相同的 5 种方法，并**额外增加 1 个先知参照上界 `Oracle-ReWarm225`**（提前知道第 `1,126` 步发生冲击，在 `1126..1350` 步人为插入第二次 225 步线性重预热）。
- **核心读数**：冲击窗口（第 `1126, 1150, 1200, 1350` 步）的最大验证损失过冲量 $\max_t L_{\mathrm{val}}(t) - L_{\mathrm{val}}(1125)$，以及第 `6,750` 步终局验证交叉熵与准确率。

#### 事前判据（Stage 6C 盲测通过门槛）
1. **效率门槛**：`primary_controller` 在 30 轮完整训练中的中位墙钟耗时相对 `Cold-AdamW` 增加 **$\le 5\%$**。
2. **免预热有效性门槛**：在实验 1 中高学习率档及跨档平均 $\overline{L}_{\mathrm{grid}}$ 上，`primary_controller` 相对 `Cold-AdamW` 均值更优且在至少 **`7/8` 个盲测种子**上严格获胜。
3. **超越文献开环与静态裁剪基线门槛**：
   - 在**实验 1 的宽带稳健损失 $\overline{L}_{\mathrm{grid}}$** 与 **实验 2 的中途冲击终局损失（及冲击峰值过冲抑制）** 这两项核心对抗中，`primary_controller` 必须至少在一项上对 `RAdam` 和 `Static-RelClip(r_0^*)` **同时达到均值更优且至少 `7/8` 盲测种子严格获胜**，另一项不得显著劣于对照；
   - 在标准温和档 $\eta_{\max} = 1.0\times 10^{-3}$ 无冲击条件下，零预热超参的 `primary_controller` 终局精度不得比人工预设 225 步的 `Warm225-AdamW` 低超过 `0.5 pp`。
4. **官方测试集单次揭盲规则**：仅当上述验证集盲测全部完成并写入汇总后，才允许对已保存的 `6,750` 步终局评估一次官方 `10,000` 张测试集作为最终报告附表，**严禁根据测试集结果反改任何结论或主表筛选**。

---

### 阶段 6D：零重调参跨任务泛化检验（6C 通过后执行）

若阶段 6C 通过门槛，**逐字保持 `phase6/frozen_config.json` 中的全部控制器公式与参数不变（零重新校准）**，直接在 **CIFAR-100（100 类，输出熵与梯度尺度显著变化）** 上使用相同 12 层 ViT-Tiny、4 个盲测种子 `7701–7704` 与相同学习率网格 `{1e-3, 3e-3}` 复测 30 轮，检验状态归一化控制律的跨任务零调参迁移性。

---

## 六、目录结构、自动化校验与 GitHub 归档规范

`phase6/` 目录须保持清晰的模块化结构，与仓库既有风格一致：

- `phase6/PLAN.md`：锁定的实验设计、状态公式与事前门槛（在盲测前提交）；
- `phase6/math_check.py`：第四节规定的 5 项独立数学与流不变性单元测试（`python -B -m phase6.math_check --test`）；
- `phase6/records/fit/` 与 `phase6/records/test/`：每条轨迹一个轻量级 JSON 摘要（含种子、方法、学习率档、关键步验证集 FP64 交叉熵与准确率、发散标记、墙钟耗时、以及稀疏/关键窗口宏观状态摘要，使用 LF 换行符，不存模型权重与图像）；
- `phase6/frozen_config.json`：仅从 `records/fit/` 拟合生成的冻结参数与全部校准文件 SHA-256 清单；
- `phase6/verify.py`（`python -B -m phase6.verify --check`）：
  1. 自动调用 `phase6.math_check --test`；
  2. 核对 `frozen_config.json` 中记录的校准文件 SHA-256 逐字节匹配，并独立从 `records/fit/` 重算验证 $r_0^*$ 与控制器拟合系数一致；
  3. 确认无缺失盲测种子（`8/8` 齐全，不跨设备拼接），从 `records/test/` 在临时目录重生成 `phase6/results/` 下的全部 CSV/Markdown 统计表（均值、中位数、配对差、剔一范围、胜数），并与归档表格逐字节比对一致；
  4. 额外运行 `python -B -m phase5.verify --check` 确认未污染前序归档。
- **GitHub Actions 工作流**：只运行 `phase6.math_check --test`、`phase6.verify --check` 及 `30` 步微型网络 CPU 冒烟测试（总时长控制在 10 分钟以内），完整 30 轮训练统一由本机 CUDA 生成并归档摘要。
