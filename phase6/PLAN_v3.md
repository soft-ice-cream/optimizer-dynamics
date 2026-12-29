# 神经网络训练的随机动力学：第六阶段可执行研究规格书（v3 纠偏与直接闭环版）

2026 年 12 月 28 日 · 工作根目录 `C:\Users\Laplace\Documents\ChatGPT\VIB_SURELET\vit_phase2_1226`

> [!IMPORTANT]
> **给执行 Agent 的最高优先级红线（违反任一条即视为无效运行）：**
> 1. **历史与探索记录只读隔离**：
>    - **严禁修改、覆盖或删除** `phase1/` 至 `phase5/` 下任何文件（运行前后 `python -B -m phase5.verify --check` 必须通过）。
>    - **保留** `phase6/results/first12/` 与 `phase6/analyze_first12.py` 不动；将此前存在实现偏差的 12 份探索性原始记录移入 `phase6/exploratory_first12/` 封存隔离，**严禁将其混入正式 `phase6/records/fit/` 或用于拟合控制器**。
> 2. **必须修透 `first12/REPORT.md` 第 5 节查出的全部 10 项实现偏差，严禁写“假自测”**：
>    `phase6/math_check.py` **必须直接 `import` 并调用 `phase6/runner.py` 中的真实模型分组函数、真实训练步函数、真实数据采样器与真实状态探针**；严禁用两个官方优化器实例互相比较充数，严禁用合成参数名代替真实 12 层 ViT-Tiny。
> 3. **严格分三段暂停汇报（禁止一次性盲跑到底）**：
>    - **停靠点 1（约 7–8 小时）**：修完全部 10 项偏差 $\to$ 通过真 `math_check --test` $\to$ 在 `7501, 7502` × `{0.001, 0.003}` 上跑完干净版 `{Cold-AdamW, Warm225-AdamW, RAdam}` 及一组默认参数原型 `ClosedLoop-SC`（共 **16 条** 6,750 步轨迹），生成核验报告并**暂停等待确认**；
>    - **停靠点 2**：确认无误后补齐校准集 `7501–7504`（含 `Static-RelClip` 选参、控制器 6 点小网格选参与第 32 步四向状态替换），生成并锁定带 SHA-256 的 `phase6/frozen_config.json`，**暂停等待确认**；
>    - **停靠点 3**：只读加载 `frozen_config.json` 执行全新盲测种子 `7601–7608` 的宽学习率评测与第 `1,126` 步中途冲击评测，通过 `phase6.verify --check`。

---

## 一、`first12` 探索发现与本版规格的核心升级

前轮 12 条探索轨迹（见 [phase6/results/first12/REPORT.md](phase6/results/first12/REPORT.md)）已经明确了三个关键事实，直接决定本版设计：

1. **冷启动损伤在 30 轮（6,750 步）终局真实且巨大**：`Warm225` 相对 `Cold` 的终局验证准确率优势在 `0.001` 与 `0.003` 下分别高达 **`+8.36 pp`** 与 **`+8.51 pp`**，并非短窗假象。
2. **温和学习率静态启动已被 `RAdam` 覆盖，真正的突破口在“高学习率中程失稳停滞”与“中途非平稳冲击”**：
   - 在 `lr = 0.001` 无冲击下，`RAdam` 终局已达 `81.49%`（略优于 `Warm225` 的 `80.42%`）；
   - 但在 `lr = 0.003` 下，`RAdam` 前 225 步虽靠 $r_{225}\approx 0.325$ 压低步长与 `0.001` 打平（`42.19%` vs `42.33%`），第 `225..2250` 步却因开环 $r_t \to 0.86$ 对网络曲率盲视而越过非线性稳定边界（后段失真率从 `0.001` 的 `1.89%` 暴增 `25.8 倍` 至 `48.79%`），导致第 `675 -> 2250` 步完全停滞甚至倒退，终局暴跌 `13.54 pp` 至 `67.95%`（`Warm225` 更是跌至 `57.08%`）；且在 $t > 1000$ 的中途冲击下，`Warm225` 与 `RAdam` 均无保护能力。
3. **废弃有动作混淆的跨学习率线性回归代理 $\widehat{\nu}(z_t)$，升级为“无奇点有效曲率 $\bar{\mathcal{K}}_t$ 低频直接闭环反馈控制”**：
   - 修复原 $\nu_t = R_{2,t}/|\langle g_t,\Delta\theta_t\rangle|$ 在动量与当批梯度近正交时的 **`1/0` 过零伪奇点**（如第 58 步 `117.02`）；
   - 消除 `REPORT.md` 第 4 节指出的动作尺度混淆（$\tilde{\nu}_t \approx \eta_{\mathrm{eff}}(t)\mathcal{K}_t$）：直接跟踪对学习率与控制增益均具备量纲不变性的**预条件随机有效曲率** $\mathcal{K}_t = \tilde{\nu}_t / \eta_{\mathrm{eff}}(t)$；
   - 采用“前 32 步逐步 + 此后每 20 步（及过载触发，全程封顶 $\le 500$ 次）”的缓存同批 `no_grad` 直接闭环测量，总计算开销仅 **`~2.5% < 5%`**，彻底摆脱跨学习率外推失效的线性回归代理层。

---

## 二、必须逐条修透的 10 项底层实现规范（对齐 `phase1` 与 `REPORT.md` §5）

执行 Agent 在重写/修正 `phase6/runner.py` 时，必须逐项核对以下 10 条硬约束：

1. **每轮无放回全排列抽样（禁止每步独立重抽前 200 张）**：
   每轮（`225` 步）开始时对 `45,000` 张训练图像做一次确定性随机全排列，依次切出 `225` 个互不重叠的 `200` 图批次（每轮 `100%` 覆盖全部 `45,000` 张图，恢复原阶段的轮内无放回梯度激励谱）。
2. **严格执行 `8 × 25` 微批累加与两项 TF32 显式关闭**：
   启动时强制执行并写入 JSON 元数据：
   ```python
   torch.backends.cuda.matmul.allow_tf32 = False
   torch.backends.cudnn.allow_tf32 = False
   ```
   每步 `200` 张图拆为 `8` 个 `25` 图微批前反向累加梯度；当该步需要执行失真探针时，将这 8 个**已完成随机增强的微批输入张量与标签**暂存于内存列表（总计仅 `2.45 MB`），更新参数后对同一列表逐微批做确定性 `torch.no_grad()` 前向。
3. **验证集严格先转 `float64` 再算交叉熵**：
   在固定 `5,000` 张验证集（无随机增强）上，每微批模型输出 `logits` 后，**必须先执行 `logits64 = logits.to(torch.float64)`**，再在双精度下计算未平滑（`label_smoothing = 0.0`）交叉熵总和与正确样本数，彻底杜绝先算 FP32 CE 再转双精度。
4. **复用 `phase1` 原版基础日程包络（零下限余弦尾与精确步号对齐）**：
   直接调用或逐字对齐仓库原 `train.py` 的余弦尾公式（`1 <= t <= 225` 基础包络为 $\eta_{\max}$；`226 <= t <= 6750` 与原 `Warm225` 共用完全相同的零下限或原版下限余弦退火尾 $\eta_{\mathrm{base}}(t; \eta_{\max})$）。注意在余弦最后几步 $\eta_{\mathrm{base}}(t)$ 极小时所有除法均须有 $10^{-12}$ 下界保护。
5. **解耦权重衰减严格作用在旧参数 $\theta_{t-1}$ 上（禁止先更梯度再衰减新参数）**：
   所有方法的参数写回必须严格满足
   $$\theta_{i,t} = \big(1 - \eta_{\mathrm{eff}}(t)\lambda_i\big)\theta_{i,t-1} + \Delta\theta_{i,t}^{\mathrm{stoch}},$$
   不得写成 $(1 - \eta_{\mathrm{eff}}\lambda_i)(\theta_{i,t-1} + \Delta\theta_{i,t}^{\mathrm{stoch}})$。每个参数坐标的 $\lambda_i \in \{0, 0.05\}$ 必须与 `phase1` 原优化器逐坐标一致。
6. **`RAdam` 严格使用 $\nu_t > 5$ 分支阈值（修复第 5 步提前整流错误）**：
   对 $\beta_2 = 0.999$，$\nu_\infty = 1999$，$\nu_t = \nu_\infty - \dfrac{2t\beta_2^t}{1-\beta_2^t}$：
   - 第 `1..5` 步（$\nu_5 \approx 4.996 \le 5$）：**不使用二阶矩分母**，$\eta_{\mathrm{eff}}(t) = \eta_{\mathrm{base}}(t)$，$\Delta\theta_{i,t}^{\mathrm{stoch}} = -\eta_{\mathrm{base}}(t)\hat{m}_{i,t}$；
   - 第 `6..6750` 步（$\nu_t > 5$）：$r_t = \sqrt{\dfrac{(\nu_t-4)(\nu_t-2)\nu_\infty}{(\nu_\infty-4)(\nu_\infty-2)\nu_t}}$，$\Delta\theta_{i,t}^{\mathrm{stoch}} = -\eta_{\mathrm{base}}(t) r_t \dfrac{\hat{m}_{i,t}}{\sqrt{\hat{v}_{i,t}}+10^{-8}}$（记录等效增益 $u_t^{\mathrm{applied}} = r_t$，前 5 步记 `u_applied = null` 或单独标记 `unrectified = true`）。
7. **按模块类型优先的五组穷尽划分（修复 `ff.0` LayerNorm 错分进 `mlp`）**：
   遍历命名模块与参数时，**必须先判断参数所属父模块是否为 `nn.LayerNorm`**！所有 `nn.LayerNorm` 的 weight 与 bias（包括每个 Transformer 块内注意力前和 MLP `ff.0` 处的 LayerNorm，以及末端 `norm`）连同分类头 `head` **一律归入 `norm_head`**；`cls_token` 与 `pos_embed` 归入 `embed_tokens`；`patch_embed` 归入 `patch_embed`；其余非 LayerNorm 的注意力参数归入 `attn`；其余非 LayerNorm 的前馈层参数归入 `mlp`。
8. **真组级二范数与坐标加权归约（彻底消灭 `norm_head = 19.31` 的 4000 倍假值）**：
   - 对**所有方法**（包括 `Warm225` 与 `RAdam`），未控候选位移**统一固定定义**为未乘任何预热/整流/控制增益的 AdamW 原始步：
     $$w_{i,t}^{\mathrm{raw}} = -\eta_{\mathrm{base}}(t)\frac{\hat{m}_{i,t}}{\sqrt{\hat{v}_{i,t}} + 10^{-8}}.$$
   - 组级未控相对步幅**必须在组内全部坐标上先对平方求和（FP64）再开方相除**，严禁逐张量求比值再平均：
     $$r_{g,t}^{\mathrm{raw}} = \frac{\sqrt{\sum_{i\in I_g} \mathrm{float64}(w_{i,t}^{\mathrm{raw}})^2}}{\max\!\left(\sqrt{\sum_{i\in I_g} \mathrm{float64}(\theta_{i,t-1})^2},\; 10^{-3}\right)}.$$
     （在 `lr = 0.003` 首步，`norm_head` 含 25 个初值为 1 的 192 维 LayerNorm 权重，分母 $\ge \sqrt{4800} \approx 69.28$，故真实 $r_{\text{norm\_head}, 1}^{\mathrm{raw}} \le 0.00465$！）
   - 二阶矩激励响应比必须**按组内总坐标数 $|I_g|$ 等权平均**（严禁按张量个数平均）：
     $$\chi_{g,t} = \frac{1}{|I_g|}\sum_{i\in I_g}\mathrm{float64}\!\left(\frac{g_{i,t}^2}{\hat{v}_{i,t} + 10^{-16}}\right).$$
9. **真上一步动量预条件余弦 $c_{g,t}$（修复首步等于 1 的错误）**：
   必须在用 $g_t$ 覆盖更新 $m_t$ **之前**读取旧一阶矩 $m_{t-1}$（但使用更新后的当步预条件权重 $p_{i,t} = (\sqrt{\hat{v}_{i,t}} + 10^{-8})^{-1}$）：
   - 当 $t = 1$ 时，$m_0 = 0$，强制输出 $c_{g,1} = 0.0$；
   - 当 $t \ge 2$ 时，在组内全体坐标上以 FP64 归约：
     $$c_{g,t} = \frac{\sum_{i\in I_g} (p_{i,t} m_{i,t-1})(p_{i,t} g_{i,t})}{\sqrt{\sum_{i\in I_g}(p_{i,t} m_{i,t-1})^2}\sqrt{\sum_{i\in I_g}(p_{i,t} g_{i,t})^2} + 10^{-12}}.$$
10. **无过零奇点的泰勒非线性失真度 $\tilde{\nu}_t$ 与分项完整日志**：
    在探针步 $t$，令 $\Delta\theta_t = \theta_t - \theta_{t-1}$ 为含权重衰减的真实总位移，$\Delta\theta_t^{\mathrm{stoch}} = \theta_t - (1 - \eta_{\mathrm{eff}}(t)\lambda)\theta_{t-1}$ 为真实随机步位移。在 FP64 下分别计算并**全部独立落盘保存**：
    - 更新前同批训练损失 $L_{\mathrm{before}, t} = L_{B_t}^{\mathrm{train}}(\theta_{t-1})$（`label_smoothing = 0.1`）；
    - 更新后同批训练损失 $L_{\mathrm{after}, t} = L_{B_t}^{\mathrm{train}}(\theta_t)$（同一缓存增强张量，`no_grad`，`label_smoothing = 0.1`）；
    - 精确一阶方向导数 $\Delta L_{1,t} = \sum_i g_{i,t}(\theta_{i,t} - \theta_{i,t-1})$；
    - 精确泰勒高阶余项 $R_{2,t} = L_{\mathrm{after}, t} - L_{\mathrm{before}, t} - \Delta L_{1,t}$；
    - 预条件柯西—施瓦茨一阶能量上界（永不过零，解决动量与梯度正交时的分母奇点）：
      $$B_{1,t} = \sqrt{\sum_i p_{i,t} g_{i,t}^2}\cdot\sqrt{\sum_i \frac{(\Delta\theta_{i,t}^{\mathrm{stoch}})^2}{p_{i,t}}}, \qquad E_{1,t} = \max\!\big(|\Delta L_{1,t}|,\; 0.25\, B_{1,t},\; 10^{-12}\big);$$
    - **无奇点非线性失真度**：
      $$\tilde{\nu}_t = \frac{R_{2,t}}{E_{1,t}}.$$

---

## 三、直接闭环随机非线性反馈控制器（`ClosedLoop-SC`）精确定义

彻底移除线性回归代理层，直接以可观测的**预条件随机有效曲率包络 $\bar{\mathcal{K}}_t$**（量纲为 $\mathrm{LR}^{-1}$）与**组级相对步幅信任域 $r_*$** 实施标量有效学习率闭环反馈控制：

### 3.1　每步动作决策（在写回 $\theta_t$ 之前计算，零额外前向延迟）

控制器维护一个单标量状态：上一探针步估计的有效曲率包络 $\bar{\mathcal{K}} \ge 0$（训练开始前初始化为 $\bar{\mathcal{K}} = 0$，最近探针步号 $t_{\mathrm{last}} = 0$）。

在步 $t \ge 1$，计算出 $g_t, m_t, v_t$ 及五组的 $r_{g,t}^{\mathrm{raw}}, \chi_{g,t}$ 后，**在更新 $\theta_t$ 之前**计算当步标量控制增益 $u_t \in [u_{\min}, 1]$（其中 $u_{\min} = 10^{-4}$）：

$$
u_t^{\mathrm{trust}} = \frac{r_*}{\max_{g\in\mathcal{G}} r_{g,t}^{\mathrm{raw}} + 10^{-12}}, \qquad
u_t^{\mathrm{curv}} =
\begin{cases}
1.0, & \bar{\mathcal{K}} = 0\text{（即 } t = 1\text{ 首次探针前，由 }u_1^{\mathrm{trust}}\text{ 单独制动）},\\[4pt]
\dfrac{\nu_*}{\eta_{\mathrm{base}}(t)\,\bar{\mathcal{K}} + 10^{-12}}, & \bar{\mathcal{K}} > 0,
\end{cases}
$$

$$
u_t = \mathrm{clip}\!\Big(\min\!\big(1.0,\; u_t^{\mathrm{trust}},\; u_t^{\mathrm{curv}}\big),\; u_{\min},\; 1.0\Big).
$$

随后以有效学习率 $\eta_{\mathrm{eff}}(t) = u_t \eta_{\mathrm{base}}(t)$ 执行参数更新：
$$
\theta_{i,t} = \big(1 - u_t \eta_{\mathrm{base}}(t)\lambda_i\big)\theta_{i,t-1} + u_t w_{i,t}^{\mathrm{raw}}.
$$

### 3.2　低频 + 过载触发探针与有效曲率包络更新（总开销 `~2.5% < 5%`）

步 $t$ 被选为**控制器闭环探针步**当且仅当总已探测次数 `< 500` 且满足以下任一确定性条件：
1. **启动精测窗**：$1 \le t \le 32$；
2. **常规心跳**：$(t - 32) \bmod 20 == 0$；
3. **非平稳冲击触发**：$t > 32$ 且出现以下任一突变信号：
   - 基础日程跳升：$\eta_{\mathrm{base}}(t) > 1.15\,\eta_{\mathrm{base}}(t-1)$；
   - 二阶矩激励过载：$\max_{g\in\mathcal{G}} \chi_{g,t} > 4.0$；
   - 候选步幅突跳：$\max_{g\in\mathcal{G}} r_{g,t}^{\mathrm{raw}} > 1.5\,\max_{g\in\mathcal{G}} r_{g,t-1}^{\mathrm{raw}}$。

若步 $t$ 为探针步（且 $\eta_{\mathrm{eff}}(t) > 10^{-10}$），在写回 $\theta_t$ 后立即在缓存增强批次上执行一次 `no_grad` 前向测得 $\tilde{\nu}_t$，按下式更新有效曲率包络 $\bar{\mathcal{K}}$：

$$
\mathcal{K}_t = \frac{\mathrm{clip}(\tilde{\nu}_t,\; 0.0,\; 5.0)}{\eta_{\mathrm{eff}}(t)}, \qquad \Delta t = t - t_{\mathrm{last}},
$$

$$
\bar{\mathcal{K}} \leftarrow
\begin{cases}
\mathcal{K}_1, & t = 1,\\[4pt]
0.5\,\bar{\mathcal{K}} + 0.5\,\mathcal{K}_t, & t > 1 \text{ 且 } \mathcal{K}_t > \bar{\mathcal{K}}\quad\text{（曲率升高：快速响应制动，兼顾抗单批噪点）},\\[4pt]
(1 - \alpha_{\mathrm{rel}})\bar{\mathcal{K}} + \alpha_{\mathrm{rel}}\mathcal{K}_t, & t > 1 \text{ 且 } \mathcal{K}_t \le \bar{\mathcal{K}}\quad\text{（曲率缓和：按步数恒定时间常数平滑释放）},
\end{cases}
$$

其中 $\alpha_{\mathrm{rel}} = 1 - (1 - \lambda_{\mathrm{step}})^{\Delta t}$，固定衰减率常数 **$\lambda_{\mathrm{step}} = 0.05$**（对应物理半衰期约 `13.5` 个训练步，与探针间隔 $\Delta t = 1$ 或 $20$ 无关），并更新 $t_{\mathrm{last}} \leftarrow t$。非探针步保持 $\bar{\mathcal{K}}$ 不变。

> [!TIP]
> **为什么这一闭环律在四个工况下均自洽且无锯齿振荡：**
> 1. **不动点精确自洽**：局部二次区 $\tilde{\nu}_t \approx \eta_{\mathrm{eff}}(t)\mathcal{K}_{\mathrm{true}}$，测量值除以 $\eta_{\mathrm{eff}}(t)$ 直接还原与当前动作 $u_t$ 无关的本征有效曲率 $\mathcal{K}_{\mathrm{true}}$，平衡点恒稳定在 $u_{\mathrm{eq}} = \min(1, \nu_* / (\eta_{\mathrm{base}}\mathcal{K}_{\mathrm{true}}))$，不会发生“一刹车失真变小 $\to$ 下一步立刻松刹车冲回 1.0”的锯齿震荡；
> 2. **温和档 `lr = 0.001` 自动退让**：首步由 $r_* / r_{\text{embed}, 1}^{\mathrm{raw}}$（如 `0.006 / 0.051 ≈ 0.12`）与 $\mathcal{K}_1 \approx 5800$ 共同压住冷启动冲击；第 100–200 步后 $\mathcal{K}_t$ 降至 `~180`，$\nu_* / (0.001 \times 180) > 1 \implies u_t = 1.0$，完全不拖慢中后期收敛；
> 3. **高压档 `lr = 0.003 / 0.005` 阻止中程停滞**：当第 `225..2250` 步 `RAdam` 盲目放开 $r_t$ 导致失稳停滞时，闭环控制器实时测到 $\eta_{\mathrm{base}}\bar{\mathcal{K}} > \nu_*$，持续将有效学习率钳制在切线有效边界内；
> 4. **第 `1,126` 步中途冲击零延迟护航**：第 `1,126` 步 $\eta_{\mathrm{base}}$ 刚跳升 3 倍时，**在写回 $\theta_{1126}$ 之前** $u_{1126}^{\mathrm{curv}} = \nu_* / (\eta_{\mathrm{base}}(1126)\bar{\mathcal{K}}_{1125})$ 就已自动按比例压低首步增益，并同时触发当步探针更新 $\bar{\mathcal{K}}_{1126}$。

**公平计时规则**：在阶段 6C 盲测计时对比中，基线方法（`Cold-AdamW`、`Warm225-AdamW`、`RAdam`、`Static-RelClip`）**关闭**诊断探针前向（仅做自身标准训练步），而 `ClosedLoop-SC` **包含**其真实的闭环探针前向耗时，直接检验真实部署额外墙钟时间是否 $\le 5\%$。

---

## 四、反作弊真单元测试（`python -B -m phase6.math_check --test`）

`math_check.py` 必须直接调用 `phase6/runner.py` 的真实函数与真实 12 层 ViT-Tiny，通过以下 **6 项硬断言**：

1. **轮内全排列无放回断言**：调用 `runner.py` 的真实批次索引生成器运行 1 轮（`225` 步 × `200` 张），断言 `len(all_idx) == 45000` 且 `len(set(all_idx)) == 45000`。
2. **真实 ViT 分组与 `19.31` 假值歼灭断言**：实例化真实 12 层 ViT-Tiny，调用 `runner.py` 分组函数断言：（a）5 组参数总数等于模型总可训练参数且互斥；（b）`attn` 与 `mlp` 组中**不含任何 `nn.LayerNorm` 参数**（`ff.0` 等全部在 `norm_head`）；（c）每个参数的 $\lambda_i$ 与 `phase1` 一致；（d）在 `lr = 0.003` 下调用 `runner.py` 跑第 1 步，断言 **`r_raw["norm_head"] < 0.005`** 且 **`0.10 < r_raw["embed_tokens"] < 0.25`** 且五组 **`c_g == 0.0`**！
3. **`runner.py` 真实 `RAdam` 跨越 $t=5\to 6$ 对齐断言**：调用 `runner.py` 的真实 `RAdam` 更新逻辑在微型模型上跑 $t = 1\dots 10$，逐步与独立实例化的 `torch.optim.RAdam(..., decoupled_weight_decay=True)` 比对参数，断言**包括第 5 步和第 6 步在内的每一步**最大绝对误差 `< 1e-6`，且 `runner.py` 的 `Cold-AdamW` 与官方 `torch.optim.AdamW` 跑 10 步最大绝对误差 `< 1e-6`（验证先旧参衰减顺序正确）。
4. **微步泰勒二阶收敛与正交零奇点断言**：调用 `runner.py` 的真实探针函数：（a）在 FP64 下验证步幅缩放 $\xi \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ 时 $|(L_{\mathrm{after}}-L_{\mathrm{before}})/(\xi\langle g,d\rangle) - 1| < 10^{-6}$（$\xi=10^{-4}$）；（b）构造 $\langle g, \Delta\theta^{\mathrm{stoch}}\rangle = 0$ 但 $\|g\|>0, \|\Delta\theta^{\mathrm{stoch}}\|>0$ 的正交步，断言 `E1 == 0.25 * B1 > 0` 且 `nu_tilde` 有限无爆炸。
5. **随机流逐位零干扰断言（禁止两个 AdamW 自比！）**：必须分别调用 `runner.py` 的 `method="Cold-AdamW"`（无探针）与 `method="ClosedLoop-SC"`（强制固定增益 $u_t \equiv 1$，但**照常开启前 30 步逐步缓存 `no_grad` 探针与全部状态归约**）在真实 ViT-Tiny 上同种子跑 `30` 步，断言第 30 步末全体参数与两矩 **`max_abs_diff == 0.0`**，且两项 TF32 开关均为 `False`。
6. **闭环控制器不动点与发散封顶统计自测**：在二次函数 $L(\theta)=\frac{1}{2}\kappa\|\theta\|^2$ 上验证 `ClosedLoop-SC` 的 $\bar{\mathcal{K}}_t$ 收敛至常数且 $u_t$ 平稳无锯齿震荡；并用含 `NaN` 的合成摘要验证汇总脚本严格按 $\max(\log 10, L_{\mathrm{last}})$ 封顶计分、不丢弃任何发散种子。

---

## 五、三段式执行协议与事前锁定门槛

### 停靠点 1：16 条干净核心轨迹核验（修完代码后只先跑这一步！）

- **种子**：`7501, 7502`
- **峰值学习率**：$\eta_{\max} \in \{1.0\times 10^{-3},\; 3.0\times 10^{-3}\}$
- **方法（4 种）**：
  1. `Cold-AdamW`（开启诊断探针以便对比真实 $\tilde{\nu}_t$ 与 $\mathcal{K}_t$）；
  2. `Warm225-AdamW`（开启诊断探针）；
  3. `RAdam`（修复 $\nu_t>5$ 后的标准实现，开启诊断探针）；
  4. `ClosedLoop-SC-proto`（默认原型参数 $\nu_* = 0.30,\; r_* = 0.006,\; \lambda_{\mathrm{step}} = 0.05$，按 3.2 节闭环探针运行）。
- **本段交付物与暂停要求**：跑完这 `2 × 2 × 4 = 16` 条 6,750 步轨迹（预计约 7–8 小时）后**立即暂停**，输出 `phase6/results/clean16_check/REPORT.md` 与里程碑/状态分布表，核验：（1）10 项旧偏差已全部归零；（2）原型 `ClosedLoop-SC-proto` 在 `0.001` 下是否保住 `Warm225/RAdam` 水平（`~80%+`），同时在 `0.003` 下是否消除了第 `675..2250` 步的失稳停滞并显著超越 `Warm225` 与 `RAdam`。

---

### 停靠点 2：补齐校准集 `7501–7504`、第 32 步状态归因与冻结 `frozen_config.json`

在停靠点 1 确认通过后执行：

1. **校准网格（种子 `7501–7504` × 学习率 `{1e-3, 2e-3, 3e-3, 5e-3}`）**：
   - 补齐 `Cold-AdamW`、`Warm225-AdamW`、`RAdam`；
   - **校准 `Static-RelClip`**：采用与 `ClosedLoop-SC` 同构的全局标量组最大步幅限幅 $u_t^{\mathrm{clip}} = \min\!\big(1, r_0 / (\max_g r_{g,t}^{\mathrm{raw}} + 10^{-12})\big)$（精确剥离“仅有相对步幅护栏、无有效曲率反馈 $\bar{\mathcal{K}}_t$”的对照效应！），从四点网格 $r_0 \in \{0.003, 0.005, 0.008, 0.012\}$ 中按校准网格平均封顶终局验证交叉熵选出唯一最优 $r_0^*$；
   - **校准 `ClosedLoop-SC`**：固定 $\lambda_{\mathrm{step}} = 0.05$，仅在紧凑 6 点网格 $\nu_* \in \{0.20, 0.30, 0.45\} \times r_* \in \{0.006, 0.010\}$ 上按同一校准集平均封顶终局验证交叉熵选出唯一最优 $(\nu_*^*, r_*^*)$（停靠点 1 已跑完的 `(0.30, 0.006)` 直接复用，不重复计算）。**注意：校准阶段绝不运行中途冲击实验选参，使盲测实验 2 成为 100% 零样本非平稳冲击检验！**
2. **第 32 步四向解耦状态替换归因（种子 `7501–7504`，学习率 `{1e-3, 3e-3}`，跑满 6,750 步）**：
   保存第 32 步末 `Cold` 状态 $(\theta_P, m_P, v_P)$ 与 `Warm225` 状态 $(\theta_W, m_W, v_W)$，第 `33..6750` 步统一走 `Warm225` 日程与相同批次（复用已有 `(W,W,W)`，仅需新跑 `(W,W,P)`、`(P,P,W)`、`(P,W,W)` 三支），定量分解二阶矩残留与权重不可逆表征损伤。
3. **生成并锁定 `phase6/frozen_config.json`**：写入 $r_0^*, \nu_*^*, r_*^*, \lambda_{\mathrm{step}}=0.05$ 及 `phase6/records/fit/` 全部文件的 SHA-256 清单，**暂停汇报后再进入盲测**。

---

### 停靠点 3：全新盲测起点 `7601–7608` 的两项正面基准对决（Stage 6C）

只读读取 `phase6/frozen_config.json`，在从未触碰的 **`8` 个盲测种子 `7601–7608`** 上执行（基线关闭探针计时，`ClosedLoop-SC` 含真实探针计时）：

1. **盲测实验 1（宽学习率稳健带宽，30 轮 = 6,750 步）**：
   `8` 种子 × `4` 档峰值学习率 `{1e-3, 2e-3, 3e-3, 5e-3}` × `5` 种方法（`Cold-AdamW`, `Warm225-AdamW`, `RAdam`, `Static-RelClip(r_0^*)`, `ClosedLoop-SC`）。
2. **盲测实验 2（第 `1,126` 步零样本非平稳重热冲击，30 轮 = 6,750 步）**：
   `8` 种子上，前 `1..1125` 步按 $\eta_{\max,1}=10^{-3}$ 运行；**第 `1,126` 步起不重置 $\theta, m, v$ 与步号 $t$**，基础包络跳升至峰值 $\eta_{\mathrm{shock}} = 3\times 10^{-3}$ 余弦退火至第 `6,750` 步。对比上述 5 种方法及先知参照上界 `Oracle-ReWarm225`（提前知晓 `t=1126` 并在 `1126..1350` 步人为插入 225 步线性重预热）。

#### 盲测成功判据（事前固定）
- **开销门槛**：`ClosedLoop-SC` 相对无探针 `Cold-AdamW` 的中位总墙钟耗时增加 **$\le 5\%$**；
- **免预热恢复门槛**：实验 1 跨 4 档平均封顶验证损失 $\overline{L}_{\mathrm{grid}}$ 优于 `Cold-AdamW` 且至少 **`7/8` 盲测种子**严格获胜；在温和档 `1e-3` 上终局精度不低于 `Warm225-AdamW` 超过 `0.5 pp`；
- **核心创新门槛（超越开环 `RAdam` 与几何限幅 `Static-RelClip`）**：在**实验 1 的宽带平均损失 $\overline{L}_{\mathrm{grid}}$（或高压档 `3e-3 / 5e-3` 终局损失）** 与 **实验 2 的零样本中途冲击终局损失（及冲击过冲抑制）** 中，至少有一项对 `RAdam` 与 `Static-RelClip(r_0^*)` **同时达到均值更优且至少 `7/8` 盲测种子严格获胜**。
- **单次测试集揭盲与独立核验**：验证集全部锁定后，对终局状态单次评估官方 `10,000` 张测试集写入附表；最后必须同时通过 `python -B -m phase6.verify --check` 与 `python -B -m phase5.verify --check`。
