# 第五阶段复算指南

## 先查方案与证据

[主实验事前方案](PLAN.md)在[首个提交](https://github.com/soft-ice-cream/optimizer-dynamics/commit/9a3b897c8853b5f26fc5854b82d30ad5a0f8c0e8)里与训练程序和预测器一起提交。每种优化器先用 7101 至 7108 校准，7201 至 7208 只做评价。GitHub 的 [CPU 校准](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51905241446)包含全部十六个组合。[冻结校准结果的提交](https://github.com/soft-ice-cream/optimizer-dynamics/commit/9db06d3682cbd830723237969d081cc61c093e82)触发[新起点盲测](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51907052331)。运行代码先把两组的特征与七种损失差预测固定，再创建两条后续训练和两份读出。校准摘要在本机用标准库拟合小型岭回归，完整预测参数随提交给运行器。GitHub 校验作业会独立重拟合。主实验提交和本地复现按同一计算顺序进行，各设备使用自己的校准结果。

另有两批 GitHub 补充。它们不是对主实验的追加样本。

- [同权重换历史矩](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51905780957)使用 7301 至 7308，见[四格设计](STATE.md)。运行器分别核对一条后续内同参数首次受力时的梯度，确认旧矩未进入网络前向。每个时间点和读出只存几个对比向量的内积。
- [逐步输出差](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51906398389)使用 7401 至 7408，见[探索性设计](DENSE.md)。同一个第 35 批是预报所需的已知信息。只有第 36 至 48 步是两条独立后续。时间点系数和递推律在独立的前四个起点离线拟合，再读取后四个起点作比较。不会把公式离线重算说成训练时部署。

## 仅用摘要复算

从仓库根目录运行，Python 3.12 或 3.13。以下检查不依赖 PyTorch，不获取图片，也不执行网络训练。请保留 Git 仓库约定的 LF 文件末尾，源摘要逐字节匹配。复算会在系统临时目录重新生成表格并与公开表格比对。

~~~sh
python -B -m phase5.math_check --test
python -B -m phase5.redraw --records-only
python -B -m phase5.dense_check --records-only
python -B -m phase5.dense_check --data phase5/dense_cuda --platform cuda --records-only
python -B -m phase5.verify --check
~~~

[selection.json](selection.json) 保存主设备、完整性标记和各组计数。[verify.py](verify.py) 的 --check 会额外运行预测、统计、噪声分解、两时刻、方向投影、递推与变号计数的合成反例。--write cpu 或 --write cuda 会改写汇总和选择记录，仅用于创建新的归档。禁止将局部面板改成主面板或事后更换好看的平台。预览时用 --provisional，不依据部分值判定通过。

|文件夹或文件|内容|
|---|---|
|cpu 与 cuda|同一套起点在两种设备上的摘要，每条包含两组独立重抽|
|model-cpu.json 与 model-cuda.json|盲测使用的七个预测规则所需的数值与校准记录哈希|
|kernel-cpu.json 与 kernel-cuda.json|次要函数检验的单系数与来源，仅从本平台校准样本估计|
|state|两个参数快照和两份完整历史矩的四格交叉试验|
|dense 与 dense_cuda|共享第 35 批之后的逐时响应内积与逐类均值，分别来自 GitHub 与 [CUDA 备份](BACKUP.md)|
|results 与 replication|主组与另一平台的损失、函数、逐起点及分组表。逐时分析未入主表的另一平台放入 replication|
|diagnostic|设备差异、状态干预和逐时响应的补充结果|

交叉熵的表格采用 nats/图。交叉风险与响应半平方分别使用损失平方或 logits 平方，Markdown 表中的缩放看各表说明。CSV 保留原单位。交叉量在有限样本中可为负，程序不作正部截断。若某个校准集合缺失，对应的时距或递推模型不能拟合。没有用另一平台的剩余记录补齐。

## 复核随机流与运行训练

GitHub 工作流使用 Ubuntu 标准 CPU 运行器、Python 3.12、NumPy 2.2.6、PyTorch 2.8.0 和 torchvision 0.23.0。GPU 备份为 Windows、RTX 5060 Laptop 和 PyTorch 2.9.0.dev20250909+cu128。测试前保留同一平台上的初始化规则、CPU 采样与增强流、FP32 更新以及相应的多线程设置。完整工作流依次做数学自测、复算、安装 CPU 依赖、重建抽样和小网络训练核验。

~~~sh
python -B -m phase5.redraw --native cpu
python -B -m phase5.dense_check --native cpu
python -B -m phase5.run --arm W --seed 7101 --smoke
python -B -m phase5.run --arm R --seed 7201 --split test --model phase5/model-cpu.json --smoke
python -B -m phase5.state --arm W --seed 7301 --smoke
python -B -m phase5.conditional --arm R --seed 7401 --smoke
~~~

--native cpu 指生成 GitHub 初值的环境。--native cuda 指生成本地备份初值的环境，二者都在 CPU 构造网络。详见[主实验抽样核对](REDRAW.md)与[逐步试验核对](DENSE_CHECK.md)。小网络只检验程序路径，不计入实验。浮点轨迹可能因指令集、软件版本和归约顺序发生差别，设备间核对只说明数值稳定度。

从零运行主实验时设置 CIFAR_HOME 指向 CIFAR-10 根目录。CPU 缺数据会经 torchvision 下载，CUDA 要求预先准备。以下命令只在新的 replay 目录写摘要。每一轮训练很耗时，同一平台重跑的总耗时字段不同，结果文件哈希也会随之变化。

~~~sh
python -B -u -m phase5.run --device cpu --split fit --out replay/cpu
python -B -m phase5.predict --fit replay/cpu --out replay/model-cpu.json
python -B -m phase5.functional --data replay/cpu --model replay/kernel-cpu.json
python -B -u -m phase5.run --device cpu --split test --model replay/model-cpu.json --out replay/cpu
python -B -m phase5.statistical --data replay/cpu --out replay/report
python -B -m phase5.functional --data replay/cpu --model replay/kernel-cpu.json --out replay/report
~~~

每个平台的校准和测试各 16 个作业。要检查单个组合加 --arm W --seed 7101 等参数。每次盲测都使用同一轮重跑中冻结的校准结果。补充试验分别按[状态工作流](../.github/workflows/vit-memory-supplement.yml)和[逐时工作流](../.github/workflows/vit-memory-profile.yml)逐个组合运行。仓库没有保留图片、训练模型权重或常驻服务。这里的观测只覆盖网络启动期的一段短轨迹。
