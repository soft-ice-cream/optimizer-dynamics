# 第四阶段的复算与数据边界

## 先复算存档

从仓库根目录运行。只核对已归档统计时，用 Python 3.12 或 3.13 标准库，无需图像、模型权重或网络连接。保留断言，避免使用 -O。

~~~sh
python -B -m phase4.verify --check
~~~

有 selection.json 时，这条命令在临时目录从原始 JSON 重建数据表、图和自动生成的报告，检查文件清单和每个数值，且不改写存档。尚无该文件的开发提交只作部分核验。若其中 primary 为空值，两组仍都不完整，表示中途留档，results 下暂列 CUDA 已完成组、replication 下列 CPU 已完成组。两平台不能补位合并。正式收齐后以 primary 指定的平台为准。手写分析文档由读者对照结果表检查。如在副本里确需重新生成表格，运行以下命令。

~~~sh
python -B -m phase4.verify --write
python -B -m phase4.verify --check
~~~

- [核验入口](verify.py) 调用 [几何与动作核验](audit.py)、[统计重算](stats.py)、[静态和终点子空间诊断](identity.py)、[换轨道的方向折损](transfer.py) 及 [频率界](frequency.py)。独立算法使用原始 14 维记录和两份读出批次的交叉熵，不能从这些小文件反推完整网络。CSV 使用原始单位。数值容差见核验入口。非 CSV 自动生成文件逐字节检查。
- [跨设备与交叉伴随](compare.py) 和 [额外两次重抽](more.py) 只核对各自能配对的 CPU 条目。六次联合行列式由 [six.py](six.py) 用整数网格累加。原始报告记录文件级 SHA-256，指 UTF-8、LF 换行的 JSON。GitHub 临时产物是 ZIP，下载时另核对 ZIP 的摘要。长期使用仓库内的小文件即可。
- 两种设备的编号和图像抽样流相同，不能把两个平台合成双倍独立起点。即使舍入级差异很小，也需核对它是否改变符号和决策。主比较和备用平台的选用条件见[事前方案](PLAN.md)。

## 计算来源

|工作|首次固定的方案和脚本|GitHub Actions 真实运行|
|---|---|---|
|主实验|[四条重抽及有限干预](https://github.com/soft-ice-cream/optimizer-dynamics/tree/caa48f16f7d67676d1b8bc6b5bfa9328b72c789f/phase4)|[16 个 CPU 作业](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51898819222)|
|交换终点|[两个终端梯度的交叉反传](https://github.com/soft-ice-cream/optimizer-dynamics/tree/c808e91b25b0617db9c26d83fd7e46ecb2ddf6f1/phase4)|[8 个 CPU 作业](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51899110014)|
|增加预演数|[额外两条重抽](https://github.com/soft-ice-cream/optimizer-dynamics/tree/68fb65af24723504d8aa4e1330962f24f3a0c0bb/phase4)|[4 个 CPU 作业](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51900802797)|

[主工作流](../.github/workflows/vit-conditional.yml)、[交叉工作流](../.github/workflows/vit-cross.yml)、[增加重抽工作流](../.github/workflows/vit-extra.yml) 均用标准 Ubuntu CPU 运行器，按矩阵拆分，支持手动重跑。新作业只输出临时产物，不自动覆盖归档。 [复算工作流](../.github/workflows/conditional-check.yml) 用于检查提交后的结果。主实验开始后追加了可选 --extra 开关，默认仍执行原流程。各次运行的不可变版本以表中提交为准。

### 本地单项重放

在空白 Python 3.12 环境中安装与本次 GitHub 作业相同的主要依赖。在安装依赖前，先确认有足够磁盘和内存。要减少下载，设置环境变量 CIFAR_HOME 指向已有的 CIFAR-10 缓存目录，默认位置为 ./data。先执行不下载数据的小型核验。

~~~sh
python -m pip install numpy==2.2.6
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -B -m phase3.check
python -B -m phase4.joint --arm R --seed 6801 --smoke
python -B -m phase4.run --arm W --seed 6807 --extra --smoke
python -B -m phase4.redraw --native cpu
~~~

按需执行真实训练。避免与仓库存档混用，命令使用新的输出位置。交叉作业直接在当前目录输出 joint-W-6801.json。同名文件存在时会报错。

~~~sh
python -B -u -m phase4.run --arm W --seed 6801 --out rerun
python -B -u -m phase4.joint --arm W --seed 6801
python -B -u -m phase4.run --arm R --seed 6808 --extra --out rerun
~~~

主实验去掉 --arm 和 --seed 可顺序运行全部 16 组。增加 --resume 时跳过已有同设备、同编号的完整记录，不能用于切换版本后混合结果。使用 --device cuda 要先配好 CUDA 版本的 PyTorch 并准备好数据。独立备份在 Windows RTX 5060 Laptop 上运行，PyTorch 2.9.0.dev20250909+cu128。用相同环境执行以下核对。

~~~sh
python -B -m phase4.redraw --native cuda
~~~

## 可复现到哪一层

- [训练与数据](../train.py) 使用固定划分，从 5 万张训练图中每类选 4500 张进入本研究。数据加载函数同时构造另 5000 张的张量，调用者丢弃它们。未在它们上面选向或评价，亦未使用官方测试集。每次新抽的 400 张只对该次训练后缀留出。每次抽完重置总体，图像可能在另一次用过，尤其可能出现在预演里。
- [优化器配置](../phase1/run.py) 决定两种学习率及衰减分组，[状态恢复](../phase1/cpu.py)、[Hessian 向量积](../phase2/gate.py) 和 [离散反传](../phase3/run.py) 直接沿用前阶段实现。主程序 [run.py](run.py) 在第 33 步存下网络和优化器状态并在各分支恢复，额外重置步骤计数。状态摘要 state 只覆盖当时的参数，未对两个矩另作哈希。轨道逐步重算梯度并检查相对误差，小网络核验对照自动微分。没有保存真实 ViT 全量反向图作第二次独立求导。
- [抽样审计](redraw.py) 重建起点划分、每次重抽的样本索引、原记录的交集大小和裁剪翻转随机数生成器状态。crop_rng 记录的是增强结束时的生成器状态，不能代替图像逐字节核验。额外重抽文件中 probe_in_preview 的空列表表示未单列与主预演的交集，不能解读为图像无重叠。前瞻比较中第 5、6 条仅提供评价导数，它们的 h、e 等只参与六条轮换和代数诊断。
- [初始值舍入](../phase3/rounding.py) 给出均匀初始化的两套可核对结果。[网格检查](../phase3/initial.py) 用固定偏移检查位置和类别向量。两套软件分别核对本机参数摘要、索引与增强流，不能据此要求参数、后续状态和损失逐位相同。
- 预演起点为完整的第 33 步状态。该步干预只变动 14 块沿各自原方向的位移大小，不改写已经计算的矩。后 15 步均按原优化器更新两个矩。数值比较以每图交叉熵为准。记录中的准确率是 400 张图上的离散读数，不足以判断长期精度。计时由各方法共用的片段重构，详见[统计说明](STATS.md)。
