# 逐步响应的备用复算

逐步响应是单独追加的探索性检验。GitHub 的逐步任务启动后出现较长的排队。与主任务一样，在资源允许时可以用同一份计算在本机 GPU 备份。这里单独登记调度调整，不改变 [DENSE.md](DENSE.md) 的预测目标、样本、读出、估计量或验证起点。决定准备备用复算时 GitHub 已收到 R 7402、7403 两份校准记录，没有读到 7405 至 7408 的评价记录。

- 优先在 GitHub 收齐全部 16 个组合。不齐且时间允许时，待主任务的本地盲测结束，再依次运行整组 7401 至 7408。每个起点仍用原始 [conditional.run](conditional.py)，只减少重复载入数据和解释器启动的次数。
- GitHub 的记录保存于 dense，本地整组另存于 dense_cuda。各自四个起点拟合、四个不同起点评价。汇总时优先采用完整 GitHub 组，其次采用完整 CUDA 组。均不齐时只给 GitHub 的不完整结果。若有另一平台记录则在 replication 中分列。任何情况下均不跨平台补起点。互相重叠的起点需检查全部抽样摘要相同。
- 主实验的设备优先规则独立于这里的补充。这里的计数、图和二阶预报不改变主结论。原 CPU 四格换矩补充独立保存，不在本程序里运行。

使用事先准备好 CIFAR-10 的同一台 GPU。在仓库根目录设置 CIFAR_HOME 后运行

~~~sh
python -B -m phase5.profile_backup
python -B -m phase5.dense_check --data phase5/dense_cuda --platform cuda --native cuda
~~~

源记录包含每条轨迹的初始化、随机数据及读出指纹。相同 CPU、CUDA 起点只检查随机流以及统计结果，两个软件环境的浮点结果无须逐位相等。复算归档时使用 [verify.py](verify.py)。
