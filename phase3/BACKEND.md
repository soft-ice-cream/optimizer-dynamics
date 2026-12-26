# 计算平台与时限补充

[事前方案](PLAN.md)与原始 CPU 工作流同次提交。[GitHub 作业](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51892709533)启动时仅有两个进入计算，另十六个仍在排队，因此同时准备 CUDA 备份。衰减、状态、约束、样本拆分、选择和所有判断标准保持不变。为避免追加材料重复触发整套训练，后续复跑完整工作流需手动触发。

若完整 GitHub 标准 CPU 组能在北京时间 12:35 前完成，主报告优先它。否则采用同一设备完整运行的 CUDA 组，已完成的 GitHub CPU 组另作复核。不同设备结果不拼凑胜数，跨硬件复核记录初始化、排列哈希、等时预算批数和损失差异。部分任务来不及完成时，披露实际样本数，不降低既定门槛。

CUDA 使用已有的 CIFAR_HOME，所有样本排列、增强与初始化仍由 CPU 生成。单精度、关闭 TF32、确定性计算、每 25 张累积，与 CPU 共享同一个 run 函数。预算计时点会同步 CUDA，硬件差异会改变等时静态对照的批数。每个种子文件记录了实际批数，复跑时可以给单作业指定 --time-batches。原先 CPU 版 JSON 不含 backend 字段，按 cpu 处理。

在仓库根目录可运行 python -Bm phase3.gpu --out fresh-output 复算完整 CUDA 组。用 --jobs W6701 R6701 可缩小范围。只把小型摘要写入新目录，已存在同名结果会报错。用 python -Bm phase3.check 独立测试低维公式，phase3.audit 用双重正交化从保存的 14 维系数重新计算几何和方向导数。
