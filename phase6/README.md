# ViT 训练随机动力学 · 第六阶段

**当前停在 v3 停靠点 1。** [16 条校准轨迹核验报告](results/clean16_check/REPORT.md)及[逐种子里程碑](results/clean16_check/milestones.csv)给出了两档基础学习率下的验证表现。没有进行盲测、阈值选优或中途冲击实验。

- [现行规格](PLAN_v3.md) · [训练路径](runner.py) · [六项自测](math_check.py) · [自测记录](results/clean16_check/tests.json)
- [正式记录](records/fit) · [SHA-256 清单](results/clean16_check/manifest.csv) · [控制增益](results/clean16_check/control.csv) · [状态分布](results/clean16_check/state_distributions.csv)
- [旧探索复核](results/first12/REPORT.md)及[隔离区](exploratory_first12)仅供理解纠偏背景。旧版 PLAN.md、fit.py、verify.py 和 analyze_first12.py 不用于 v3 校准。

## 按需恢复

[同仓库公开检查点](https://github.com/soft-ice-cream/optimizer-dynamics/tree/43e6e70eedc9ce9e546bfb8fe19ac21bc78c0acd/phase6/states32)包括 Cold 与 Warm225 在第 32 步的参数、两矩、队列和生成器状态，约 494 MiB。默认分支不展开这些文件。只看结果时可使用单分支浅克隆。

从仓库根目录运行以下命令。第一行列出可选文件，第二行仅恢复示例中的单个文件，第三行用于需要完整复核的情况。下载使用固定提交和清单中的 SHA-256，已有同名文件不匹配时会停止。脚本不运行训练。

~~~sh
python -B -m phase6.restore_states32
python -B -m phase6.restore_states32 v3_7501_Cold-AdamW_0.001.pt
python -B -m phase6.restore_states32 --all
~~~

本仓库不分发 CIFAR-10 训练图像。训练时的本机工作区目录与仓库目录略有不同，例如本机的历史工作流副本在各阶段目录，远端位于 .github/workflows。原始记录中的源码指纹及 protected.json 仍指向当时的工作区，以保留出处。公开版规格书隐去机器路径。普通 Git 克隆不宜直接作为原始工作区的逐文件一致性校验对象。
