# 第六阶段 v3

当前只开放[规格书](PLAN_v3.md)中的停靠点 1。以 [progress.json](results/clean16_check/progress.json) 的已完成数和 [核验报告](results/clean16_check/REPORT.md) 为准。先前版本的试跑计时与脚本已单独归档。

- 正式入口为 python -B -m phase6.runner --clean16，必须先通过 python -B -m phase6.math_check --test。启动时检查源文件哈希，遇到现有完整记录直接跳过。每 5 轮保留一个恢复点，单条完成即释放该临时恢复点。
- 离线核验使用 python -B -m phase6.report_clean16。带 --partial-check 只检查已完成记录，不生成最终报告。
- 旧探索数据保存在 exploratory_first12，历史代码保存在其 legacy 子目录。analyze_first12.py 按要求保留原状，该旧脚本引用的是迁移前目录，请勿在当前正式数据目录上运行。
- 本阶段未授权后续校准网格、冻结、状态替换、冲击或盲测。
