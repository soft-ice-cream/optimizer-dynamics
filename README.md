# Optimizer dynamics

[研究评估与数据解读](六起点确认复核与研究路线重构评估.md) · [复算工作流](.github/workflows/reproduce.yml) · [新起点 CPU 实验](.github/workflows/probe.yml)

本仓库集中保存神经网络训练动力学的两组研究。旧实验检查随机重排与参数平均，新实验检验 AdamW 预热、动量和损失尖峰。实验没有建立新优化器或 SOTA 结论。

## 不重训即可复算

在仓库根目录用 Python 3.12 和 NumPy 2.2.6 执行下列命令。Actions 会自动执行这些 CPU 计算并检查结果。首轮和补充日程汇总见 [summary.csv](summary.csv)，准确率列为比例，差异列以百分点计。

```sh
python -m unittest discover -s tests -v
python finite_window.py
python resoss_drift/confirm_theory.py
python audit.py
python analyze.py
python schedule_report.py
python check_tables.py
python pulse_report.py
python compare_devices.py
```

* [screen.jsonl](screen.jsonl) 是 [原始 2×2 筛查](PROTOCOL.md) 的 12 条短轨迹。[schedules.jsonl](schedules.jsonl) 是 [三种补充日程](SCHEDULES.md) 的 9 条轨迹。warm 字段 0 为无预热、1 为 225 步预热、2 为等总和恒定学习率、3 为交换两个区段、4 为 32 步预热。每轮验证交叉熵与精度保存在 val。
* trace 采用小端 float32、zlib 和 Base64。每行 7 列，依次为更新前的训练交叉熵、图块投影层的梯度范数、与上一步预条件动量的余弦及该方向均方根，最后三列为分类头的同样指标。第一步的历史量记为零。读取方式见 [analyze.py](analyze.py)。
* [six.json](six.json) 由 [export.py](resoss_drift/export.py) 提取旧实验的路径级汇总。[audit.py](audit.py) 复核三段曲率、事后读出选择空间及已有汇总表之间的一致性。仓库包含训练/验证索引和原实验的小型结果，省略图像、检查点与逐样本预测。复核原始网络输出需重训。
* [首步验证](PROBE.md) 由单独的 GitHub Actions 工作流执行。运行器临时下载 CIFAR-10，只使用训练划分。工作流以新的六个初始化在标准 CPU 上实际前向与反向计算，并导出小型 JSON 汇总。

* [首步结果](probe.json) 依次为六个种子、两档学习率、四项指标，分别是损失变化、一阶项、余项和中心化输出位移。用 [kl.py](kl.py) 在同六个种子上另算实际变化、一阶项、KL 和网络非线性项，详见 [curvature.json](curvature.json)。CPU 与 GPU 分开报告。
* [2×2 启动干预](PULSE.md) 在 4101–4103 三个新种子上额外运行 12 条训练轨迹。[pulse.json](pulse.json) 中每条轨迹保存步数、验证交叉熵、准确率、与同种子基线间的中心化 logits 位移均方根。[分析程序](pulse_report.py) 在每个种子内计算差异。

## 重训

GPU 训练使用 PyTorch 2.9.0.dev20250909+cu128、兼容的 torchvision 和 RTX 5060 Laptop。用环境变量 CIFAR_HOME 指向 cifar-10-batches-py 的父目录。运行以下命令会输出带进度行的 JSONL，分析脚本自动跳过井号开头的行。推荐先使用不同的输出文件名以保留归档。

```sh
python -B -u train.py > new_screen.jsonl
python -B -u follow.py > new_schedules.jsonl
python -B analyze.py new_screen.jsonl
python -B -u pulse.py > new_pulse.jsonl
python -B -c "import json; print(json.dumps([json.loads(s) for s in open('new_pulse.jsonl')]))" > new_pulse.json
python -B kl.py > new_curvature.json
python -B -c "from schedule_report import summary; summary('new_screen.jsonl','new_schedules.jsonl','new_summary.csv')"
```

图形处理器上没有强制逐位确定性。旧实验从头复现见[六起点说明](resoss_drift/confirm_reproduce.md)，请在独立工作副本中保留划分索引并为训练结果预留空目录。运行 [ggn.py](resoss_drift/ggn.py) 前需先恢复六个 root.pt。首步验证使用 CPU 版 PyTorch 2.8.0 与 torchvision 0.23.0，详见工作流。
