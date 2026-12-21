# ResOSS 2.0 单对复模态原型

[先读实验报告](实验报告.md) · [第一轮验收标准](protocol.md)

## 直接运行

进入本目录后执行以下命令。需要 Python 与 PyTorch。示例使用已训练权重，在 CPU 运行，不会下载数据。脚本会同时检查终点后的填充值是否影响预测。

~~~powershell
python demo.py
~~~

本工作区中已验证的解释器为 `C:\Users\Laplace\.conda\envs\laplace01\python.exe`，PyTorch 2.9.0.dev20250909+cu128。可直接使用以下命令。

~~~powershell
& "C:\Users\Laplace\.conda\envs\laplace01\python.exe" .\demo.py
~~~

## 推理接口

~~~python
import json
import torch
from resoss import load_model, predict
from sweep import adaptive_predict
from signals import sample

# 演示用含噪实波形，x 为 [批量, 512 + 最大遮挡长度]。
x, gaps, target, _, _ = sample(16, 812, 'cpu', direction=2, drift=.005)
model = load_model('models/model_2_161.pt')
pred, gate = predict(model, x, gaps, n=512)
with open('results/threshold.json', encoding='utf8') as fp:
    threshold = json.load(fp)['threshold']
adjusted, weights = adaptive_predict(model, x, gaps, n=512, threshold=threshold)
print((pred - target).abs().square().mean().item())
print((adjusted - target).abs().square().mean().item())
~~~

- 文件名中 2 为二倍频缺失，1 为基频缺失。最后一个数字是种子。161 是首个预定种子，示例没有挑选表现最好的权重。主报告为五个模型各自误差的均值，没有做预测集成。
- 前 n 点两带均可见，随后 gaps[i] 点仅有未缺失带和噪声。gaps 是每条记录的正整数向量。x 使用 float32，张量、权重位于同一设备。输出是遮挡末端的复相量估计及门值，未强制投影到单位圆上。它并不直接输出整条去噪波形。
- 原型按单位幅值、近似倍频、0 dB 和 512 点历史训练。输入应满足相同量纲。载波搜索范围约 0.029 至 0.122 周/点。前缀长度应为 16 的倍数，验证长度为 128、512 和 1024，遮挡长度为 16、64、128。额外漂移阈值只在 512 点历史、0 dB 下校准。
- `model_*.pt` 为首轮导出的轻量推理文件，`all_*.pt` 保存首轮全部预测器、校准及基线门控，`weighted_*.pt` 是追加代价实验的风险门推理文件。完整去噪任务使用单独的脚本直接重训。

## 从头复现

以下命令会更新同名模型或结果。如需保留原始结果，请先复制目录。前八项使用 PyTorch，自动选择可用 CUDA 设备。GPU 与 CPU 的随机流不同。不同版本、硬件或线程调度可能带来数值差异。模型训练不依赖外部数据。图表脚本仅使用 Matplotlib 与中文字体，可用单独的 Python 环境。

~~~powershell
python fit.py
python evaluate.py
python weighted.py
python denoise.py
python sweep.py
python sweep.py --conservative
python verify.py
python timing.py
python plots.py
~~~

- 先试跑可执行 `python fit.py --smoke`，输出到单独的 smoke 目录，不改正式结果。
- `signals.py` 定义信号、可见性、切换与不可见失锁对照。`resoss.py` 实现双频复极点、历史状态、候选特征、门网络和推理函数。
- `fit.py` 在测试前保存每种子模型和验证选择。`evaluate.py` 使用冻结模型计算主结果、不同历史与噪声下的结果、可见切换和风险曲线。frontier.csv 中 h=0 表示汇总所有缺失长度。
- `weighted.py` 生成探索性代价训练结果，表中 fresh 是确认用新样本，v1 后缀为主版本在同批新样本重测。unlock4 中两半都是提前四周期失锁的压力记录，不解读为全程锁相或全程独立。
- `denoise.py` 独立重训全波形去噪对照。`sweep.py` 实现附加的线性漂移搜索，--conservative 切换至用独立稳频数据校准的阈值和新测试记录。直接调用 adaptive_predict 时应明确传入已校准阈值。
- `verify.py` 校验档案推理、与逐点递推的误差、未来样点扰动、主版本耗时。`timing.py` 另测漂移搜索成本，计时需要 CUDA。`plots.py` 根据 CSV 生成四张图。
