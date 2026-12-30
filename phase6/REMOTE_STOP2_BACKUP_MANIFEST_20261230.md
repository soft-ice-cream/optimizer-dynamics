# ECS 停靠点 2 远端备份清单

备份日期：2026-12-30

## 目标实例

- ECS 实例：`i-f8z2wua1kphb23uhahi9`
- 区域：华南 2（河源）
- 远端工作目录：`/root/stop2_exec`
- 备份用途：释放实例前保留停靠点 2 的可复查代码、环境和执行状态

## 远端目录核验

远端目录约 116 KiB，已核对的文件为：

- `phase5/verify.py`
- `phase6/math_check.py`
- `phase6/PLAN_v3.md`
- `phase6/runner.py`
- `phase6/scoring.py`
- `phase6/stop2_report.py`
- `phase6/stop2_runner.py`
- `phase6/stop2_state_replace.py`
- `phase6/verify.py`
- `train.py`

`phase6/runner.py` 的 SHA-256 为
`cd6c91c859c0c4675256a48361e5c287315ee369b75608aa6bad55ad99281788`。

## 环境摘要

- OS 镜像：Alibaba Cloud Linux 4 64-bit with NVIDIA GPU Driver
- NVIDIA Driver：580.126.09
- CUDA：12.8
- GPU：NVIDIA A10
- PyTorch：2.5.1+cu124
- torchvision：0.20.1+cu124
- NumPy、Pillow、SymPy 已安装并可导入

## 检查点与执行状态

- 远端 `/root/stop2_exec` 中没有 `.pt`、`.pth` 或 `.ckpt` 文件。
- 停靠点 2 正式网格尚未在该实例上产生模型检查点。
- `phase6/preserve.py` 未部署到该远端目录，因此远端 `math_check.py` 不能视为已通过。
- 这次备份不宣称停靠点 2 已完成，也不包含任何盲测种子 `7601–7608` 的结果。

## 数据与安全边界

- CIFAR-10 压缩包已经在同地域私有 OSS 桶中保存，本清单不重复打包数据集。
- 不备份 SSH 私钥、访问密钥、会话令牌、包缓存或系统临时文件。
- 源码和本清单提交到 `soft-ice-cream/optimizer-dynamics`。精确的 ECS 运行环境以本清单和远端 SHA-256 为准。
