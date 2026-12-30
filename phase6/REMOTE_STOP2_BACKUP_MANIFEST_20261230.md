# ECS 停靠点 2 远端备份清单

备份日期：2026-12-30

## 目标实例

- ECS 实例为河源 A10，实例号末四位 ahi9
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
- 系统 CUDA 工具包 12.8，PyTorch 编译 CUDA 12.4，cuDNN 返回值 91901
- GPU：NVIDIA A10
- PyTorch：2.5.1+cu124
- torchvision：0.20.1+cu124
- Linux 6.6.102-5.3.1.alnx4.x86_64，Python 3.11.6，GPU 显存 24564 MiB
- 核心依赖为 numpy 2.4.6、pillow 13.0.0、sympy 1.14.0
- 其他已查版本包括 filelock 3.13.0、Jinja2 3.1.3、MarkupSafe 2.1.3、mpmath 1.3.0、packaging 23.0、pip 23.3.1、setuptools 68.0.0、typing_extensions 4.16.0

## 恢复时的核验步骤

本备份记录运行环境信息，未复制系统镜像。重新登录原镜像时，默认环境导入 torch 会报缺少 libcupti.so.12。原机有符号链接 `/root/cuda_compat/libcupti.so.12`，指向 `/usr/local/cuda-12.8/nsight-systems-2024.6.2/target-linux-x64/libcupti.so.12.8`。在具有相同库路径与兼容链接的原机上已验证下列只读检查。其他镜像应使用其自身匹配的运行库。

```bash
LD_LIBRARY_PATH=/root/cuda_compat:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH python3 -B -c 'import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.backends.cudnn.version(),torch.cuda.is_available())'
# 2.5.1+cu124 0.20.1+cu124 12.4 91901 True
```

部署目录的 10 个有效文件已与本分支提交 `313cd70138d16fa1e01cdc2eaa0948e1bc6c4059` 的 Git 对象逐项核对。在仓库根目录按原始 LF 字节执行 `sha256sum -c phase6/ECS_STOP2_SOURCE.sha256`。请使用完整仓库，其中包含 `phase6/preserve.py` 和受保护文件。原机另一份不完整检出中 runner.py 为零字节，不能作为恢复来源。

原始 CIFAR-10 数据包 `cifar-10-batches-py.zip` 的 SHA-256 为 `24602fb17ef92a1e6bbeeea07560fe859dee9ceee0641cf247dd73fd31a45693`。本地和实例副本一致。

## 检查点与执行状态

- 远端 `/root/stop2_exec` 中没有 `.pt`、`.pth` 或 `.ckpt` 文件。
- 停靠点 2 正式网格尚未在该实例上产生模型检查点。
- 该部署下的 fit 目录仅有一个 0 字节的 JSON 占位文件，不可用于判定任务完成。恢复时以实际归档的非空记录为准，并对照最新主分支的云端增量。不要用备份分支覆盖主分支。
- 历史检查点另见 `phase6/STOP2_ARCHIVE_MANIFEST.csv` 的 22 个 .pt 条目。8 个停靠点 1 快照保存在提交 `43e6e70eedc9ce9e546bfb8fe19ac21bc78c0acd`，可通过 `phase6/restore_states32.py` 按清单校验恢复。余下 14 份来自此前的本地校准，与该实例独立。
- `phase6/preserve.py` 未部署到该远端目录，因此远端 `math_check.py` 不能视为已通过。
- 这次备份不宣称停靠点 2 已完成，也不包含任何盲测种子 `7601–7608` 的结果。

## 数据与安全边界

### 重新汇集第 32 步快照

以下命令仅用于恢复文件与校验，不执行训练。下载时保留原文件名，已有文件先验哈希，遇到不匹配请停止并保留两份。备份分支和本次核对的主分支 `3fff1b57266023cdf682244308582a22aa0bcfa4` 各有相同的 36 条 fit 记录。主分支另有云端结果，恢复时还需核查该分支的 results 目录。不能以本清单的快照数量推断已完成的训练数。

1. 在完整仓库根目录运行 `python -B -m phase6.restore_states32 --all`，由固定 GitHub 提交恢复 8 个快照。
2. 从保存 CIFAR-10 的河源私有 OSS 桶的 `phase6/stop2-20261230/states32/` 前缀下载另外 14 个 .pt 文件，直接放在 `phase6/states32/` 内。14 个文件合计 906085887 字节。
3. 在包含本分支清单的仓库根目录运行 `sha256sum -c phase6/STOP2_STATES32.sha256`，应得到 22 个 OK。校验值来自逐项比对过的源文件和原始归档清单。总大小为 1423849251 字节。保留其他有效增量文件。
4. 这些快照用于第 32 步状态替换，不能恢复其他步数中断的训练进程。

### 范围

- CIFAR-10 压缩包已经在同地域私有 OSS 桶中保存，本清单不重复打包数据集。
- 不备份 SSH 私钥、访问密钥、会话令牌、包缓存或系统临时文件。
- 源码和本清单提交到 `soft-ice-cream/optimizer-dynamics`。精确的 ECS 运行环境以本清单和远端 SHA-256 为准。
