# 随机动力学与神经网络研究归档

[代码、文档与图表](files/) · [逐文件索引](https://github.com/soft-ice-cream/optimizer-dynamics/releases/download/chat-archive-20261221/FILES.csv.gz) · [包校验值](https://github.com/soft-ice-cream/optimizer-dynamics/releases/download/chat-archive-20261221/SHA256SUMS.txt)

历史快照独立保留原文件字节。仓库根目录继续存放 ViT 启动试验及六起点复现代码。两处同名文件可能有路径默认值或换行差异。

## 阅读入口

- [最初讨论](files/随机动力学与神经网络_讨论总结.md)与[研究方案](files/inputs/resoss.md)
- [早期研究记录](files/研究主线与长期记录.md)与[旧归档说明](files/研究归档说明.md)
- [训练动力学记录](files/神经网络训练的随机动力学_研究记录.md)、[六起点评估](files/六起点确认复核与研究路线重构评估.md)与[ViT 评估](files/ViT启动动力学结果分析与下一步评估.md)

## 文件范围与恢复

清单共 33,023 个路径。包括 9,246 个文本、图片和表格，23,756 个模型及实验输出，以及 21 个原始归档。保留旧 ZIP 时也保留了包内原有的元信息与研究衍生特征。独立的 EMA 文献整理、外部原始数据、下载和工作缓存、字节码及本机环境均不在本次迁移的散文件清单内。

逐文件索引中 path 是恢复用的相对路径，sha256 和 bytes 是原件校验值与字节数。release_asset 指向完整压缩包，member 指向包内的同字节文件。member 为空时直接将完整包保存为 path。多份历史归档可能有同名的不同版本，恢复时按索引选择对应条目，不要无差别解压覆盖。GitHub 自动生成的 Source code 压缩包只包含仓库树。

[传输区](https://github.com/soft-ice-cream/optimizer-dynamics/releases/tag/chat-archive-20261221)按 8 MiB 分卷，末卷可短于此长度。整包只有在 SHA256SUMS.txt 的值匹配后才可用于恢复。文件名以 .retry 结尾的分卷是同一序号传输失败后的替换件。确认完整版前请保留原件。
