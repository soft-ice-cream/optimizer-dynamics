# 从三个私有仓库恢复研究项目

在本目录运行 [restore.py](restore.py)。它从 [第 1 卷](https://github.com/soft-ice-cream/optimizer-dynamics/releases/tag/research-snapshot-20261221)、[第 2 卷](https://github.com/soft-ice-cream/optimizer-dynamics-archive-2/releases/tag/research-snapshot-20261221) 和 [第 3 卷](https://github.com/soft-ice-cream/optimizer-dynamics-archive-3/releases/tag/research-snapshot-20261221) 读取已合并的归档。每个文件的仓库、字节数与 SHA-256 见 [volumes.json](volumes.json)。只需要浏览文件时，可直接查看 [源码与文档](files/)。

## 自动下载

使用 Python 3.11 或更新版本，并用有权访问三个库的账号登录 GitHub CLI。示例在当前目录的同级位置建立两个新目录。需要约 17 GB 空间，建议预留 20 GB。

```powershell
python -B restore.py ../restored-research --packages ../downloaded-packages
```

如果只需离线恢复，先下载第 1 卷的 [FILES.csv](https://github.com/soft-ice-cream/optimizer-dynamics/releases/download/research-snapshot-20261221/FILES.csv)，然后按 volumes.json 把三个库的 57 个完整 ZIP 放在同一下载目录。运行上述命令并在末尾加上 `--offline`。

## 校验与范围

恢复脚本先核对下载包，接着按索引逐个读取原件。已存在且哈希匹配的文件会被跳过，遇到内容冲突会停止。中断后可重复运行，文件完整时会报告 33,023 项校验通过。原始 ZIP 也作为独立文件保留。历史快照中两个外部路径的用户输入文件放在 inputs，恢复时不会回写到操作系统的下载目录或应用目录。

工作缓存及外部数据需要按各实验自己的说明准备。新分仓使用统一的正式 Release 标签 research-snapshot-20261221。旧的传输分卷仍保留，下载时以正式归档为准。
