# 第五阶段　一次随机训练批次会留下怎样的记忆

**这是运行中的复算快照。** 两种优化器为预热 AdamW 和 RAdam。主实验按完整的独立面板选设备，汇总数据还在返回，暂不据此判断盲测通过。各组计数见 [selection.json](selection.json)。各平台相同起点不能相加。

1. [事前方案](PLAN.md)与[有限时记忆的推导](THEORY.md)把给定后续训练时的敏感性与提前不知道后续时能保留的影响分开。
2. [新起点预报](PREDICT.md)比较即时输出与自由演化，[独立统计](STATS.md)用不同训练后续、不同读出估计风险。
3. [函数响应](FUNCTION.md)适用于同一输入。[状态干预](STATE.md)让两个网络权重相同，交换训练历史。[逐时诊断](DENSE.md)进一步排除对所有图片共同的类别平移。[递推检验](RECURRENCE.md)只从两个时刻向后滚动，另看[已知日程加单一刚度](MECHANICAL.md)和[两次观测的方向限制](GEOMETRY.md)。
4. [复算方法](REPRODUCE.md) · [相关工作与区别](RELATED.md) · [盲测任务](https://github.com/soft-ice-cream/optimizer-dynamics/actions/runs/51907052331)

所有新增分析均保留探索性质。实验仅覆盖启动期和短期影响。
