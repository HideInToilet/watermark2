# 早期实验归档

下表按方法演进排列。相邻版本多次使用相同的 64 条测试提示。部分版本更换了声明选择规则、处理条件或校准方式，比较时应先核对各自的协议。

| 版本 | 主要变化 | 可读报告 | 机器可读汇总 |
|---|---|---|---|
| v1 | 中频符号载体，比较按提示选择和先生成草图再选择声明 | [报告](run_v1_midband_sign/claimbind_report.md) | [JSON](run_v1_midband_sign/claimbind_summary.json) |
| v2 | 固定导频，改用幅值写入 | [报告](run_v2_pilotslot/claimbind_report.md) | [JSON](run_v2_pilotslot/claimbind_summary.json) |
| v3 | 同时携带局部声明和连续全局特征 | [报告](run_v3_hybrid/claimbind_v3_report.md) | [JSON](run_v3_hybrid/claimbind_v3_summary.json) |
| v4 | 检查签发图与草图声明是否一致 | [报告](run_v4_fixedpoint/claimbind_v4_report.md) | [JSON](run_v4_fixedpoint/claimbind_v4_summary.json) |
| v5.1 | 优先选取颜色声明，加入模糊条件下的签发检查 | [报告](run_v5_1_forensic/claimbind_v5_report.md) | [JSON](run_v5_1_forensic/claimbind_v5_summary.json) |
| v6 | 复用 v5.1 的图像，加入扩散编辑及 32 条共用提示的外部对照 | [报告](run_v6_diffusion_sota/claimbind_v6_diffusion_sota_report.md) | [JSON](run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json) |

归档中的 `pass` 表示核验器放行，`caught_rate` 是对应的拒绝比例。一次编辑尝试可能没有改变声明涉及的内容。判断拒绝是否正确，还需要查看[逐图判读及其局限](../../docs/claim_value.md)。

[64 个来源的配对结果](../../docs/paired.md) · [全部记录](../README.md)
