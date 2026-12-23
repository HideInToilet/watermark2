# ClaimBind 的载荷与核验结果

每行使用 64 条测试提示。左侧两列统计水印中的全部有效位是否读对，右侧两列统计核验器是否放行。格式、声明选择和校准规则随版本改变，这些重复使用的提示不能合并为独立样本，也不能据此单独估计载荷格式的效果。

| 版本与原始记录 | 逐位读取的内容 | 原图读对 | JPEG 25 读对 | 原图放行 | JPEG 25 放行 |
|---|---|---:|---:|---:|---:|
| [v1](run_v1_midband_sign/claimbind_summary.json) | 全局 32 位＋局部 32 位 | 64 | 63 | 49 | 47 |
| [v2](run_v2_pilotslot/claimbind_summary.json) | 全局 32 位＋局部 32 位 | 64 | 61 | 55 | 48 |
| [v3](run_v3_hybrid/claimbind_v3_summary.json) | 局部 32 位 | 64 | 62 | 53 | 53 |
| [v4](run_v4_fixedpoint/claimbind_v4_summary.json) | 局部 32 位 | 64 | 64 | 60 | 59 |
| [v5.1](run_v5_1_forensic/claimbind_v5_summary.json) | 局部 32 位 | 64 | 60 | 61 | 56 |

- v1 和 v2 使用草图选择声明。两份记录中的 `arms.draft15` 对应草图分支，实际步数分别为 15 和 25。读回与放行分别取 `exact_cert` 和 `full_vlm_pass`。
- v3 起全局信息以连续特征表示，核验时比较相似度。表中读回与放行分别取 `exact_l32` 和 `full_pass`。v4 加入签发前检查，v5.1 优先选择颜色声明并加入模糊检查。
- [v6 扩散编辑记录](run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json)复用 v5.1 的签发图。外部方法使用其中 32 条提示。编辑可能没有改变声明涉及的内容，详见[逐图判读](../../docs/claim_value.md)。

[配对实验](../../docs/paired.md) · [各版报告](https://github.com/HideInToilet/watermark2/tree/6735422de08d294f36a7948beeb62b148087a01e/reports/legacy) · [各版实验脚本](https://github.com/HideInToilet/watermark2/tree/6735422de08d294f36a7948beeb62b148087a01e/experiments) · [全部记录](../README.md)
