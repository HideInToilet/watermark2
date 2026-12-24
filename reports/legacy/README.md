# 两种水印设计的读回与核验结果

早期实验把草图的全局指纹和局部声明各编码成 32 位。以 v2 为例，64 张原图都完整读回了这 64 位，但只有 55 张通过核验。读回结果说明水印保留了哪些信息，放行还要求图像整体匹配、画面支持读出的声明。

从 v3 开始，全局信息改用连续向量表示，核验时比较相似度。读回只检查局部 32 位。下表各版使用相同的 64 条测试提示。“读对”要求该行所列的全部位都正确，“放行”按核验器实际判定计数。各版的声明选择和校准规则也有变化，无法单独估计载荷格式的影响。各行样本不能相加。

| 版本与原始记录 | 逐位读取的内容 | 原图读对 | JPEG 25 读对 | 原图放行 | JPEG 25 放行 |
|---|---|---:|---:|---:|---:|
| [v1](run_v1_midband_sign/claimbind_summary.json) | 全局 32 位＋局部 32 位 | 64 | 63 | 49 | 47 |
| [v2](run_v2_pilotslot/claimbind_summary.json) | 全局 32 位＋局部 32 位 | 64 | 61 | 55 | 48 |
| [v3](run_v3_hybrid/claimbind_v3_summary.json) | 局部 32 位 | 64 | 62 | 53 | 53 |
| [v4](run_v4_fixedpoint/claimbind_v4_summary.json) | 局部 32 位 | 64 | 64 | 60 | 59 |
| [v5.1](run_v5_1_forensic/claimbind_v5_summary.json) | 局部 32 位 | 64 | 60 | 61 | 56 |

- v1 和 v2 的 `arms.draft15` 对应[草图分支](../../experiments/run_claimbind_sd21.py)，实际步数分别为 15 和 25。读回与放行分别取 `exact_cert` 和 `full_vlm_pass`。
- v3 至 v5.1 的读回与放行分别取 `test64` 中的 `exact_l32` 和 `full_pass`。v4 加入签发前检查，v5.1 优先选择颜色声明并加入模糊检查。
- [v6 扩散编辑记录](run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json)复用 v5.1 的签发图。外部方法使用其中 32 条提示。编辑可能没有改变声明涉及的内容，详见[逐图判读](../../docs/claim_value.md)。

[配对实验](../../docs/paired.md) · [各版报告](https://github.com/HideInToilet/watermark2/tree/6735422de08d294f36a7948beeb62b148087a01e/reports/legacy) · [各版实验脚本](https://github.com/HideInToilet/watermark2/tree/6735422de08d294f36a7948beeb62b148087a01e/experiments) · [全部记录](../README.md) · [项目首页](../../README.md)
