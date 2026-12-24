# 实验记录

每组实验保留各自的分母、判定规则和输入摘要。带有同一来源编号的多次处理属于配对观测。编号只在对应实验内有效。

| 实验 | 逐项记录 | 协议与结果 |
|---|---|---|
| [共用提示的跨方法比较](../docs/paired.md#外部方法的-32-条共用提示) | [32 个来源与基线摘录](paired/shared32.json) · [ClaimBind 逐图判定](paired/decisions.csv) | [编辑通过数](legacy/run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json) · [复算与原始文件核对](../docs/reproduce.md) |
| [GenEval 声明核验](../docs/intent_results.md) | [553 个来源的盲读](intent/base.csv) · [已知声明的视觉检查](intent/grounding.csv) | [签发协议](intent/protocol.json) · [各阶段计数](intent/base.json) · [检测框位置](intent/boxes.json) |
| [物体类别复核](../docs/replay.md) | [类别排序](intent/rank.csv) | [分组结果](intent/rank.json) |
| [压缩后的声明读回](../docs/conditional.md) | [同一批图上的三种读出](conditional22/original.csv) | [读出协议](conditional22/protocol.json) · [配对统计](conditional22/results.json) · [错读复核](conditional22/verified_original.json) |
| [真实照片的视觉评测](../docs/public_checks.md) | [POPE 和 VSR 的 9,374 条记录](public_checks/observations.csv) | [数据与协议](public_checks/protocol.json) · [平衡准确率](public_checks/results.json) |
| [区域生成对照](../docs/region.md) | 200 条提示，仅收录协议 | [生成](region22/protocol.json) · [检测](region22/mask_protocol.json) · [相似度](region22/similarity_protocol.json) |
| [局部编辑与正常处理](../docs/paired.md) | [64 个来源的配对](paired/decisions.csv) · [视觉判读](paired/visual.csv) | [配对结果](paired/counts.json) · [重复核验](paired/replay_results.json) |

## 字段与统计口径

- `i` 是来源编号，`group` 是签发方分组，`task` 是处理条件。`image` 用像素摘要匹配同一张图。关联不同读出时要同时核对来源、条件和图像摘要。
- `exact` 表示盲读后与预期的 32 位声明逐位相同。`full` 表示完整核验通过。`full_exact` 要求两者同时成立。核验器作决定时不知道预期声明。
- `WrongKey` 使用另一签发方的密钥，`Unsigned` 是同提示的未签发图，`Natural` 是真实照片。三类对照各自计数。
- `paired/` 中的 `source` 是早期实验的匿名编号。v6 复用 v5.1 的签发图，外部方法比较又复用了前 32 条提示，不能把各版本样本相加。

[载荷对照与原始汇总](legacy/README.md) · [按记录复算](../docs/reproduce.md) · [项目首页](../README.md)
