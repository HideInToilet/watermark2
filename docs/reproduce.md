# 复核 ClaimBind 的实验结果

仓库提供匿名逐项记录、固定协议和分析代码。**复算已有结果可以在普通电脑上完成。** 重新生成图片、运行视觉模型需要另外准备实验环境与原始输入。

## 首页实验的复算

使用 Python 3.10 或更高版本，在仓库根目录运行。建议在独立虚拟环境中安装依赖。

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -p "test_claim_comparison.py"
python -B -m experiments.conditional_analysis --summary
python -B -m experiments.claim_pairs
```

`test_claim_comparison.py` 按[共用提示的匿名编号](../reports/paired/shared32.json)选出 32 个来源，复算 ClaimBind 的通过数，核对[局部编辑汇总](../reports/legacy/run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json)和两个对照表。外部方法只有各项计数，测试按交集上下界检查[联合结果](paired.md#外部方法的-32-条共用提示)。

如需逐项核对基线摘录，将环境变量 `WATERMARK3_ROOT` 指向 [watermark3 的指定版本](https://github.com/HideInToilet/watermark3/tree/48c0fb0aa0a2e01df2bcbd419d70307d5d47da9f)根目录，再运行同一条测试命令。它会额外检查两个原始 JSON 的 SHA-256、每项分母和认证通过数。未设置该变量时只跳过外部原文件校验。

`conditional_analysis` 用来源、处理条件和像素摘要匹配 [4,977 条读出记录](../reports/conditional22/original.csv)与[原始判定](../reports/intent/base.csv)，并核对[视觉结果](../reports/intent/grounding.csv)。程序逐个来源求五项条件的交集，再检查同一来源的改写图是否通过。最后两行应分别为 **111 与 120**、**111 与 119**。省略 `--summary` 可查看合并通道的对照、各类提示的计数和配对区间。

`claim_pairs` 从 [64 个来源的逐图判定](../reports/paired/decisions.csv)复算局部核验消融。首页消融表的两行分别对应输出中的 `five.normal` 和 `five.attempts.DiffusionObjectSwap`，两列取 `global_pass` 和 `full`。

## 各项实验的复算命令

下列命令读取仓库内的 CSV 或 JSON，不调用生成模型。结果写到终端。运行测试可同时校验数据完整性、编码边界和文档中的关键数字。

| 实验 | 在根目录运行 | 结果说明 |
|---|---|---|
| 553 条生成意图的各阶段结果 | `python -B -m experiments.intent_analysis` | [区分读出与完整核验](intent_results.md) |
| 压缩后的三种读出 | `python -B -m experiments.conditional_analysis` | [同一来源上的得失](conditional.md) |
| 人工标注的视觉题 | `python -B -m experiments.public_analysis` | [POPE 和 VSR](public_checks.md) |
| 64 个来源的正常保留与编辑拒绝 | `python -B -m experiments.claim_pairs` | [全局与完整核验](paired.md) |
| 编辑完成度和未决项 | `python -B -m experiments.claim_visual` | [判读范围](claim_value.md) |
| 重复读取与类别排序 | `python -B -m experiments.replay_analysis` | [核验差异](replay.md) |

```sh
python -B -m unittest discover -s tests -q
```

只关心早期 64 个来源时，可仅用 Python 标准库运行 `python -B -m unittest discover -s tests -p "test_claim_*.py" -q`。

## 从代码理解核验流程

1. **编码**　[relation32.py](../claimbind/relation32.py) 把结构化物体和关系映射到 32 位。[编码说明](relation32.md)列出词表与容量限制。
2. **签发**　[relation_protocol.py](../experiments/relation_protocol.py) 规定提示顺序、签发分组和阈值。[carrier.py](../claimbind/carrier.py) 的 `HybridClaimCarrier` 把声明和草图全局特征写入载体。
3. **盲读与判断**　[conditional.py](../claimbind/conditional.py) 提供另一种幅值读出。[relation_verify.py](../claimbind/relation_verify.py) 的 `blind` 检查检测结果、校验码、全局匹配和局部内容。预期声明只在评分时使用。

## 在实验机上重新生成

[依赖文件](../requirements.txt)只覆盖离线分析和测试。完整实验还需要 Linux、获授权的单卡环境、PyTorch、Diffusers、Transformers、相应的模型文件和数据。仓库不分发模型权重、原始照片、私有缓存和逐图反演结果。

| 实验 | 输入与执行顺序 |
|---|---|
| 生成意图 | 按[签发配置](relation32.md)准备 GenEval、COCO 和模型。先固定协议，再运行[生成与盲验](../experiments/run_relation_panel.py)，最后按[结果页](intent_results.md)导出读数。 |
| 区域生成 | 复用同一批提示和签发方，按[区域生成方案](region.md)准备 MultiDiffusion 源码、检测器和相似度模型。 |
| 条件幅值读出 | 依赖原实验保留的反演结果。按[读出说明](conditional.md)执行读出、错读定位和额外视觉复核。 |
| 外部视觉题 | 按[数据说明](public_checks.md)获取固定版本的题目和照片，单独运行视觉检查。 |

工作目录和模型路径由实验机环境提供。部分归档脚本会校验实验机的 `CARD=7` 标记和单卡 UUID，运行前请核对实际设备授权。签发脚本的输入、权重和输出路径需通过命令行明确指定，可用 `python -B -m experiments.run_claimbind_v5 --help` 查看参数。早期 v3、v4 的独立入口见[版本归档](https://github.com/HideInToilet/watermark2/tree/6735422de08d294f36a7948beeb62b148087a01e/experiments)。

### 版本与旧缓存

离线复算直接使用当前仓库。重新签发时，请在独立工作目录生成新协议，保留原协议和存档。

读取旧缓存时，脚本须与 [GenEval 签发协议](../reports/intent/protocol.json) 的 `scripts` 字段逐项匹配。提交 `6b884d0182431d336d467b4e31e5ef10bf3e6d76` 的 10 个脚本均符合记录的 SHA-256 摘要。当前的 [run_claimbind_sd21.py](../experiments/run_claimbind_sd21.py) 和 [run_claimbind_v5.py](../experiments/run_claimbind_v5.py) 通过参数接收实验路径，文件摘要与该协议不同。

[项目首页](../README.md) · [实验记录索引](../reports/README.md)
