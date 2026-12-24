# 物体、属性与相对位置的 32 位编码

以「自行车在汽车左边」为例，程序记录两个物体的类别及相对方向。核验时先读回这条结构化声明，再在画面中定位两个物体。即使读出的每一位都正确，仍可能找不到其中一件物体。

[编码器](../claimbind/relation32.py)保留 32 位局部载荷和原有 CRC 机制。字典是 80 个 GenEval 物体名与 `table` 的并集，共 81 类。编码器接收明确的结构化声明。它不从自由文本猜测所有实体，也没有为任意新名词分配编号。旧格式和新格式由部署端分别选择，使用分开的实验密钥域。

## 容量与方向

每类有 250 个原子状态。

| 状态 | 数量 |
|---|---:|
| 无位置的存在声明 | 1 |
| 3 种大小与 16 个网格位置 | 48 |
| 11 种颜色与 16 个网格位置或全图 | 187 |
| 全图计数 2 到 15 | 14 |

令 $M=81\times250=20\,250$。单项占用 $1$ 至 $M$，零保留给无效读出。两个不同原子的序号为 $0\le i<j<M$ 时，无序对的序号为 $j(j-1)/2+i$。每个无序对分配五个状态，分别表示无方向、左、右、上、下。按原子排序交换端点时须同步反转方向。所以“电脑在牛左边”和“牛在电脑右边”得到同一条声明。带方向的声明要求两个不同物体类别，且端点均非全图计数。解码时拒绝这些保留组合。

$$
1+M+5\binom M2=1\,025\,125\,876 < 2^{30}.
$$

对固定的 $j$，无序对占用从 $j(j-1)/2$ 到 $j(j+1)/2-1$ 的连续区间。这些区间首尾相接。解码时用整数平方根确定所在区间，再减去左端点即可恢复 $i$。30 位索引分成两个 15 位字，各附一个偶校验位。与原始局部载荷大小相同，可在同一载体中评估。奇偶校验只用于发现传输错误。

## 评测边界

[GenEval 元数据](https://github.com/djghosh13/geneval/blob/af4902f24d3ca90ebbb446dd9891a59e0f82725f/prompts/evaluation_metadata.jsonl)提供目标物体和关系。553 条提示对应 552 种不同声明。其中 100 条含方向，原始 30 类词表按类别名精确匹配只能同时覆盖其中 13 条的两个端点。新格式对 553 条元数据全部往返一致。单物体存在按“至少有一个”处理，计数任务同时检查数量上限。由发布者提供结构化输入，无需在盲验时传入原提示词。

[核验实现](../claimbind/relation_verify.py)在查询图上检查已读出的物体，按 [GenEval 的几何规则](https://github.com/djghosh13/geneval/blob/af4902f24d3ca90ebbb446dd9891a59e0f82725f/evaluation/evaluate_images.py#L128-L145)核对两框方向。定位和属性使用 ClaimBind 的 Grounding DINO、CLIP、BLIP-2 组合。数量要求检测和视觉问答同时支持精确值。它是一套声明核验器，不能当作 GenEval 官方生成质量评分。图片自动核验通过也不保证画面真实支持声明。

[固定协议](../reports/intent/protocol.json)规定一次草图、一次签发，全部 553 条都计入分母。语义来自生成意图，全局向量来自草图。原图、JPEG 90、JPEG 25、模糊和缩放分别测读回与完整核验。SD 2.1 Reprompt 使用签发图的空提示反演与面板内另一条提示。自然图、同提示词未签发图和错密钥分别统计。未匹配的声明、检测失败和 CRC 失败均计入分母。全局阈值 0.4618 从旧面板继承，不在新数据上重选。

## 测试与远端签发

安装[测试依赖](../requirements.txt)后，可在仓库根目录做离线测试。测试覆盖全部单项、每个无序对区间的首尾、随机双项组合、方向反转、校验和无效状态。

```sh
python -B -m unittest discover -s tests -p 'test_relation32.py'
```

在远端 Linux 实验机上重新生成时将 `RELATION_WORK` 指向独立工作目录，`GENEVAL_INPUT` 指向上述固定版本的 JSONL，`RELATION_PHOTOS` 指向 COCO 2017 test 的 JPEG 目录。使用已获授权的单卡 UUID 设置 `CUDA_VISIBLE_DEVICES`，设置 `PILOTBIND_REMOTE=1`、`HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`。本地模型路径由远端的 `PILOTBIND_SD21`、`PILOTBIND_SSCD`、`GDINO`、`CLIP`、`BLIP` 提供。程序按批次保存中间结果，协议漂移时停止。模型、私有图像和中间特征保留在实验主机上。

在独立工作目录中生成新协议时，从仓库根目录执行以下两步。读取旧缓存前，请先[核对脚本版本](reproduce.md#版本与旧缓存)。

```sh
python -B -m experiments.run_relation_panel --seal
python -B -m experiments.run_relation_panel
```

[返回项目首页](../README.md) · [复算指南](reproduce.md) · [实验记录](../reports/README.md)
