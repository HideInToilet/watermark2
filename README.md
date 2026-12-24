# ClaimBind · 基于水印的生成图像语义核验

ClaimBind 在 SD 2.1 生成的图像中嵌入全局特征和一条 32 位局部声明。全局特征用于匹配整张图，局部声明记录物体、属性或相对位置。

以「自行车在汽车左边」为例，核验器用签发方密钥从待检图像中读出两个物体的类别和相对方向，再定位自行车和汽车，比较两个检测框的位置。核验过程无需原图或提示词，原始声明仅用于事后评分。

[声明编码](docs/relation32.md) · [水印载体](claimbind/carrier.py) · [核验实现](claimbind/relation_verify.py) · [实验记录](reports/README.md)

## 与其他水印方法的比较

各方法用同一组 32 条提示和 SD 2.1 分别生成签发图。按首次核验结果，要求原图、JPEG 25、模糊和缩放四项都通过时，**ClaimBind、50% 掩码的 SemBind 和 SEAL 均为 28/32**。

### 正常处理

每格为 32 个来源中的认证通过数。各方法沿用各自的判定阈值，未统一误报率。最后一列按来源取交集，区间表示现有汇总计数允许的范围。

| 方法 | 原图 | JPEG 25 | 高斯模糊 | 缩放至 75% | 四项全过 |
|---|---:|---:|---:|---:|---:|
| ClaimBind v5.1 | 30 | 29 | 30 | 30 | 28 |
| SemBind GS++（50% 掩码） | 32 | 28 | 32 | 32 | 28 |
| SemBind GS++（100% 掩码） | 28 | 21 | 26 | 27 | 6–21 |
| SEAL | 32 | 28 | 32 | 32 | 28 |
| Tripwire-WM（单编码器复现） | 29 | 28 | 28 | 28 | 17–28 |

ClaimBind 首次通过 JPEG 25 的 29 张图中，有一张对应的原图未通过。[重复核验](docs/replay.md)时，来源 `S50` 的 JPEG 25 从拒绝变为通过，四项全过的来源也从 28 个变为 29 个。相差一张的结果不足以确定方法排名。

JPEG 25 用于测试强压缩后的水印保留。[Tree-Ring](https://github.com/YuxinWenRick/tree-ring-watermark/blob/3015283d9cf82e90b628f02ad2121bd37408ca9a/scripts/tree_ring.sh#L4)、[Gaussian Shading](https://github.com/bsmhmmlf/Gaussian-Shading/blob/09c678fadc7545acf7be12647ddf2a5e66f6a9dc/scripts/run.sh#L7) 和 [SEAL](https://github.com/Kasraarabi/SEAL/blob/4efde3dd0dd3e62a5ccd4b3756a0785cd0d714ab/image_transformations.py#L72) 的公开脚本都使用这一质量参数。[SemBind 论文](https://arxiv.org/html/2601.20310v1)表 5、6 用 JPEG 70。这里列出的通过数全部来自本组实验。

### 局部编辑

下表统计编辑后仍通过认证的图像数，每项 32 张。三种方法共用提示词，但实际编辑的物体、掩码和随机种子可能不同。

| 方法 | 前景改色 | 扩散改色 | 扩散换物 | 移除物体 |
|---|---:|---:|---:|---:|
| ClaimBind v5.1 | 2 | 21 | 10 | 3 |
| SemBind GS++（100% 掩码） | 26 | 25 | 7 | 7 |
| SEAL | 30 | 31 | 19 | 15 |

ClaimBind 在前景改色后仍通过的图最少，扩散换物后则比全掩码 SemBind 多通过 3 张。ClaimBind 优先编辑已写入声明的物体，两个对照从提示词中选择目标。缺少三方一致的编辑成功标注，无法把通过数换算成漏检率。半掩码 SemBind 和 Tripwire-WM 没有参加这组局部编辑实验。

[对照依据、配置与计数范围](docs/paired.md#外部方法的-32-条共用提示) · [共用样本与基线记录](reports/paired/shared32.json) · [局部编辑汇总](reports/legacy/run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json)

## 水印设计

[早期实验](reports/legacy/README.md)将草图的全局指纹和局部声明各编码为 32 位，读回时核对全部 64 位。从 v3 开始，全局特征改用连续向量表示，按相似度核验。此后的读回准确率只统计局部声明的 32 位是否全部正确。

## ClaimBind 内部实验

### GenEval 上的声明读回与完整核验

[GenEval 实验](docs/intent_results.md)根据每条提示确定局部声明并签发一张图。这里使用连续全局特征和 32 位关系编码，样本与前面的 32 条共用提示分开统计。553 张原图的声明均正确读回，**218 张通过完整核验**。通过全局匹配的 489 张图中，只有 249 张也通过了物体和属性检查。

在指定两个物体相对位置的 100 条提示中，只有 4 张原图通过完整核验。生成模型可能画错位置，核验器也可能认错物体。现有计数无法区分这两种情况。

### 两种读出方法的配对结果

两种读出方法使用相同的签发图像和视觉核验规则。每行统计 553 个来源。五种正常条件包括原图、JPEG 质量 90 和 25、高斯模糊、缩放至 75%。

| 评价条件 | 原读出 | 条件幅值读出 |
|---|---:|---:|
| 原图读回正确 | 553 | 553 |
| 原图读回正确且完整通过 | 218 | 218 |
| JPEG 质量 25 时读回正确 | 368 | 391 |
| 五种正常条件下均读回正确且完整通过 | 111 | 120 |
| 再要求同一来源的提示词改写图未通过 | 111 | 119 |

JPEG 质量为 25 时，[分通道的条件幅值读出](docs/conditional.md)纠正了 31 张图的读出错误，另有 8 张从正确变为错误，净增 23 张。该方法的设计参考了原读出在这批图上的表现，结果仍需用独立样本验证。

### 全局匹配与局部核验的消融

[配对实验](docs/paired.md)使用 64 张签发图，局部声明取自生成时的草图。前 32 条提示也用于上方的跨方法比较。下表固定签发图和编辑图，只改变核验规则。

| 判定条件 | 只查全局相似度 | 完整核验 |
|---|---:|---:|
| 五种正常版本全部通过 | 63/64 | 54/64 |
| 五种正常版本全部通过，且换物图被拒绝 | 7/64 | 35/64 |

采用完整核验后，同时保留正常图并拒绝换物图的来源净增 28 个。原先五种正常版本都能通过的 63 个来源中，有 9 个至少被拒绝了一次。换物操作可能只改动声明未涉及的物体，因此还需[逐图判读](docs/claim_value.md)才能判断拒绝是否合理。

[重复核验](docs/replay.md) · [POPE 与 VSR 视觉评测](docs/public_checks.md) · [区域生成对照方案](docs/region.md)

## 离线复算

使用 Python 3.10 或更高版本，在仓库根目录运行。复算读取匿名实验记录，无需 GPU、原图或模型权重。

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -p "test_claim_comparison.py"
python -B -m experiments.conditional_analysis --summary
python -B -m experiments.claim_pairs
```

[复算与远端实验指南](docs/reproduce.md) · [核心代码](claimbind/) · [测试](tests/)
