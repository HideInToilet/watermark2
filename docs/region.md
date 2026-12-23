# 区域生成对照方案

本页说明如何在同一组提示上对比整句生成和分区生成。[记录目录](../reports/region22/)收录了三份实验协议。首页的 553 条结果来自整句生成，未合并这里的配对样本。

[前一组实验](intent_results.md)在 100 条方向声明上全部读回原图载荷，只有 4 张完整通过。为区分生成和核验两个环节，对全部 100 条方向提示和 100 条双物体颜色提示做配对实验。

## 保持签发与读出一致

同一条提示使用相同的结构化声明、签发方、初始草图噪声和未签发对照噪声。分别使用 SD 2.1 的整句生成、[MultiDiffusion](https://arxiv.org/abs/2302.08113) 的区域生成。每个生成器各从自己的草图抽取全局向量，再签发一次。生成均采用 SD 2.1 base、512 像素、50 步、引导系数 7.5。方向来自输入元数据，第二件物体相对第一件的位置决定放置顺序。颜色组按输入次序从左到右放置。

[生成适配器](../experiments/region/region_generator.py)核对[作者的 region_based.py](https://github.com/omerbt/MultiDiffusion/blob/69bcdcef437dfdbf48c53624d6bf6f397b5f4894/region_based.py)文件摘要，替换一次初始潜变量抽样。两个前景区域的行范围为 `11:53`，列范围分别为 `2:31` 和 `33:62`，上下关系时转置。其余像素用中性摄影棚背景提示。背景初始化采用 20 步。按来源固定背景种子，草图、签发图和未签发对照沿用这一设置。没有根据检测结果重抽图像。

区域生成使用额外的结构条件、分区提示和多次去噪预测。该比较能检验生成流程对核验效果的影响，无法单独估计位置条件的因果贡献，也不代表两种流程的生成成本相同。两组共享提示和密钥，不能合并计算独立样本量。

## 判定与外部检查

- [主比较](../reports/region22/protocol.json)对方向组的全部 100 个来源计分。每个来源要求五项正常处理都完整通过且读回正确载荷，同时 SD 2.1 Reprompt 未完整通过。另报原图、各环节、同提示未签发图、错密钥，以及两物体各自颜色的结果。每类提示仅涉及六组签发方，列出配对变化与组内计数。
- [独立物体复核](../reports/region22/mask_protocol.json)固定使用 [Torchvision Mask R-CNN R50 FPN V2 COCO](https://pytorch.org/vision/0.18/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html)。模型输入只有原始像素。每类取最高分框，分数至少 0.50，两个框均存在才应用同一方向规则。比较签发图中满足方向的数量，以及它和五项正确完整读回的交集。复核同时覆盖草图、未签发图与 [374 道 VSR 题](public_checks.md)。它对颜色题只查两个类别，未核实颜色归属。
- [图文和画面变化](../reports/region22/similarity_protocol.json)统一使用原始 GenEval 整句，计算 CLIP ViT-L/14 图文余弦。同一生成器的草图和签发图另计图像余弦与 RGB PSNR。图文匹配不能替代相对位置判定。

## 复现

按[签发协议](relation32.md)配置获授权的远端实验机和原有面板。`ROOT` 是独立工作目录，`MULTIDIFFUSION_SOURCE` 指向上述固定版本源码，`MASK_COCO` 指向固定权重，`PILOTBIND_CLIP` 指向已缓存的 CLIP，`ROOT/inputs/vsr` 中放置已核对的 VSR 文件。生成阶段使用单卡 UUID，其余核对在远端 CPU 执行。

```sh
export PYTHONPATH="$PWD:$PWD/experiments/region:$PWD/experiments/public_checks"
r=experiments/region
CUDA_VISIBLE_DEVICES="" python -B "$r/run_region_panel.py" --seal
CUDA_VISIBLE_DEVICES="" python -B "$r/mask_check.py" seal
CUDA_VISIBLE_DEVICES="" python -B "$r/region_similarity.py" seal
python -B "$r/run_region_panel.py"
CUDA_VISIBLE_DEVICES="" python -B "$r/mask_check.py" vsr original region
CUDA_VISIBLE_DEVICES="" python -B "$r/region_similarity.py" original
CUDA_VISIBLE_DEVICES="" python -B "$r/region_similarity.py" region
```

[返回项目首页](../README.md) · [复算指南](reproduce.md) · [实验记录](../reports/README.md)
