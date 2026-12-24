# POPE 和 VSR 上的物体与方向核验

**方向核验提高了 VSR 直接方向题的平衡准确率，额外的类别排序降低了 POPE 存在题的平衡准确率。**

照片保持原样，不写入水印。核验器按题目给出的结构化声明查找物体，证据不足计为未通过。公开标签只用于校验输入和汇总评分。

| 来源 | 题目 | 正例 | 照片 | 主要比较 |
|---|---:|---:|---:|---|
| POPE adversarial | 3,000 | 1,500 | 500 | 物体复核加入类别前三的影响 |
| POPE popular | 3,000 | 1,500 | 500 | 辅助 |
| POPE random | 3,000 | 1,500 | 500 | 辅助 |
| VSR 直接方向 | 198 | 113 | 194 | 物体复核加入方向约束的影响 |
| VSR 左右侧说法 | 176 | 85 | 175 | 辅助 |

[POPE](https://github.com/RUCAIBox/POPE/tree/08d957b917e5a378a2f99d35b6293c536a66298b/output/coco)三个子集复用相同的 500 张 COCO 2014 验证照片和同一组肯定题。每组每张图有三条肯定和三条否定题。保留作者发布的题目与标注，只把 keyboard、mouse、remote 映射到字典中相应的电脑键盘、电脑鼠标、电视遥控器。检查单物体声明时，要求原 Grounding DINO 定位和 BLIP-2 存在性判定通过。附加项要求该物体在相同框的 CLIP 81 类排名中进入前三。另一列记录整图 BLIP-2 的 yes 分数是否严格大于 no。

[VSR](https://github.com/cambridgeltl/visual-spatial-reasoning/tree/b27a0af0ee1462d2b6b92c8c83e869d9254a241a/data/splits/random)使用 random/test.jsonl 第 1 至 2,195 条中的全部四类直接方向，分别为 left of、right of、above、below。另将 at the left side of 和 at the right side of 单独计分。先查两个物体，再查两框是否支持[编码的方向](relation32.md)。这项比较检验方向信息相对物体存在的增量。照片来自 COCO 2017 训练集和验证集。物体描述未指定唯一实例时，选择不同框可能改变答案。

总共 9,374 条原题涉及 860 张不同照片。跨集合共有 3 张照片。相同数据集、照片和规范化声明只执行一次，共 5,496 次。每条原题保留自己的标签。VSR 中同一张照片可能出现多次，统计时按照片成组。

## 公开标注结果

[逐题判定](../reports/public_checks/observations.csv)和[汇总](../reports/public_checks/results.json)使用 860 张不同照片上的 9,374 道原题。以下两项为预先指定的主比较。照片级有放回重抽 20,000 次，区间按百分位数给出。

| 题组与条件 | 肯定题放行 | 否定题误放 | 平衡准确率 |
|---|---:|---:|---:|
| POPE adversarial，存在性 | 1,149/1,500 | 187/1,500 | 82.07% |
| POPE adversarial，另要求类别前三 | 870/1,500 | 87/1,500 | 76.10% |
| VSR 直接方向，只核验两件物体 | 77/113 | 57/85 | 50.54% |
| VSR 直接方向，增加两框方向核验 | 41/113 | 3/85 | 66.38% |

类别前三规则少误放 100 道否定题，同时失去 279 道肯定题。平衡准确率变化为 −5.97 个百分点，95% 区间 [−7.17, −4.83]，Holm 校正后 p 小于 0.001。popular 和 random 的降幅分别为 6.67 和 8.50 个百分点。**保留原有存在性检查作为主规则。** 旧 64 图上的少量错误得以纠正，未转化为公开照片上的总体收益。

方向核验少误放 54 道否定题，同时失去 36 道肯定题。平衡准确率增加 15.84 个百分点，95% 区间 [8.95, 22.66]，校正后 p 为 0.00177。176 条左右侧说法的平衡准确率从 55.54% 提升至 73.02%。肯定题通过率仍低，尤其不宜把未通过直接解释为物体反向。

只在 VSR 上同时加入方向和类别前三后，直接方向题仍误放 3 道，肯定题通过减少到 35 道。该比较仅作诊断。本研究没有把 POPE 和 VSR 的识别成绩当作图像水印的通过率。

## 统计约定

主指标为平衡准确率，即正确放行率与正确拒绝率的均值。两项主要比较都报告收紧条件后失去的正例和挡住的负例。令照片 $i$ 上的真阳性变化为 $t_i$、假阳性变化为 $f_i$，正负例总数为 $P,N$。平衡准确率之差为 $\sum_i(Nt_i-Pf_i)/(2PN)$。在零假设下，同一张照片上的方法标签整体可交换且不同照片独立时，枚举整幅照片的符号翻转即可得到含等值的双侧尾概率。两项主检验作 Holm 校正。区间按整张照片有放回重抽 20,000 次，每次重算正负例分母。未将不同题组相加当成独立样本。

## 复现

[协议](../reports/public_checks/protocol.json)列出数据、程序和规则摘要。服务器通过 HTTPS 读取作者仓库中的固定版本题目和 COCO 公共存储中的对应照片。原图、模型及带坐标的框保存在实验主机上。使用[关系核验实验](relation32.md)的离线模型环境，将 `ROOT` 指向实验工作目录，`PILOTBIND_CLIP` 指向本地预置的 CLIP-L/14，`PYTHONPATH` 指向本仓库根目录。仅在执行模型时选用授权设备。运行顺序如下。

```sh
python -B experiments/public_checks/pope_data.py
python -B experiments/public_checks/vsr_data.py
python -B experiments/public_checks/run_public_checks.py --seal
python -B experiments/public_checks/run_public_checks.py
python -B -m experiments.public_analysis
```

最后一步读取 `reports/public_checks/observations.csv`。重新评测后将实验目录下的 `outputs/public_checks/observations.csv` 传入 `experiments.public_analysis.load` 即可直接调用 `study`。

[返回项目首页](../README.md) · [复算指南](reproduce.md) · [实验记录](../reports/README.md)
