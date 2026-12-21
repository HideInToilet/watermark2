# 用公开标注检查物体与方向

这项实验只测局部视觉核验。输入为原始照片和按原题编码、解码的结构化声明。确认才算通过，证据不足计为未通过。既没有给照片写水印，也没有改变图像内容。问题来自两个公开测试集，标签只用于校验输入和汇总评分。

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
