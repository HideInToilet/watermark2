# Gate D 的密钥块敏感性与验真权衡

在 128 对同提示词兄弟图上，DCT-128 + PC 相对 Tripwire AppD + PC 的 Imprint s150 接受率低 **75.78 个百分点**。逐一去掉任意一个密钥块后，降幅仍有 **75.00 至 76.79 个百分点**。原图验真差异的方向则随块而变。[预注册](../../experiments/gateD_dct128_20261208/preregistration.json)要求主工作点六项检验全部通过，[确认结果](../../experiments/gateD_dct128_20261208/results/report.md)为 **4/6**。

## 两个工作点的取舍

[校准表](../../experiments/gateD_dct128_20261208/frozen/cal64_frozen_thresholds.json)以全部 64 张校准图为分母，包含每臂 1 张未进入阈值排序的样本。两臂在 `matched92` 都接受 59/64，在 `cal64_94` 都接受 61/64。下表为独立确认集经 PC 后的计数。差值按 DCT 减 AppD 计算，单位为百分点。原图越高越好，伪造图越低越好。

| 工作点 | 终点 | DCT | AppD | 差值 | 预注册配对 95% 区间 | 整块重采样 95% 区间 | 逐块剔除后的点差范围 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 主 | 原图 | 110 | 113 | −2.34 | [−10.94, +5.49] | [−10.94, +6.25] | [−5.36, 0.00] |
| 主 | 同提示词 | 12 | 109 | −75.78 | [−83.59, −67.97] | [−79.69, −71.88] | [−76.79, −75.00] |
| 主 | 跨提示词 | 0 | 1 | −0.78 | [−2.34, 0.00] | [−2.34, 0.00] | [−0.89, 0.00] |
| 次 | 原图 | 118 | 114 | +3.13 | [−3.91, +10.16] | [−4.69, +11.72] | [0.00, +5.36] |
| 次 | 同提示词 | 21 | 113 | −71.88 | [−79.69, −64.04] | [−76.56, −67.19] | [−73.21, −70.54] |
| 次 | 跨提示词 | 0 | 1 | −0.78 | [−2.34, 0.00] | [−2.34, 0.00] | [−0.89, 0.00] |

- **原图**的主工作点有 13 对仅 DCT 通过，16 对仅 AppD 通过。8 块中 3 块 DCT 更高，3 块更低，2 块持平。预注册区间下界低于 −5 个百分点，尚不能确认非劣，也不能断言存在超过 5 个百分点的损失。
- **同提示词伪造**在主工作点有 98 对仅 AppD 通过，1 对仅 DCT 通过。8 块均支持 DCT 接受率更低，双侧符号检验 p = 0.0078125。跨提示词只观察到 1 对不一致，难以区分谁更优。
- **次工作点**通过了预设的 6 项敏感性检验。相对主工作点，DCT 多接受 8 张原图，也多接受 9 张同提示词伪造图。要将该工作点作为主结果，应在独立样本和新密钥上预先指定后确认。

## 复算范围与方法

本分析使用[归档汇总](../../experiments/gateD_dct128_20261208/results/gateD_reconcile.json)的分块配对计数。两条反演流程共享同一批样本和密钥，表中六行的分块计数均相同，分母仍为 128。其余 72 个方法、工作点和条件组合中，34 个组合的两条流程接受数不同。汇总数据无法核实逐图判决是否相同。

[原统计程序](../../experiments/gateC_confirm_20261203/summarize_gateC.py)对提示词配对重采样 10,000 次，条件为观测到的密钥。表中最后两列是事后诊断。整块重采样每次有放回抽取 8 块，每块保留 16 对，用计数卷积覆盖全部 8⁸ 种有序抽法，取经验分布的 2.5% 和 97.5% 分位数。逐块剔除每次留下 112 对，只报告点估计范围。每块同时包含特定密钥和提示词，8 块不足以分离两者的影响。

在仓库根目录运行以下 Python 代码即可复算最后两列。

```python
from collections import Counter
from pathlib import Path
import json
data = json.loads(Path("experiments/gateD_dct128_20261208/results/gateD_reconcile.json").read_text(encoding="utf-8"))
for name, row in data["contrasts"].items():
    blocks = list(row["by_block"].values())
    assert len(blocks) == 8 and all(b["n"] == 16 for b in blocks)
    diffs = [b["a1_b0"] - b["a0_b1"] for b in blocks]
    assert sum(diffs) == row["diff_a_minus_b"] * 128
    counts = Counter({0: 1})
    for _ in blocks:
        new = Counter()
        for total, n in counts.items():
            for d in diffs:
                new[total + d] += n
        counts = new
    assert sum(counts.values()) == 8**8
    def quantile(pct):
        cum = 0
        for total, n in sorted(counts.items()):
            cum += n
            if 1000 * cum >= pct * 8**8:
                return total / 128 * 100
    loo = [(sum(diffs) - d) / 112 * 100 for d in diffs]
    print(name, diffs, quantile(25), quantile(975), min(loo), max(loo))
```
