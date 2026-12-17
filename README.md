# ClaimBind (`watermark2`) — Fixed-Point Self-Consistent Spatially-Grounded Interpretable Claim Watermarking

> **仓库定位**：师姐方向（全局视觉语义 + `L32` 人类可读物体级局部声明）的完整重构与突破升级版本，专注 **人类可读、可独立取证的物体级局部语义防伪**（与连续信号处理路线 `PilotBind / GeoPilotBind` 形成零撞车的互补论文定位）。
>
> **历史归档**：原 `DCT-128 + PC` 全部代码、报告与提交历史（含 `226e3bb`）已完整保留在分支 `archive/dct128` 与标签 `v1-dct128-archive`。

## 核心突破（`v1 → v2 → v3 → v4` 完整演进）

1. **零符号翻转频谱塑形混合载体 `HybridClaimCarrier`（`claimbind/carrier.py`）**：
   - 在 Draft 生成前锁定全部 16,384 个 2D-DCT 符号与导频高斯 $g_0$，并 **100% 冻结 $r < 18$ 低频核心布局（`1,076` 维，`cos_low = 1.000`）**；
   - Draft $\to$ Release 阶段 **0 个符号翻转**，在 $r \in [18, 64)$ 上以三频带分频注水将 **两个正交幅值子信道** 并行嵌入同一精确 $\mathcal{N}(0, I_d)$ 隐变量（`cos_z = 0.9566`, `energy = 1,422.7`, `Draft→Pass2 LPIPS = 0.2812`）：
     - **子信道 A（`5,760` 维）**：`48-bit` 精确人类可读局部证书（`32-bit L32 + 16-bit CRC-CCITT`，`120` 重复/bit），分频带线性符号 Bussgang 导频消除 + Soft-LLR List-3 译码；
     - **子信道 B（`5,760` 维）**：零量化连续全局视觉锚点（`0.90 SSCD + 0.10 CLIP`），彻底消灭 32-bit SimHash 量化损失，将 Live 120-step `ImprintStrong` 拦阻率推至 **`12/12 (100.0%, AUROC = 0.9961)`**。
2. **闭环不动点自洽提交（Fixed-Point Self-Consistent Commit，`experiments/run_claimbind_v4.py`）**：
   - 破解闭环扩散水印固有的 **Draft→Release 语义漂移悖论**：签发方在发布前对 Pass-2 图像 $I_2$ 做零泄露自洽核验；仅当 $I_2$ 发生物体漂移或全局余弦 $< 0.72$ 时，沿同一 $(\sigma, g_0)$ 执行一次小步长不动点重提交（平均生成遍数 `2.64`，`N=96` 实发隐变量 KS 正态性检验 `mean p = 0.4947, median p = 0.4712`，无分布偏移）。
3. **100% 非空、`4×4` 空间锚定可读局部声明与多证据 VLM 裁决（`claimbind/schema.py`, `claimbind/verifier.py`）**：
   - 颜色优先 + 18 类场景回退保证 `96/96`（`100%`）图像均签发非空 `4×4` 空间锚定可读声明，经 `Grounding DINO + BLIP-2 Flan-T5-XL + CLIP-ViT-L/14` 输出自然语言取证结论（如 `"CONTRADICTED: certificate asserts 'red bus @ grid (2,1)', observed 'blue bus'"`）。

## 真实 SD 2.1 锁定 `cal32 → test64` 实测总表

完整报告见 [reports/run_v4_fixedpoint/claimbind_v4_report.md](reports/run_v4_fixedpoint/claimbind_v4_report.md)（演进对照见 [v3](reports/run_v3_hybrid/claimbind_v3_report.md)、[v2](reports/run_v2_pilotslot/claimbind_report.md)、[v1](reports/run_v1_midband_sign/claimbind_report.md)）：

| 条件（锁定 `test64`, `N=64`） | 师姐原版 `FarSwap + Lab` | `ClaimBind v1` | `ClaimBind v2` (`PilotSlot`) | `ClaimBind v3` (`Hybrid`) | **`ClaimBind v4` (`Fixed-Point`)** | `v4` 精确 `L32` 读码 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** ↑ | `39.1%` (`25/64`) | `76.6%` (`49/64`) | `85.9%` (`55/64`) | `82.8%` (`53/64`) | **`93.8%` (`60/64`)** | **`100.0%` (`64/64`)** |
| **JPEG90** ↑ | `39.1%` (`25/64`) | `73.4%` (`47/64`) | `87.5%` (`56/64`) | `84.4%` (`54/64`) | **`93.8%` (`60/64`)** | **`100.0%` (`64/64`)** |
| **JPEG25** ↑ | `17.2%` (`11/64`) | `73.4%` (`47/64`) | `75.0%` (`48/64`) | `82.8%` (`53/64`) | **`92.2%` (`59/64`)** | **`100.0%` (`64/64`)** |
| **Blur3** ↑ | `6.3%` (`4/64`) | `75.0%` (`48/64`) | `84.4%` (`54/64`) | `84.4%` (`54/64`) | **`87.5%` (`56/64`)** | **`100.0%` (`64/64`)** |
| **Resize0.75** ↑ | `31.3%` (`20/64`) | `76.6%` (`49/64`) | `85.9%` (`55/64`) | `84.4%` (`54/64`) | **`89.1%` (`57/64`)** | **`100.0%` (`64/64`)** |
| **ObjectRecolor** ↓ *(越低越好)* | *(仅 6 例可测)* | `34.4%` | `32.2%` | `25.0%` (`16/64`) | **`26.6%` (`17/64`；`40/64` 明确自然语言指认矛盾，仅用全局则被绕过 `59/64`!)** | `100.0%` (`64/64`) |
| **ObjectRemoval** ↓ *(越低越好)* | — | `18.0%` | `22.0%` | `15.6%` (`10/64`) | **`9.4%` (`6/64`；拦阻 `90.6%`!)** | `92.2%` (`59/64`) |
| **Live 120步 ImprintStrong (`N=12`)** ↓ | — | `AUROC 0.697` | `41.7%` (`5/12`, `0.871`) | `8.3%` (`1/12`, `0.991`) | **`0.0%` (`0/12` 全拦截；AUROC = `0.9961`!)** | `100.0%` (`12/12`) |
| **真实 `COCO Null` / `UntouchedSibling` FPR** ↓ | — | `—` / `0/64` | `0/64` / `0/64` | `0/64` / `0/64` | **`0/64` / `0/64`** | — |

## 目录结构

- `claimbind/carrier.py`：`HybridClaimCarrier`（v3/v4 频谱塑形混合载体）、`PilotSlotCarrier`（v2）、`GoldilocksMidBandCarrier`（v1）
- `claimbind/schema.py`：`4×4` 空间锚定 `L32` 声明编码/解码、Prompt 解析器与自然语言格式化
- `claimbind/verifier.py`：100% 非空颜色优先草图选择器 + `Grounding DINO + BLIP-2 + CLIP + SSCD` 多证据裁决器
- `tests/test_claimbind.py`：纯 CPU 数学、分布与信道单元测试（`5/5` 全通过）
- `experiments/run_claimbind_v4.py`：`ClaimBind v4` 不动点自洽 SD 2.1 `cal32 → test64` 评测脚本
- `reports/`：`v1 / v2 / v3 / v4` 全套实测报告与机器可读 JSON
