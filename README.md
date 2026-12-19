# ClaimBind (`watermark2`) — Fixed-Point Self-Consistent Spatially-Grounded Interpretable Claim Watermarking

> **仓库定位**：师姐方向（全局视觉语义 + `L32` 人类可读物体级局部声明）的完整重构与突破升级版本，专注 **人类可读、可独立取证的物体级局部语义防伪**（与连续信号处理路线 `PilotBind / GeoPilotBind` 形成零撞车的互补论文定位）。
>
> **历史归档**：原 `DCT-128 + PC` 全部代码、报告与提交历史（含 `226e3bb`）已完整保留在分支 `archive/dct128` 与标签 `v1-dct128-archive`。

## 核心突破（`v1 → v2 → v3 → v4 → v5.1` 完整演进）

1. **零符号翻转频谱塑形混合载体 `HybridClaimCarrier`（`claimbind/carrier.py`）**：
   - 在 Draft 生成前锁定全部 16,384 个 2D-DCT 符号与导频高斯 $g_0$，并 **100% 冻结 $r < 18$ 低频核心布局（`1,076` 维，`cos_low = 1.000`）**；
   - Draft $\to$ Release 阶段 **0 个符号翻转**，在 $r \in [18, 64)$ 上以三频带分频注水将 **两个正交幅值子信道** 并行嵌入同一精确 $\mathcal{N}(0, I_d)$ 隐变量（`KS normality median p = 0.5012`）：
     - **子信道 A（`5,760` 维）**：`48-bit` 精确人类可读局部证书（`32-bit L32 + 16-bit CRC-CCITT`，`120` 重复/bit），分频带线性符号 Bussgang 导频消除 + Soft-LLR List-3 译码；
     - **子信道 B（`5,760` 维）**：零量化连续全局视觉锚点（`0.90 SSCD + 0.10 CLIP`），彻底消灭 32-bit SimHash 量化损失，在 **100% 公开图黑盒 `BlackBoxImprint`（`N=16`，零访问 `z_wm`）** 上达成 **`0/16 (0.0%, Global AUROC = 1.0000)`**、黑盒 **`RepromptSD21`（`N=32`）** 达成 **`1/32 (3.1%, AUROC = 0.9971)`**。
2. **双槽颜色优先声明选择 + 抗模糊双裁剪 VLM + 两轮不动点自洽提交（`claimbind/verifier_v5.py`, `experiments/run_claimbind_v5.py`）**：
   - 将 `test64` 颜色声明覆盖率由 `v4` 的 `48/64 (75.0%)` 提升至 **`57/64 (89.1%)`**；签发端不动点门控同时校验原图与 `Blur3(I)`（最多 2 轮抛光，`avg_passes = 2.97`，零测试泄露），将 `Clean` 推至 **`95.3%`**、`JPEG90` **`96.9%`**、`Blur3` **`93.8%`**、`Resize0.75` **`95.3%`**（良性空间误拒近乎归零）。
3. **审稿级真实局部篡改取证（GrabCut 前景精确改色 `RealisticRecolor` + `ObjectRemoval`）**：
   - 在 **GrabCut 前景精确分割改色（无粗椭圆色罩）** 下，**仅靠全局特征会放过 `64/64 (100.0%)`**，而 `ClaimBind v5.1` 精准拦截 **`53/64 (82.8%)`**（`51/64` 明确给出自然语言颜色冲突证据 + `2/64` 空间失配，仅 `11/64` 漏网）。

## 真实 SD 2.1 锁定 `cal32 → test64` 实测总表

完整报告见 [reports/run_v5_1_forensic/claimbind_v5_report.md](reports/run_v5_1_forensic/claimbind_v5_report.md)（演进对照见 [v4](reports/run_v4_fixedpoint/claimbind_v4_report.md)、[v3](reports/run_v3_hybrid/claimbind_v3_report.md)、[v2](reports/run_v2_pilotslot/claimbind_report.md)、[v1](reports/run_v1_midband_sign/claimbind_report.md)）：

| 条件（锁定 `test64`, `N=64`） | 师姐原版 `FarSwap + Lab` | `ClaimBind v2` | `ClaimBind v4` | Global-Only 消融 (`v5.1`) | **`ClaimBind v5.1` (`Full Pass`)** | `v5.1` 精确 `L32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** ↑ | `39.1%` (`25/64`) | `85.9%` | `93.8%` (`60/64`) | `100.0%` (`64/64`) | **`95.3%` (`61/64`)** | **`100.0%` (`64/64`)** |
| **JPEG90** ↑ | `39.1%` (`25/64`) | `87.5%` | `93.8%` (`60/64`) | `100.0%` (`64/64`) | **`96.9%` (`62/64`)** | **`100.0%` (`64/64`)** |
| **JPEG25** ↑ | `17.2%` (`11/64`) | `75.0%` | `92.2%` (`59/64`) | `98.4%` (`63/64`) | **`87.5%` (`56/64`)** | `93.8%` (`60/64`) |
| **Blur3** ↑ | `6.3%` (`4/64`) | `84.4%` | `87.5%` (`56/64`) | `100.0%` (`64/64`) | **`93.8%` (`60/64`)** | **`100.0%` (`64/64`)** |
| **Resize0.75** ↑ | `31.3%` (`20/64`) | `85.9%` | `89.1%` (`57/64`) | `100.0%` (`64/64`) | **`95.3%` (`61/64`)** | **`100.0%` (`64/64`)** |
| **RealisticRecolor (GrabCut 真实前景改色)** ↓ | — | — | — | `100.0%` (`64/64` **全绕过!**) | **`17.2%` (`11/64`；拦阻 `82.8%`，`51/64` 明确颜色冲突!)** | **`100.0%` (`64/64`)** |
| **ObjectRecolor (椭圆改色对照)** ↓ | *(仅 6 例可测)* | `32.2%` | `26.6%` (`17/64`) | `100.0%` (`64/64` **全绕过!**) | **`23.4%` (`15/64`；`43/64` 明确颜色冲突)** | **`100.0%` (`64/64`)** |
| **ObjectRemoval** ↓ | — | `22.0%` | `9.4%` (`6/64`) | `60.9%` (`39/64`) | **`18.8%` (`12/64`；拦阻 `81.2%`)** | `98.4%` (`63/64`) |
| **BlackBoxImprint (100% 公开图, `N=16`)** ↓ | — | `41.7%` | `0.0%` *(z_wm)* | `0.0%` (`0/16`) | **`0.0%` (`0/16` 全拦截；AUROC = `1.0000`!)** | **`100.0%` (`16/16`)** |
| **BlackBox RepromptSD21 (`N=32`)** ↓ | — | — | — | `3.1%` (`1/32`) | **`3.1%` (`1/32`；AUROC = `0.9971`!)** | **`100.0%` (`32/32`)** |
| **真实 `COCO Null` / `UntouchedSibling` FPR** ↓ | — | `0/64` / `0/64` | `0/64` / `0/64` | `0/64` / `0/64` | **`0/64` / `0/64`** | — |

## 目录结构

- `claimbind/carrier.py`：`HybridClaimCarrier`（v3–v5 频谱塑形混合载体）、`PilotSlotCarrier`（v2）、`GoldilocksMidBandCarrier`（v1）
- `claimbind/schema.py`：`4×4` 空间锚定 `L32` 声明编码/解码、Prompt 解析器与自然语言格式化
- `claimbind/verifier.py` & `claimbind/verifier_v5.py`：双槽颜色优先声明选择器 + 抗模糊双裁剪 VLM/CLIP 裁决器 + GrabCut 真实前景改色评测器
- `claimbind/diffusion_edits.py`：SD 2.1 Blended-Latent 真实生成式扩散局部篡改引擎（`DiffusionRecolor` 与 30 类 `DiffusionObjectSwap`，掩码外像素 100% 逐比特无损保留）
- `tests/test_claimbind.py`、`tests/test_claimbind_v5.py` & `tests/test_diffusion_edits.py`：纯 CPU 数学、分布、信道、双槽声明与扩散编辑回归测试（`10/10` 全通过）
- `experiments/run_claimbind_v5.py`：`ClaimBind v5.1` 全套 SD 2.1 `cal32 → test64` 真实局部篡改与黑盒伪造评测脚本
- `experiments/run_claimbind_v6_diffusion_sota.py`：`ClaimBind v6` 真实扩散局部篡改（`test64`）与官方 `SemBind (ICML 26)` / `SEAL (ICCV 25)` 同台评测（`test32`）脚本
- `reports/`：`v1 / v2 / v3 / v4 / v5.1 / v6` 全套实测报告与机器可读 JSON

## 真实生成式扩散局部篡改与官方 SOTA 同台评测（`ClaimBind v6`）

完整报告见 [reports/run_v6_diffusion_sota/claimbind_v6_diffusion_sota_report.md](reports/run_v6_diffusion_sota/claimbind_v6_diffusion_sota_report.md)（真实 SD 2.1 Blended-Latent Diffusion 局部编辑，掩码外像素 100% 逐比特保留；`DiffusionRecolor`: 平均掩码 `19.1%`, `LPIPS = 0.104`；`DiffusionObjectSwap`: 平均掩码 `22.6%`, `LPIPS = 0.1613`；冻结 `cal32` 阈值 `rho_global_th = 0.4618`）：

| 条件（同 SD 2.1 提示词 `test32`） | **`ClaimBind` (Ours)** | Global-Only 消融 | Official `SemBind (ICML 26, Full)` | Official `SEAL (ICCV 25)` |
| :--- | :---: | :---: | :---: | :---: |
| **Clean** ↑ | **`30/32 (93.8%)`** | `32/32 (100.0%)` | `28/32 (87.5%)` | `32/32 (100.0%)` |
| **RealisticRecolor (GrabCut)** ↓ | **`2/32 (6.2%)`** *(拦阻 `93.8%`)* | `32/32 (100.0%)` | `26/32 (81.2%)` | `30/32 (93.8%)` |
| **DiffusionRecolor (真实扩散重绘)** ↓ | **`21/32 (65.6%)`** *(test64: `41/64` vs Global `61/64`)* | `30/32 (93.8%)` | `25/32 (78.1%)` | `31/32 (96.9%)` |
| **DiffusionObjectSwap (真实扩散替换)** ↓ | **`10/32 (31.2%)`** *(test64: `22/64` vs Global `57/64`)* | `27/32 (84.4%)` | `7/32 (21.9%)` | `19/32 (59.4%)` |
| **ObjectRemoval (移除修复)** ↓ | **`3/32 (9.4%)`** *(拦阻 `90.6%`)* | `18/32 (56.2%)` | `7/32 (21.9%)` | `15/32 (46.9%)` |

- **人类可读自然语言取证证书示例（全局锚点漏放但局部证书精准捕获）**：
  - `DiffusionRecolor #812610007`（`rho_global = 0.553` 漏放）：`CONTRADICTED: certificate asserts 'brown motorcycle @ lower-mid-center-left (grid 2,1)', observed 'blue motorcycle' (p_obs=0.70 vs p_cert=0.02).`
  - `DiffusionRecolor #812610011`（`rho_global = 0.719` 漏放）：`CONTRADICTED: certificate asserts 'green bird @ upper-mid-center-right (grid 1,2)', observed 'red bird' (p_obs=0.74 vs p_cert=0.04).`
  - `DiffusionObjectSwap #812610013`（`rho_global = 0.621` 漏放）：`CONTRADICTED: certificate asserts 'gray dog @ lower-mid-center-right (grid 2,2)', observed 'orange dog' (p_obs=0.70 vs p_cert=0.02).`
- **诚实边界**：`DiffusionRecolor` 仍放行 `41/64 (64.1%)`，主因 SD 2.1 Blended-Latent Diffusion 在 `strength=0.78` 下部分样本未真正完成目标颜色转换（无后验颜色 oracle 筛选）；一旦发生实际色变，局部证书即可输出明确的人类可读冲突依据，而 `SEAL` / `SemBind` 在 `RealisticRecolor` 与 `DiffusionRecolor` 上漏放 `78.1%–96.9%`。
