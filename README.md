# ClaimBind (`watermark2`) — Closed-Loop Spatially-Grounded Interpretable Claim Watermarking

> **仓库定位**：师姐方向（`G32` 全局语义 + `L32` 局部可解释属性声明）的完整重构与深度升级版本，专注 **人类可读、可独立取证的物体级局部语义防伪**（与连续信号处理路线 `PilotBind` 形成零撞车的互补定位）。
>
> **历史归档**：原 `DCT-128 + PC` 全部代码、报告与提交历史（含 `226e3bb`）已完整保留在分支 `archive/dct128` 与标签 `v1-dct128-archive`。

## 核心突破（专治原方案“Local 提取失败”与同题伪造）

1. **零符号翻转导频幅值槽载体 `PilotSlotCarrier`（`claimbind/carrier.py`）**：
   - 在 Draft 生成前固定全部 16,384 个 2D-DCT 符号（含 `Nonce-16` 与 `Det-Pilot`）及导频高斯 $g_0$；
   - Draft $\to$ Release 阶段 **0 个符号翻转**，仅将 `80-bit` 证书（`G32 + L32 + CRC16`）通过精确 $\mathcal{N}(0, I_d)$ 导频耦合幅值槽（`150` 重复/bit，三频带分层）写入 $r \in [14, 64)$，冻结 $r < 14$ 低频核心（`cos_low = 1.000`, `cos_z = 0.935`, `LPIPS` 从 `0.512` 降至 `0.357`）；
   - 验证端由 `(K, nonce)` 重建精确符号执行线性符号 Bussgang 导频消除 + 频带 Wiener 软 LLR + List-3 CRC-16 纠错，彻底消灭 `W256` 1-bit 雪崩。
2. **`4×4` 空间锚定 32-bit 可读局部声明（`claimbind/schema.py`）**：
   - 每个 16-bit 声明编码 `(class, type, value, spatial_cell_4x4, parity)`，直接解码为自然语言取证语句（如 `"brown motorcycle @ lower-mid-center-right (grid 2,2)"`），消除多物体框歧义并增强布局防伪。
3. **Verify-Before-Commit 闭环草图校验 + `Grounding DINO + BLIP-2 Flan-T5-XL + CLIP-ViT-L/14` 裁决（`claimbind/verifier.py`）**：
   - 在快速草图上先核验实际画出的物体、颜色与空间格再签发证书，结合单步 VLM 对数似然 + CLIP 融合裁决替代脆弱固定 Lab 阈值，输出人类可读的 `CONFIRMED / CONTRADICTED / SPATIAL_MISMATCH / INCONCLUSIVE` 审计结论。

## 真实 SD 2.1 锁定 `cal32 → test64` 实测汇总

完整报告见 [reports/run_v2_pilotslot/claimbind_report.md](reports/run_v2_pilotslot/claimbind_report.md)（v1 对比基线见 [reports/run_v1_midband_sign/claimbind_report.md](reports/run_v1_midband_sign/claimbind_report.md)）：

| 条件（锁定 `test64`, `N=64`） | 师姐原版 `FarSwap + Lab` | `OpenLoop + Legacy Lab` | `OpenLoop + VLM/CLIP` | `ClaimBind v1` (`MidBand Sign`) | **`ClaimBind v2` (`PilotSlot` + `4×4`)** | `v2` 精确 64-bit 读码 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** ↑ | `39.1%` (`25/64`) | `45.3%` (`29/64`) | `67.2%` (`43/64`) | `76.6%` (`49/64`) | **`85.9%` (`55/64`)** | **`100.0%` (`64/64`)** |
| **JPEG90** ↑ | `39.1%` (`25/64`) | `45.3%` (`29/64`) | `70.3%` (`45/64`) | `73.4%` (`47/64`) | **`87.5%` (`56/64`)** | **`100.0%` (`64/64`)** |
| **JPEG25** ↑ | `17.2%` (`11/64`) | `45.3%` (`29/64`) | `65.6%` (`42/64`) | `73.4%` (`47/64`) | **`75.0%` (`48/64`)** | **`95.3%` (`61/64`)** |
| **Blur3** ↑ | `6.3%` (`4/64`) | `43.8%` (`28/64`) | `68.8%` (`44/64`) | `75.0%` (`48/64`) | **`84.4%` (`54/64`)** | **`100.0%` (`64/64`)** |
| **Resize0.75** ↑ | `31.3%` (`20/64`) | `45.3%` (`29/64`) | `70.3%` (`45/64`) | `76.6%` (`49/64`) | **`85.9%` (`55/64`)** | **`100.0%` (`64/64`)** |
| **ObjectRecolor** ↓ | *(仅 6 例可测)* | `31.2%` | `42.2%` | `34.4%` | **`32.2%` (`19/59`；`36/59` 明确可读指认矛盾)** | `100.0%` |
| **ObjectRemoval** ↓ | — | `14.1%` | `18.8%` | `18.0%` | **`22.0%` (`13/59`；`27/59` 明确抹除/位移)** | `93.2%` |
| **Live 120步 Imprint `G32` AUROC** ↑ | — | `0.6185` | `0.6185` | `0.6966` | **`0.8711`**（拦下 `7/12 = 58.3%`） | `100.0%` |
| **真实 `COCO Null` / `UntouchedSibling` FPR** ↓ | — | `0/64` / `0/64` | `0/64` / `0/64` | `—` / `0/64` | **`0/64` / `0/64`** | — |

## 目录结构

- `claimbind/carrier.py`：`PilotSlotCarrier`（v2 零符号翻转导频幅值槽）、`GoldilocksMidBandCarrier`（v1 中频符号载体）与 `SpreadSignXORCarrier`
- `claimbind/schema.py`：`4×4` 空间锚定 `L32` 声明编码/解码、Prompt 解析器与自然语言格式化
- `claimbind/verifier.py`：`Grounding DINO + BLIP-2 + CLIP + SSCD` 多证据裁决器与传统 Lab 对照
- `tests/test_claimbind.py`：纯 CPU 数学、分布与信道单元测试（`4/4` 全通过）
- `experiments/run_claimbind_sd21.py`：SD 2.1 `cal32 → test64` 全链路评测脚本
- `reports/`：`run_v1_midband_sign` 与 `run_v2_pilotslot` 实测报告与机器可读 JSON
