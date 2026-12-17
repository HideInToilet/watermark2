# ClaimBind (`watermark2`) — Closed-Loop Spatially-Grounded Interpretable Claim Watermarking

> **仓库定位**：师姐方向（`G32` 全局语义 + `L32` 局部可解释属性声明）的完整重构与深度升级版本，专注 **人类可读、可独立取证的物体级局部语义防伪**（与连续信号处理路线 `PilotBind` 形成零撞车的互补定位）。
>
> **历史归档**：原 `DCT-128 + PC` 全部代码、报告与提交历史已完整保留在分支 `archive/dct128` 与标签 `v1-dct128-archive`。

## 核心突破（专治原方案“Local 提取失败”与同题伪造）

1. **Goldilocks 中频带精确 $\mathcal{N}(0, I_d)$ 载体（`claimbind/carrier.py`）**：
   - 冻结 2D-DCT 低频核心 $r < 18$（Draft $\to$ Release 零布局漂移，`cos_low = 1.000`）；
   - 在黄金生存带 $r \in [18, 38)$ 承载 `Nonce-16` + 检测导频 + `80-bit` 证书（`G32 + L32 + CRC16`，`55×` 幅值加权软 LLR + List-3 软翻转纠错），彻底消灭 `W256` 1-bit 雪崩并抗 `JPEG25 / Blur3`。
2. **空间锚定 32-bit 可读局部声明（`claimbind/schema.py`）**：
   - 将每个 16-bit 局部声明升级为 `(class, type, value, spatial_cell_3x3, parity)`，既可直接解码为自然语言取证声明（如 `"red truck @ center (cell 5)"`），又能消除多物体框歧义并有效拦截同题兄弟图 Imprint 伪造。
3. **Verify-Before-Commit 闭环草图校验 + 多证据 VLM/CLIP 裁决（`claimbind/verifier.py`）**：
   - 在 15 步快速草图上先核验实际画出的物体、颜色与空间位置再签发声明，消除“SD 没按 prompt 画出来”的源头误杀；
   - 用 `Grounding DINO + BLIP-2 Flan-T5-XL (单步对数似然) + CLIP-ViT-L/14` 替代脆弱的固定 RGB-Lab 阈值，输出人类可读的 `CONFIRMED / CONTRADICTED / SPATIAL_MISMATCH / INCONCLUSIVE` 审计结论。

## 目录结构

- `claimbind/carrier.py`：Goldilocks 中频带精确高斯载体、Soft-LLR List-3 译码器与 `SpreadSignXOR` 对照载体
- `claimbind/schema.py`：空间锚定 `L32` 声明编码/解码、Prompt 解析器与自然语言格式化
- `claimbind/verifier.py`：`Grounding DINO + BLIP-2 + CLIP` 多证据局部裁决器与传统 Lab 对照
- `tests/test_claimbind.py`：纯 CPU 数学、分布与信道单元测试
- `experiments/run_claimbind_sd21.py`：SD 2.1 `cal32 → test64` 全链路对比评测脚本
