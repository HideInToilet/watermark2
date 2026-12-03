# 审稿结论

**Exp 3 应优先验证保符号的相邻幅值交换，暂停把多步 DCT 锚定当作主方法。** DCT 投影能精确指定在哪些频率上干预轨迹，但 Tripwire-WM 的不可检测性证明要求发行图由原采样器生成。更有竞争力的路线是在初始噪声里交换同号相邻坐标的幅值，精确保留每对坐标的局部均值，再用原采样器完成生成。这条路线同时保留原生符号层、给出可证明的发行分布，并提出了一个可证伪的问题：在相同载荷和盲解码可靠性下，减少初始扰动的低频分量，能否提高实例绑定的鲁棒性？

当前数据足以支持立项，离 SOTA 结论还有三道门槛：**真实索引盲解码、同提示词真实移植、以及白盒下同合法通过率的端到端比较。**

## 1. 先纠正 Exp 1 和 Exp 2 的证据口径

- **最强的已提交结果是幅值通道诊断。** 等载荷 128 bit 下，Tail-Sparse 2048 的精确读回是 `198/200`，全坐标反射对照是 `199/200`。这支持“使用八分之一的载荷坐标，在本批样本中读回接近”。16 倍对应 64 bit，属于另一载荷工作点。128 bit 尾部臂的初始余弦是 `0.8524`，`0.9573` 属于 Random-Sparse 2048。后者有 `87.5%` 坐标固定在载荷集合外，均匀 pad 下约 `93.75%` 坐标预期保持原值。200 个视图来自 20 张源图，不能按 200 个独立源图做非劣效推断。 [Exp 1 报告](experiments/orthogonal_magnitude_pilot_20261202/report.md) · [逐臂结果](experiments/orthogonal_magnitude_pilot_20261202/exp1_196_summary.json)
- **四态和 1% Null 都有更窄的含义。** Runner 用真索引和 `sigmas[i]` 解幅值。Raw-sign 对照依然知道索引。代码中的 `same_prompt_imprint` 把 sibling 特征和源图的 `z_hat_clean` 拼在一次评分里，测的是固定载荷下的内容错配。`qmin` 只出现在统计输出，当前判决只使用全局分数。所谓 2,000 Null 对来自 100 张自然图与 20 个承诺的交叉配对。`0/100` oracle ECC 误触发的单侧 95% 上界约为 **2.95%**。这些数字分别回答通道、评分或阈值问题，端到端误报和真实 Imprint 仍需测量。 [符号与索引构造](experiments/orthogonal_magnitude_pilot_20261202/exp1_196_runner.py#L291) · [评分与判决](experiments/orthogonal_magnitude_pilot_20261202/exp1_196_runner.py#L532)
- **Exp 2 按用户提供的初步结果使用。** 当前提交提供 Exp 1 的报告和汇总。`18/20`、`T_pos` 分离和 LF-Anchor 的畸变结果缺少本次可核验的 Exp 2 逐样本记录。即便 `20/20` 来自独立源图，单侧 95% 报警率下界也只有 **86.1%**。历史 SemBind 的 `10/10` Imprint 和 `24/24` Reprompt+ 来自仓库的 GS-S 适配配置，项目状态仍标记原生 SemBind 复现未完成。 [Exp 1 工件索引](experiments/orthogonal_magnitude_pilot_20261202/report.md#6-artifact-index) · [项目状态](project_state.json)
- **文献中最强的威胁是 Tripwire-WM 加 PC check。** arXiv 确认 Tripwire-WM v1 于 2026 年 11 月 18 日提交。其表 5 在 \(2/255\) 下报告三编码器联合攻击和 \(H\) 白盒攻击的接受率分别为 `60.2%`、`82.6%`。加 PC check 后，两行在该表中都是 `0%`。论文也把完整 PC check 的自适应攻击留在保证范围之外。IRIS 的 v1 可查，最新版 v2 已撤回，应作为历史架构对照。SemBind 有正式 ICML 2026 论文和作者代码。 [Tripwire-WM 原始记录](https://arxiv.org/abs/2611.25226v1) · [Tripwire-WM §5.6 与附录 E](https://arxiv.org/html/2611.25226v1#S5.SS6) · [IRIS 撤回记录](https://arxiv.org/abs/2608.03539v2) · [SemBind 正式论文](https://proceedings.mlr.press/v306/zhang26hj.html)

## 2. LF-Anchor 的证明断在哪里

Tripwire-WM 的最后一个混合游戏依赖两步。首先，理想 pad 使实际作用在幅值上的掩码独立均匀，初始潜变量恢复为标准高斯。随后，**同一个原生采样器**把该潜变量映射为发行图。LF-Anchor 的第二步变成了 \(G_{\rm anchor}(z_{\rm wm},z_{\rm ref},y)\)。即使 \(z_{\rm wm}\) 的边际分布完全正确，原证明也无法消去 \(z_{\rm ref}\)。正交 DCT 只改变干预子空间。若某个低频系数在两条轨迹上的方差均为 \(v\)、相关系数为 \(\rho\)，插值后的方差为

\[
v\bigl[1-2\lambda(1-\lambda)(1-\rho)\bigr].
\]

只要 \(0<\lambda<1\) 且 \(\rho<1\)，这一例子就出现方差收缩。反复混合同一参考还会改变跨步依赖。这个计算指出了可测的分布变化机制，最终 RGB 输出的可区分程度仍需实测。更换 cutoff、延长锚定，或加一点末段 steering，都需要新的输出分布论证。 [Tripwire-WM 定理 4.2](https://arxiv.org/html/2611.25226v1#S4.SS1)

**给 LF-Anchor 的诚实定位是经验隐蔽性对照。** 同 prompt、scheduler、CFG、模型权重、输出编码和发布接口，比较原生无水印、原生 GS++、Tail-Sparse 无锚定、LF-Anchor 和冻结的一种 DCT 锚定。检验 RGB 空间频谱、公开反演潜变量的分频统计，以及冻结视觉特征和图像分类器。按 prompt、源图、密钥和发行批次隔离训练与确认，另做重复 prompt 的多图检测。预注册判别器和容差，例如所测判别器的 AUC 单侧上界小于 `0.55`，同时报告低 FPR 下的检出率。FID、CLIP 和同种子 LPIPS 可报告质量与保真。分类器成功给出可区分性的证据，分类器失败只约束所测判别器。小 LPIPS 无法推出小 TV。

## 3. 推荐方法：局部均值保持的幅值交换

**论文题目建议** *Instance-Bound Diffusion Watermarking with Local-Mean-Preserving Magnitude Swaps*。

在每个潜变量通道内预先安排不相交的相邻坐标对。用真实 GS++ 符号编码索引，只在同号对中选择载荷位置。选对规则可以依赖固定排列、符号和无序幅值对 \(\{a,b\}\)，例如按 \(|a-b|\) 的预定区间筛选。对每个被选中的坐标对，用 `ECC(h) XOR pad` 决定保留或交换 \(a,b\)。\(h\) 来自参考图，发行图继续走原生采样器。

- **发行分布有直接证明。** 固定符号、坐标对的无序幅值和选对规则后，原始幅值顺序是均匀的。新鲜独立的 pad 使交换向量即使在给定完整参考潜变量与承诺时也依然均匀，因此输出顺序仍是独立的公平比特。对条件变量积分后，保持独立半高斯幅值。在原生符号编码和 PRF 的多查询假设下，按 Tripwire-WM 的混合游戏可把结论传到发行图。需要为候选数不足定义保持分布的全域行为，例如原样发行并计为承诺未验证。记录非重复索引、密钥域分离和统一的浮点采样约定。Pilot 的公开固定种子和裁剪后的浮点分位数只适合诊断。 [Pilot 的随机流与量化实现](experiments/orthogonal_magnitude_pilot_20261202/polar_mag_channel.py#L288) · [Tripwire-WM 的安全模型](https://arxiv.org/html/2611.25226v1#S4.SS1)
- **与锚定真正相关的是保留了什么。** 同号交换保持两个原坐标的符号、局部和与能量。改变量是 \(\pm(a-b)(e_p-e_q)\)，其 DC 分量为零，邻近低频的响应随空间频率减小。在固定相邻配对的 Haar 基下，每对的均值系数严格不变。盲验证先读回索引和符号，再重建参考对，用反演后的同号坐标差做软解码。测量差分反演误差的相关性和方差。增大 \(|a-b|\) 有利于读回，也可能加大实例漂移。**主要消融应匹配载荷、读回率和扰动能量，单独改变同号配对的空间距离。** 只按活跃坐标数比较会混淆这三个因素。相邻对、远距离对和坐标反射之间的比较，才能说明局部均值是否起作用。
- **创新边界要画窄。** LAW 已用高斯旋转不变性把信息写入不相交的潜变量对，LAW-M 也用幅度选择稳定坐标。T2SMark 已研究尾部采样的鲁棒性与多样性权衡。可发表的新主张是“保留原生坐标符号与局部均值，改善独立于载荷读回的实例绑定”，并用真实盲验证证明。若收益只随潜变量余弦移动，或远距离交换也得到相同结果，这个机制主张就失去支撑。 [LAW 原稿](https://arxiv.org/abs/2607.22386) · [T2SMark 正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/abf731c2993f9b1ee417cc3734787d7a-Abstract-Conference.html)

其余架构按以下优先级处理。

1. **单次生成加发行登记是必须击败的对照。** 用原生 GS++ 完成一次生成，以 \(i\) 查找发行图的认证记录。记录绑定实际发行图的哈希、全局与局部参考和版本。精确文件匹配走密码学哈希，变换后的图像走实例匹配。这一步彻底消除了 draft 到发行图的偏移，也给出了直接部署选项。把登记容量、查找延迟、可用性和隐私纳入比较。C2PA 已有持久引用和软绑定框架，单靠登记设计的论文新颖性有限。 [C2PA Content Credentials 规范](https://spec.c2pa.org/specifications/specifications/2.4/specs/ContentCredentials.html)
2. **只在 \(t=T\) 做 DCT 是有证明的第二候选。** 将符号编码和幅值写入统一迁到正交基 \(w=Qz\)，共享低频系数，只改高频幅值，最后用 \(Q^\top w\) 输入原采样器。在理想高斯模型下可严格保留初始低频和输出分布。检测必须在同一 DCT 基解码。空间坐标下的符号与原生反演误差模型不再适用，需要重新验证实际符号层和误报。相邻交换因此更适合当第一候选。
3. **拒绝采样和末段写入都有代价。** 固定种子能重放，筛掉实例漂移大的输出会改变发行律。若必须筛选，可以对一个保测度的 involution 使用对两端完全对称的门，门外原样发行。该变换保持测度，但门外载荷丢失，必须计入 `Unverified`。末段的严格做法需要保持该时刻的真实条件分布。例如在理想可逆轨迹上把初始保测度变换共轭到中间时刻，需要精确恢复轨迹映射。IRIS 式末段写入和 Commit-then-Steer 更适合作为高保真对照。Exp 1 界定了五种已测耦合的读回与实例漂移权衡，无法推出所有无引导耦合都失败。 [IRIS v1](https://arxiv.org/abs/2608.03539v1) · [Exp 1 五臂结果](experiments/orthogonal_magnitude_pilot_20261202/report.md#3-audited-quantitative-results-n--20-10-coco--10-sdp-100-real-coco-null)

## 4. 验证器的三个审稿关口

**白盒内容绑定。** 公开 SSCD 的 64 bit 投影是可攻击的相似性打分器。正交投影、二值化、增加 CLIP 或更换 CRC 都无法给出抗 PGD 保证。公开全局 SSCD、配准后的局部证据、以及固定变换的一致性可作为三个可解释的验证信号，分别校准并消融。密钥保护发行身份和载荷完整性。若载荷放得下认证标签，按固定净内容位数比较开销。认证标签可以拦截载荷修改，原样移植的合法载荷仍要靠内容门拦截。Tripwire-WM 的 Table 5 应按 `PC on/off` 各自复核，同时报告整个系统接受率、报警率、索引存活率，以及存活后内容门的通过率。若要声称对自适应白盒有保证，需要对**完整接受规则**给出可计算的扰动证书和覆盖率。例如，得分为 \(s\)、阈值为 \(\tau\) 时，若能认证 \(\sup_{\|\delta\|_\infty\le\varepsilon}s(x+\delta)<\tau\)，才可对该样本宣称认证拒绝。只跑已发表的攻击协议时，胜利表述也应限于这些协议。 [SSCD 原论文](https://openaccess.thecvf.com/content/CVPR2022/html/Pizzi_A_Self-Supervised_Descriptor_for_Image_Copy_Detection_CVPR_2022_paper.html) · [Tripwire-WM 附录 E](https://arxiv.org/html/2611.25226v1#A5)

**Scrub 与 Reflect-0.5。** 最干净的起点是对一组固定、未写载荷的参考坐标，同时估计**有方向的对应**与**无方向的对应**。令 \(u=2F(g)-1\)，对归一化反演幅值得到 \(v=2F(|\hat z|/\hat\alpha)-1\)。理想无噪声下，genuine 给 \(v=u\)，Reflect-0.5 给等概率的 \(v=\pm u\)，Scrub 给独立 \(v\)。因此 \(\operatorname{Cov}(u,v)\) 和 \(\operatorname{Cov}(u^2,v^2)\) 的组合，在总体上分别是 \((+,+),(0,+),(0,0)\)。单一 \(T_{\rm pos}\) 容易漏掉“方向被打乱、折叠关系仍在”的反射。实际实现用独立坐标估计尺度，在固定参考坐标上计算这两个统计量，按合法畸变和反演质量校准二维报警区。验证真实裁剪、模糊和再生成后的尾部，保留 `Unverified`。有限样本与有重叠的分布无法保证零代价的 100% 报警，正确归因的报警率还受索引回收率上限约束。Tripwire-WM 的 `Scrub q` 还包含随机符号翻转，仓库 Exp 1 的 `scrub` 保留了反演符号，二者需分开标注。 [Tripwire-WM 表 4 与附录 C](https://arxiv.org/html/2611.25226v1#A3) · [Pilot 的扰动实现](experiments/orthogonal_magnitude_pilot_20261202/exp1_196_runner.py#L417)

**局部替换与裁剪。** 我会把 `4×16b + qmin` 保留为简单消融。Exp 1 的 Tail-Sparse 128 bit 臂中，`local20` 的平均 `qmin` 约为 `−0.139`，`erasing25` 约为 `−0.103`。两个均值无法证明可用的判决间隔。固定象限还会受裁剪平移、边界和局部场景纹理影响。部署上把**实例来源**和**可见区域完整性**定义成两项输出。局部验证先配准，再判断区域是否可见且有足够证据。可见且不匹配的区域计作完整性冲突，缺失或不可配准的区域计作未验证。报告面积加权覆盖率、替换检出、良性误警及弃权率。若产品要求任意遮挡 25% 后仍通过全图完整性，同一可见证据下就无法保证发现被遮住的替换。 [Exp 1 逐视图结果](experiments/orthogonal_magnitude_pilot_20261202/exp1_196_summary.json) · [SEAL 的局部篡改评估](https://openaccess.thecvf.com/content/ICCV2025/papers/Arabi_SEAL_Semantic_Aware_Image_Watermarking_ICCV_2025_paper.pdf)

## 5. 真实符号层、基线与验收

**主载体选 GS++，第二载体选消息型 PRC。** GS++ 按 Tripwire-WM 附录 A 接入，第一半用 PRC 携带不重复的 32 bit 发行索引，第二半用该索引派生的流保护发行方水印。验证入口只收图像和验证密钥。先反演、解索引，再验证第二半，成功后才重建 \(\hat\sigma\) 和对应幅值参考。PRC 复现需要确认发行端的编码随机性如何按论文恢复，普通 presence-only 解码器须单列。必须对比真索引、解码索引和错误索引三种情况。**GS-256 用于原生历史对照，保留 `BA > 181/256`。** 它的固定工作点不能代替 GS++ 的索引恢复和误报验证。CRC 通过、正确读回、错误索引、自然图误报、多用户误报分别报告。 [GS++ 原稿](https://arxiv.org/abs/2504.15026) · [Tripwire-WM 附录 A](https://arxiv.org/html/2611.25226v1#A1) · [PRC 原论文](https://arxiv.org/abs/2402.09370)

| 验收顺序 | 主对照 | 继续投入的条件 |
|---|---|---|
| **A. 先做盲解码** | Native GS++、Tripwire 全反射通道诊断、Tail-Sparse；分别测普通 VAE 编码加 DDIM 和论文原反演 | 真实端到端 clean 验收目标 ≥98%。相对原生匹配配置，建议预注册 clean 非劣效界 2 pp、逐类良性畸变 5 pp。索引、符号、ECC、内容分别记失败。若普通反演先把索引打掉，优先解决反演。 |
| **B. 验证幅值交换机制** | 同号相邻交换、远距离交换、Tail-Sparse、全反射、LF-Anchor、冻结的一种 DCT 锚定、历史 Commit-then-Steer | 先做 64 bit，再做等载荷 128 bit。匹配正确盲读回和扰动能量后，相邻交换须改善实例验证的绝对通过率或困难同提示词伪造接受率。单次生成加发行登记提供实际发行图参考的上限对照。 |
| **C. 做论文级比较** | Tripwire-WM 含 PC；原生 SemBind、SEAL、PGID-F、GS++；GS-256 和可复现的 IRIS v1 单列 | 先复现各自的原生工作点，再比较同自然图误报约束下的绝对合法通过率和匹配合法通过率后的伪造接受。建议主困难切片的伪造接受率单侧 95% 上界 ≤5%，且相对最强可比基线的配对降幅下界 ≥10 pp。若基线已处于地板，报告非劣效和速度或资源收益。 |
| **D. 验证速度与外推** | 同卡、同批量的 Tripwire-WM 完整验证、普通 DDIM，视可用模型加入 FARI | 报告单图 p50/p95、批吞吐、显存和实际模型权重，并保留盲验证工作点。普通 DDIM 若能以至少 2 倍速度满足非劣效，才有独立的速度贡献。COCO 和 SDP 分报，至少做一组 SDXL 确认。 |

Tripwire-WM 的 SSCD 替代臂应标为通道诊断或项目适配。未取得作者 \(H\) 与训练配置时，论文原结果可列作外部参照，不能据此声称完成端到端复现。PGID-F 按其任务定义和官方预算比较，SEAL 同时报原工作点和校准点。FARI 已有正式 ICLR 记录，应纳入任何“验证最快”的论证。 [Tripwire-WM 原稿](https://arxiv.org/html/2611.25226v1) · [SemBind 作者实现](https://github.com/XinZhang1999/SemBind) · [SEAL 正式论文](https://openaccess.thecvf.com/content/ICCV2025/html/Arabi_SEAL_Semantic_Aware_Image_Watermarking_ICCV_2025_paper.html) · [PGID 作者稿](https://arxiv.org/html/2605.09319v5) · [FARI 正式论文](https://openreview.net/pdf?id=YiGdNowqj6)

**威胁模型与数据冻结。** 发行不可检测性游戏允许自适应选 prompt，观察者只见发行图。防伪游戏允许对手持有合法发行图，知道模型、编码器和验证规则，密钥及私人发行记录留在验证侧。分别报告同模型代理、跨模型代理、公开编码器白盒和有限验证查询。用已发表协议跑真实 Imprint、Reprompt、幅值篡改、再生成与局部插入。对同提示词 Reprompt，预先定义何为不同实例，避免把同种子重放计为成功伪造。若没有可核实的公开自适应 donor 协议，把近邻 donor 面板标为困难内容匹配诊断。按源图和 prompt 分开发、校准、确认，确认集按源图做配对区间，候选和检查点也保留逐源全预算结果。建议确认阶段起步用 COCO 与 SDP 各至少 500 个独立来源。极低 FPR 单列理论假设和经验区间，零事件要把 95% 上界压到 \(10^{-6}\)，约需 300 万个独立经验试验。天然图、无水印生成图和多用户验证也应分开报告。 [Müller 等人的正式攻击协议](https://openaccess.thecvf.com/content/CVPR2025/html/Muller_Black-Box_Forgery_Attacks_on_Semantic_Watermarks_for_Diffusion_Models_CVPR_2025_paper.html) · [仓库评估规则](AGENTS.md)

**249 的执行顺序。** 当前项目规则暂停实验，以下排程供恢复授权后使用。服务器 `249` 只用空闲物理 GPU **4、5、7**，按当时 UUID 绑定，最多三卡并行。先用一张空闲卡做 A 的盲验证门槛。通过后，一张跑 B 的候选消融，一张复现原生基线与反演，一张在方案和阈值冻结后跑确认及已发表攻击协议。全部沿用完整的公开更新预算和隔离边界。本轮完成静态审查与方案设计，未启动计算。 [仓库服务器规则](AGENTS.md#server-and-compute)

**决定论文命运的比较只有一个。** 在真实 GS++、等净载荷、相同自然图误报约束和匹配的绝对合法通过率下，保局部均值的交换能否降低真实同提示词移植的接受率，同时保留发行分布证明。若能，再扩到局部完整性和白盒表格。若收益须依赖多步锚定才能出现，论文主张应转为有明确经验边界的鲁棒绑定，或者转向单次生成加发行登记。