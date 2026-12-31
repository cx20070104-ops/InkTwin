# InkTwin 下一代手写生成：研究与方案

> 目标：仅给少量本人字迹（≤48 个汉字 / 数理符号），推断并生成其余汉字与数学符号，笔迹**自然且贴近用户本人**。
> 现状问题：当前小模型（FlowNet/Transfer 48 维风格向量 + 4–7 参数校准、31K 符号笔形网络、Qwen3-VL LoRA）生成结果"太不像"用户。
> 本文综合 2022–2026 文献与开源项目调研，给出可执行的技术路线与分阶段训练计划（待启智 OpenI 恢复后在 A100 上训练，并保留浏览器蒸馏路径）。

## 1. 现状诊断：为什么"太不像"

对照文献，当前效果不足主要有三个根因：

1. **风格条件只学了低频全局风格**（倾斜、长宽比、粗细），缺高频局部细节（笔画曲率、顿笔、收笔、连笔）。SDT（CVPR 2023）明确指出这是"只学全局风格不像真人"的关键。
2. **内容与风格在低维 latent 里未解耦** → 结果是"结构对但风格被平均化"。
3. **位图生成 + 参数形变的两段式**会丢失笔序与压力，导致不像真人笔迹（现方案本质是"选一个接近的手写字体 + 少量形变"）。

## 2. 技术路线选择：轨迹级（online）为主

| 路线 | 代表 | 输出 | 优点 | 缺点 |
| --- | --- | --- | --- | --- |
| 图像级 offline | FontDiffuser、CalliGAN、HWT、FontTransformer | 位图 | one-shot 成熟、字形结构好 | 丢笔序/压力；图→矢量两步；对个人硬笔手写质感偏弱 |
| **轨迹级 online** | ChiroDiff、Diff-Writer、SDT、DiffInk | 笔画点序列/墨迹 | 天然带笔序/压力，可编辑，最贴近真人 | 数据/训练更复杂 |

**结论：以轨迹级（online）为主**，因为它与 InkTwin"生成可直接书写/编辑的墨迹"目标一致；图像级仅作快速单字形演示补充。

## 3. 候选架构

### 主线 B：Latent Diffusion Transformer（DiT，质量上限最高）

- **中文整行**：复刻 [DiffInk](https://arxiv.org/abs/2509.23624)（InkVAE 序列 VAE + InkDiT latent diffusion transformer；条件 = 目标文本 + 参考风格）。
- **公式**：参考 [DiffMath](https://arxiv.org/abs/2606.19939)（RelAST 结构三元组 + MathVAE + MathDiT；结构感知、保上下标/分式/布局）。
- 二者同源（Lianwen Jin 组），可**统一"风格参考注入"模块**，同时覆盖中文 + 公式。
- 匹配"等 A100 再训大模型"的计划。

### 风格模块 E：SDT 两级风格解耦

- [SDT](https://github.com/dailenson/SDT)（CVPR 2023，MIT）把风格拆为 **writer 级（低频：整体倾斜/长宽比）+ character 级（高频：笔画曲率/长度细节）**，用互补对比目标分别提取"参考样本共性"与"单样本细节"。
- 作为 A/B 的风格编码前端，直接解决"太不像"的核心病根。

### 浏览器蒸馏 A：小参数 Flow Matching / Rectified Flow

- 条件 = 目标字符/符号 + 风格参考序列；训 3–10M 参数模型，再用 Rectified Flow 蒸馏到 ≤8 步。
- 依据：[premithk/handwriting-flow-matching](https://github.com/premithk/handwriting-flow-matching)（3.43M 参数、1524 张本人笔记 crop、M1 Pro 45 分钟训出可用手写）；`nisaba-relief` 的 Stage-3 Rectified Flow 少步蒸馏。
- 作为浏览器端最终部署目标。

### 数据管线 D：PenGPT / InkSight（快速造"个人风格"数据）

- [InkSight](https://arxiv.org/abs/2402.05804)（Google，TMLR 2024）：VLM 把照片手写"去渲染"成数字墨迹轨迹（重建已写好的字，不是生成新字）——用于把用户扫描字迹转成**可训练的轨迹**。
- PenGPT 配方：VLM 读字/筛页 + InkSight derendering + 冻结模型拟合风格向量 + 训小型自回归模型，8 个最清晰字即可拟合风格。
- 用于原型验证 + 采集个人风格数据。

### 快速演示 C：FontDiffuser one-shot

- [FontDiffuser](https://github.com/yeungchenwa/FontDiffuser)（AAAI 2024）：单张参考图 one-shot 字形风格迁移，中文/符号质量高，代码权重全公开。**许可为非商用研究（商用需联系作者）**，仅作 demo/字形库，不入最终产品。

## 4. 数据

| 数据 | 用途 | 许可 |
| --- | --- | --- |
| CASIA-OLHWDB | 中文在线手写（SDT/Diff-Writer 训练） | 使用协议，商用需单独确认 |
| [MathWriting](https://arxiv.org/abs/2404.10690) | 23 万人工 + 40 万合成在线公式（含 LaTeX） | CC BY 4.0 |
| CROHME | 公式符号级（较早） | 竞赛数据 |
| 个人轨迹（自采） | 少样本微调/风格注入 | 本人授权 |

## 5. 评测指标组合

- **迭代（日常）**：CER/识别 ExpRate（保证"对"）+ Style Score / Writer 识别一致（保证"像"）+ 轨迹 DTW（笔形动态）。
- **里程碑（验收）**：DSSIM/LPIPS + **母语者盲选**（真伪区分率接近随机、p>0.05，如 CalliPaint 30 人盲测 0.95 识别准确率；InkSight 用 87%/67% "有效描摹/像人写"）。
- 注意：FID/LPIPS 是分布级，对"单个用户贴合度"不敏感；OCR 一致率只保证"对"不保证"像"。

## 6. 分阶段训练计划

- **阶段 0（启智恢复前，本机 M5）**：
  1. 搭个人轨迹数据管线（InkSight derendering + 48 字/96 符号采集）。
  2. 用 handwriting-flow-matching（3.43M）做可行性验证：个人轨迹 → 小 Flow Matching 模型。
  3. FontDiffuser one-shot 出可演示单字形。
  4. 备好 DiT（DiffInk/DiffMath）训练代码与数据，等 A100。
- **阶段 1（启智 A100，预算 ≤180 算力积分）**：DiT 主训练；预训练用 CASIA/MathWriting，再用个人少样本微调（冻结基座 + LoRA/适配器，遵守交接文档的停机与审计约定）。
- **阶段 2**：Rectified Flow 蒸馏到 ≤8 步，浏览器 ONNX/WASM 部署。
- **阶段 3**：一次性留出评测（本人样本盲测 + 母语者盲选），不达标保留旧模型。

## 7. 可借鉴开源项目速查（许可证已核实）

| 项目 | 类型 | 许可 | 用途 |
| --- | --- | --- | --- |
| [dailenson/SDT](https://github.com/dailenson/SDT) | 中文在线手写轨迹（Transformer） | MIT | **首选中文基座**（可微调逼近个人） |
| [Feynman724/holograph](https://github.com/Feynman724/holograph) | SDT 写中文 + MathWriting 写符号，LaTeX→手写 PDF | MIT | 端到端参考实现，可拆解 |
| [premithk/handwriting-flow-matching](https://github.com/premithk/handwriting-flow-matching) | 3.43M 条件流匹配 | 需核实 | 浏览器蒸馏范式 |
| [google MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) | 公式数据集 | CC BY 4.0 | 公式训练数据 |
| [clovaai/fewshot-font-generation](https://github.com/clovaai/fewshot-font-generation)（LF-Font/MX-Font） | 4 字形→全字库 | MIT | 真·少样本（位图、工程重） |
| [dailenson/DiffBrush](https://github.com/dailenson/DiffBrush) | 整行手写生成 | MIT | 整行排版/连笔自然度 |
| [yeungchenwa/FontDiffuser](https://github.com/yeungchenwa/FontDiffuser) | one-shot 字体迁移 | **非商用研究** | 仅 demo |
| [kaonashi-tyc/zi2zi](https://github.com/kaonashi-tyc/zi2zi) | 中文风格迁移 GAN | Apache-2.0 | 经典（需整字库） |
| sjvasquez/handwriting-synthesis + calligrapher.ai | 英文轨迹 RNN（浏览器 ONNX） | **无 LICENSE** | 小模型浏览器范式（许可谨慎） |
| thaines/helit（MyTextInYourHandwriting） | 少样本英文轨迹 | AGPL-3.0 | 思路参考（商用受限） |

## 8. 落地清单

- [ ] 阶段 0：InkSight/PenGPT 个人轨迹数据管线跑通
- [ ] 阶段 0：handwriting-flow-matching 个人风格可行性验证（本机）
- [ ] 阶段 0：FontDiffuser one-shot 演示
- [ ] 阶段 1：DiT（DiffInk 中文 + DiffMath 公式）训练代码与数据就绪，待 A100
- [ ] 阶段 1：A100 预训练 + 个人少样本微调
- [ ] 阶段 2：Rectified Flow 蒸馏 + 浏览器部署
- [ ] 阶段 3：一次性留出评测 + 母语者盲选

## 9. 结论一句话

以 **DiT（DiffInk 中文整行 + DiffMath 公式）为 A100 主攻**，**SDT 两级风格解耦为风格模块**，**小参数 Flow Matching 为浏览器蒸馏目标**，**PenGPT/InkSight 做个人风格数据管线**，**FontDiffuser 做快速单字形演示**——这是 2025–2026 已公开验证的 SOTA 组合，且许可证基本宽松（除 FontDiffuser/MyTextInYourHandwriting 需注意）。
