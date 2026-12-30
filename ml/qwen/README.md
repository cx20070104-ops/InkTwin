# 从 16 个参考汉字学习个人笔画

[工作台](https://inktwin.lankydugong65.chatgpt.site/) · [训练轮次](results/rounds.json) · [独立字体评测](results/heldout.json) · [真人手写评测](results/writers.json) · [回到基础模型说明](../README.md)

在新字上判断像不像，首先要把它从参考字里拿掉。InkTwin 先按不同汉字划分学习、验证和最终自测样本。生成时允许直接使用用户写过的字。自测图片在把原字加入字形库**之前**生成，评测时不会把真实字形复制成预测结果。

## 哪个模型在运行

| 选择 | 实际计算 | 最少不同汉字 |
| --- | --- | ---: |
| 标准推断 | 浏览器中的 FlowNet 估计位移，Transfer 生成新字。样本少于 4 个时用正则化回归 | 1 |
| 笔画增强 | 蒸馏自 Qwen 教师的独立小编码器和共享解码器，126,899 个参数，507,596 字节 | 16 |
| 个人校准 | 浏览器在蒸馏结果上逐轮拟合笔宽、横纵比例、错切、倾斜与两轴位移共 7 个参数 | 32 |
| 本机增强 | Apple Silicon 本机运行 Qwen3-VL-4B、已训练的低秩适配器和字形解码器 | 16 |
| 个人微调 | 本机使用当前字迹在内存里继续更新 Qwen 的 151,552 个低秩参数 | 32 |

公网静态版提供前三项，无需账户、密钥或推理服务。若选择个人微调，48 个不同汉字依次分成 16 个参考、16 个训练、8 个逐轮验证和 8 个独立自测。最后一组仅在浏览器中使用。增强模式有 20 个不同汉字时也可自测。**公开字体样本和下面的公开研究数据均无法代表某个用户的真实书写习惯。**

本机服务仅监听 `127.0.0.1`，校验 Host、Origin、格式和尺寸。只传给同机进程 48×48 的字形块和少量数字，训练过程不需要原文档。服务每次从同一共享权重开始，微调结束后释放该次参数。手动选择保存时，当前站点的 IndexedDB 会记录字形、风格向量、校准参数、验证记录和自测图。不同来源和端口之间不共享档案。可在「管理字迹」删除。

## 文献如何影响方案

| 研究 | 对本项目的启发与取舍 |
| --- | --- |
| [FontDiffuser](https://arxiv.org/abs/2312.12142)、[MX-Font](https://arxiv.org/abs/2104.00887)、[Few-Shot Font Generation by Learning Fine-Grained Local Styles](https://arxiv.org/abs/2205.09965) | 同一笔画在不同部位需要不同修正。保留待写字的结构图，同时预测 6×6 的局部位移。额外的局部网络读取位置和邻域，避免对整字只做一种拉伸。没有训练去噪扩散主干。 |
| [SDT](https://arxiv.org/abs/2303.14736)、[DiffusionPen](https://arxiv.org/abs/2409.06065) | 分开回答“写什么字”和“谁来写”。同款字体的两组不同参考字组成正样本，各字体共用参考文字集合，降低从内容猜风格的机会。没有从静态照片恢复真实落笔顺序。 |
| [One-DM](https://arxiv.org/abs/2409.04004)、[CONSTANT](https://arxiv.org/abs/2603.07543)、[ALD-Font](https://arxiv.org/abs/2602.18874) | 检查边缘、局部结构和全局笔重的贡献。加入多尺度去均值余弦、边缘损失及局部校正对照。这里没有复刻原论文的量化码本或对比扩散训练。 |
| [LoRA](https://arxiv.org/abs/2106.09685)、[QLoRA](https://arxiv.org/abs/2305.14314) | 冻结大部分权重，在最后一层加入低秩增量。MLX 使用 4 位仿射量化，将最后一层的相关投影解量化后求导，量化和优化器实现与 NF4 QLoRA 有差别。 |
| [HWD](https://arxiv.org/abs/2310.20316)、[From Generation to Matching](https://arxiv.org/abs/2608.15812) | HWD 在专用书写编码器中比较平均特征向量的欧氏距离。这里的 DINOv2 余弦只是一项视觉参考。另做同字换人配对，防止把内容相同误当成风格相同。后一篇是单用户工程报告。 |

以上工作包含预印本。下表仅报告本项目自己运行的结果，不能和不同数据、分辨率、任务或评价网络下的论文分数直接比较。

## 训练与逐轮选择

[原始 Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 的 [MLX 4 位版本](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit) 固定到 `2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b`。基础权重 3,093,767,283 字节，下载时校验 SHA-256。Git 中仅包含[本项目增量和解码头](weights/)，基础模型另行下载。

1. 从 19 款公开字体中取 13 款和 2,833 个汉字做训练集。每个输入是一张 4×4 参考字表。40 组采样、13 款字体、两套不同文字，共 1,040 张表。成对样本共享同一组形变。每次训练用另外的字监督输出。
2. [encode.py](encode.py) 用 MLX 完成 24 层视觉、36 层语言前向。缓存最后一层选定位置的残差、注意力输出及对照状态。改变 LoRA 之前的计算保持冻结，可以复用缓存。无需每个优化步都重算前面几十层。
3. [network.py](network.py) 在语言块 35 的 `self_attn.o_proj` 和 `mlp.down_proj` 引入 rank 8、alpha 16 的 LoRA。两组 LoRA 共 151,552 个参数，连同读出头和局部解码器，选中教师一共优化 344,531 个参数。模型从参考字中提取 48 维风格，结合 Transfer 的初始位移、待写字形、笔重等生成新字。Qwen 负责风格编码，字形由图像解码器绘制。
4. [fit.py](fit.py) 每轮在 j6、long、j7 上生成 288 个验证字。相对 Transfer，墨迹分布、总墨量、双向前景距离、1−SSIM、1−DINO 余弦的相对误差权重依次为 32%、12%、24%、18%、14%，另加 OCR 退化惩罚。OCR 下降超过 1 个百分点、任一字体墨迹误差上升超过 3.5% 或笔画距离增加超过 3% 都触发回退。只有综合误差降低且通过约束才保留。
5. 每轮保留 `comparison.png`、`generated.npy`、`glyphs.csv`、`metrics.json` 和含优化器状态的 `model.pt`。下轮从最佳状态出发，按失败原因调整学习率、形变约束、边缘或墨量损失。连续 4 轮未改善即停。个人微调使用[更短的流程](personal.py)，每轮 8 步，最多 6 轮，按墨迹、笔画距离、SSIM 和墨量选择，连续两轮未改善即停。浏览器校准另用[有界坐标搜索](../../src/calibrate.ts)。
6. [distill.py](distill.py) 冻结教师的字形解码器，以真实目标字、教师风格向量和位移监督网页编码器。验证时师生风格向量余弦约 0.374，输出接近不代表中间表征一致。[重载一致性](weights/parity.json) 的 0.999989 是同一教师在两种实现上的数值核对，不能换算成字迹相似度。

| 实验 | 改动 | 完成轮数 | 每轮步数 | 选中轮次 |
| --- | --- | ---: | ---: | ---: |
| teacher01 | 初始笔宽 | 4 | 200 | 全部回退 |
| teacher02 | 笔宽校准 | 6 | 400 | 2 |
| frozen02 | 关闭低秩更新 | 5 | 400 | 1 |
| teacher03 | 配对对比和局部校正 | 9 | 500 | 5 |
| frozen03 | 相同配对设置，冻结 Qwen | 12 | 500 | 8 |
| teacher04 | 调整对比权重和学习率 | 7 | 600 | 3 |
| student03 | 蒸馏 teacher03 | 7 | 300 | 3 |

共 50 轮、22,000 步，16 轮被保留。涉及 Qwen 低秩参数更新的有 26 轮、11,900 步。其余为 17 轮冻结对照与 7 轮网页模型蒸馏。详见[逐轮决策和梯度](results/rounds.json)、[验证集汇总](results/selected-dev.json)和[验证图](results/selected-dev.jpg)。

## 独立字体测试

测试字体为 NaniFont、马善政、清松手写 9。各取两组 16 个参考字，预测共 128 个新字。128 个查询字排除了项目早期 Transfer、FlowNet 训练用字和浏览器基准字符，详见[字表](results/splits.json)和[划分脚本](corpus.py)。清松与另几款字体同系列，无法排除上游预训练曾使用相同内容。每个 48×48 字形按 12×12 个区域计算墨迹密度的平均绝对误差。SSIM 越高越好，前景距离越小越好。OCR 只测试可读性，目标字本身也会识别错误。

| 方法 | 墨迹误差 ↓ | SSIM ↑ | 笔画距离 ↓ | OCR 认对 / 384 |
| --- | ---: | ---: | ---: | ---: |
| 基础字体 | 0.103948 | 0.3272 | 0.7096 | 356 |
| Transfer | 0.092484 | 0.3774 | 0.5974 | 355 |
| 仅校正笔宽 | 0.090277 | 0.3849 | 0.5644 | 350 |
| 选中的 Qwen 教师 | 0.089833 | 0.3843 | 0.5594 | 354 |
| 同一教师推理时关闭 LoRA | 0.089821 | 0.3843 | 0.5593 | 354 |
| 从训练开始冻结 Qwen | 0.089813 | 0.3838 | 0.5606 | 353 |
| 网页蒸馏版 | 0.089571 | 0.3864 | 0.5556 | 351 |

相对 Transfer，教师的墨迹误差低 2.87%，272 字更接近，学生低 3.15%，271 字更接近。按相同字符成组做 5,000 次 bootstrap，误差差值的 95% 区间分别为 [−0.00326, −0.00205] 与 [−0.00348, −0.00234]。区间只描述这三款字体上换字造成的波动。关闭 LoRA 后结果几乎不变，这组实验**无法证明共享 LoRA 单独带来了稳定提升**。不少改善来自笔宽校准。

[留出字体对照图](results/heldout.jpg) · [含关掉风格与错配风格的原始结果](results/heldout.json) · [112 像素浏览器复测](results/browser-112.json)

## 真实手写压力测试

仅为非商业研究，在 [STUSTEECS Chinese MNIST](https://huggingface.co/datasets/AlienKevin/STUSTEECS_Chinese_MNIST) 测试文件内选 6 个书写者编号，每个编号分 4 次，每次取 16 个参考、16 个训练、8 个验证、64 个独立查询。临时个人适配共 82 轮，24 次任务中 21 次保留更新。总计 1,536 个查询字形，其中 1,307 个字符编码曾用于 Transfer 通用训练。测试书写者的查询图片没有进入本次参考、训练或选轮流程。40 字对照让标准版和蒸馏版直接使用等量参考信息。

| 方法 | 墨迹误差 ↓ | OCR 认对 / 1,536 | 同字跨人配对正确 / 227 |
| --- | ---: | ---: | ---: |
| Transfer 16 字 | 0.083397 | 1,235 | 142 |
| 共享 Qwen | 0.074167 | 1,219 | 143 |
| Qwen 个人微调 | 0.070133 | 1,200 | 148 |
| 蒸馏版 16 字 | 0.069793 | 1,199 | 147 |
| Transfer 40 字 | 0.083339 | 1,236 | 148 |
| 蒸馏版 40 字 | 0.069559 | 1,195 | 147 |

个人微调与共享教师相比，平均墨迹误差下降 5.44%，1,037 个字改善、192 个持平，6 组平均值均下降，OCR 少认对 19 个字。仅按墨迹误差排序会奖励浅色甚至空白图，纯白图在这批样本上的误差只有 0.061085。为此另选 185 个同字、227 对不同书写者，用去均值的局部笔形余弦比较正确配对和交换配对。个人微调比共享教师多配对正确 5 次，与等量样本的 Transfer 持平。**这不是身份识别结果，也不能推算“像本人百分之几”。** 还需要更多独立书写者和人工盲测。

数据版本 `e844da9b320285a407ea06cc0f42f03bba31c404`，许可 CC BY-NC 4.0。只发布[汇总统计](results/writers.json)，未将真人样本或从中临时微调的参数打包进产品。The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.

## 在 Apple Silicon 上运行已训练的教师

已验证环境为 M5、16 GB 统一内存、CPython 3.12 和 Node 24。先完成[前端依赖安装](../../README.md)。若在不支持符号链接的移动盘上工作，可用 `python3.12 -m venv --copies .local/venv`。本项目只调用 MLX-VLM 和 MLX-LM 的部分模块，分两次安装依赖。

```sh
mkdir -p .local/tmp .local/cache
export TMPDIR="$PWD/.local/tmp/" XDG_CACHE_HOME="$PWD/.local/cache"
export HF_HOME="$PWD/.local/cache/hf" TORCH_HOME="$PWD/.local/cache/torch"
export PIP_CACHE_DIR="$PWD/.local/cache/pip" PYTHONPYCACHEPREFIX="$PWD/.local/cache/pycache"
python3.12 -m venv --copies .local/venv
source .local/venv/bin/activate
python -m pip install -r ml/qwen/requirements.txt
python -m pip install --no-deps mlx-vlm==0.8.6 mlx-lm==0.32.2
npm run build
python ml/qwen/fetch.py
zsh scripts/launch-qwen.command
```

脚本从 `dist/` 提供服务，地址为 `http://127.0.0.1:18129/`，按 Control + C 结束。初始化需读取数 GB 权重，首次启动还会准备最后一层缓存。模型在本机离线加载。公开网站直接使用 [refine-v1.bin](../../public/refine-v1.bin)，不需要安装 Python 或 Qwen。

## 从头复核实验

以下命令适用于新的工作目录，需先完成上述依赖与资源安装。已存在的同名训练目录受到保护。新结果会受硬件、库版本和浮点运算影响。重新发布前需单独检查验证集，避免反复用最终测试集选参数。

```sh
npm run assets
python ml/fonts.py
python ml/paired.py
python ml/qwen/fetch.py
python ml/qwen/corpus.py
python ml/qwen/encode.py
python ml/qwen/episodes.py
python ml/qwen/encode.py --split train --paired
python ml/qwen/episodes.py --split train --paired
python ml/qwen/fit.py --run teacher01 --uncalibrated
python ml/qwen/fit.py --run teacher02 --steps 400 --rounds 10 --batch 8 --lr .00085
python ml/qwen/fit.py --run frozen02 --steps 400 --rounds 10 --batch 8 --lr .00085 --frozen
python ml/qwen/fit.py --run teacher03 --paired --local --steps 500 --rounds 12 --batch 12 --queries 10 --lr .0009 --lora-scale .14
python ml/qwen/fit.py --run frozen03 --paired --local --steps 500 --rounds 12 --batch 12 --queries 10 --lr .0009 --lora-scale .14 --frozen
python ml/qwen/fit.py --run teacher04 --paired --local --steps 600 --rounds 10 --batch 16 --queries 12 --lr .0007 --lora-scale .32 --contrast .006
python ml/qwen/fit.py --run student03 --distill teacher03 --paired --steps 300 --rounds 10 --batch 16 --queries 6 --lr .0015
python ml/qwen/evaluate.py --name selected-dev --teachers teacher03 frozen03 teacher02 frozen02 teacher04 --student student03
python ml/qwen/encode.py --split test
python ml/qwen/episodes.py --split test
python ml/qwen/evaluate.py --name heldout --split test --teachers teacher03 frozen03 --student student03
python ml/qwen/native.py --export teacher03 --verify
python ml/qwen/pack.py --student student03
python ml/qwen/collect.py
python ml/qwen/report.py
python ml/qwen/test_training.py
npm test
```

非商业真人复核是可选实验。取得对应许可后，将指定版本的 `stusteecs_test.parquet` 放入 `.local/qwen/independent/`，另装 `pyarrow==27.0.0`，运行 `python ml/qwen/writers.py --controls --output .local/qwen/independent/controls.json`。脚本先校验哈希。实验设置与产品推理有栅格化、笔宽估计及可选 DINO 特征方面的差异。
