# 字迹模型与评估

## 推理

用户的图像只在浏览器里解码。浅底深字经过局部背景归一化、长线去除、行投影和字符切分，再由用户校对。文字识别使用 [PaddleOCR PP-OCRv5 Mobile](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx)，图中文字定位使用[配套检测模型](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx)。识别置信度仅供校对参考。

**原字复用**。每次最多纳入 600 个字形，每个字最多保存五个版本。遇到采集过的文字，在这些版本里按种子选取。重复预览和导出使用同一套种子。

**基础字体选择**。最多从已确认的字形里均匀选取 64 个，以相同字符做配对。快速模式使用分区墨迹差异。勾选视觉模型后，将其中最多 16 个字拼成一张 224×224 样本表，与四组对应基础字形一起送进 [DINOv2 Base](https://huggingface.co/facebook/dinov2-base)。[量化 ONNX 版本](https://huggingface.co/Xenova/dinov2-base)提取全局和局部特征，余弦距离参与基础字形选择与样本加权。DINOv2 主干冻结，未上传用户数据做微调。

**生成未见汉字**。InkTwin FlowNet 是本项目训练的卷积网络，含 154,402 个可训练参数。输入为两张归一化的 48×48 单字图，输出为 6×6 网格的二维逆采样位移。浏览器聚合多个字的预测值，对极端位移限幅，再用带正则项的线性回归拟合个人参数。新字的 3×3 墨迹密度描述符会调整局部位移，最终按双线性采样和估计的笔画粗细绘制。它能改变局部比例和重心，不能创造基础字库中缺失的新笔顺或任意连笔。

## 训练

在项目根目录、Python 3.12 环境运行下列命令。已有权重 [public/flow.onnx](../public/flow.onnx) 可以直接用于前端。

```sh
python3 -m pip install -r ml/requirements.txt
python3 ml/fonts.py
python3 ml/prepare.py
python3 ml/train.py --steps 9000 --batch 96
python3 ml/export.py
```

支持 Apple MPS 和 CPU，具备 CUDA 环境时可加 `--device cuda`。训练缓存和 PyTorch 权重保存在 `.local/`。训练字体来源与固定版本见 [fonts.py](fonts.py)。每款抽取 3,400 个字，训练使用 11 款字体，另留清松手写体 7、9 做评估。同一字符可能出现在不同字体中。所有训练字形均来自公开字体。

预训练任务从原字形生成带位移、错切、非线性曲率、墨量变化与噪声的配对图像。以已知的合成位移为监督，使用 Smooth L1 损失。AdamW 优化器，OneCycle 学习率，随机种子 167。验证集也用于选择检查点，不是独立的真实用户测试集。不同计算设备可能得到略有差异的结果。

## 结果与限制

本次在 Apple M5 上训练 9,000 步。在 384 对合成验证图像上，归一化像素绝对误差的平均值如下。原始数字见 [metrics.json](metrics.json)。

| 方法 | 平均绝对误差，越低越好 |
| --- | ---: |
| 不进行变形 | 0.15785 |
| FlowNet 估计的变形 | 0.06088 |
| 已知合成变形 | 0.05872 |

预测网格的平均绝对偏差为 0.213 像素。ONNX 和 PyTorch 对三个批大小的输出最大绝对误差小于 0.000006。

这些指标只测量对已知几何变化的恢复能力，不能解释为笔迹相似度、OCR 准确率或真人认可率。个性化的未见汉字仍需要独立书写者、字符留出和盲测才能评价。
