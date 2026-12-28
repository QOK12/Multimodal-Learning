# 实验一　基于 CLIP 的噪声标签检测

使用预训练 CLIP ViT-B/16 对 441 张图片进行零样本分类，从 97 个候选类别中寻找与图片更匹配的标签。题目给定有 50 张错标图片，最终提交文件为 [noisy_labels.json](noisy_labels.json)。

## 输入与输出

图片位于 `Experiment1_Image/`。标注文件 `experiment_1_infos.json` 中每条记录使用 `filename` 和 `annotation_cls`。例如：

```json
{"filename": "n01843065_3425.JPEG", "annotation_cls": "jacamar"}
```

输出为包含 50 个对象的 JSON 数组。每个对象用 `image_name` 保存原文件名，用 `label` 保存修正后的英文类别，保留数据集中的同义词。

## 运行

在本目录下使用 Python 3.10 环境。实验在 CPU 上运行，使用 PyTorch 2.7.1 和 Transformers 5.12.0。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 transformers==5.12.0 pillow
python detect.py --model openai/clip-vit-base-patch16
python review.py
```

首次运行需下载模型。已有本地权重时，将 `--model` 后的名称换成包含模型、分词器和图像处理器配置的目录。运行会覆盖同名结果文件，保留原图及输入标注。

## 检测与复核

1. 将每个类别填入三条英文提示词。分别对文本向量做 L2 归一化，取平均后再归一化。归一化图像向量与类别向量的点积为余弦相似度。
2. 用其他类别中的最高相似度减去原标注相似度，按差值降序排列。分数越高，改标依据越强。全部排序保存在 `clip_scores.json`，前 50 张的模型预测保存在 `clip_top50.json`。
3. 检测排序完成后，按文件名下划线前的编号分组，以组内得票最多的原标注复核结果。复核明细见 `review.json`。这一步依赖本数据集的命名规律和组内标注质量。

本次有 66 张图片的分数为正，第 50、51 名分别为 0.09795 和 0.03953。前 50 张与组内异标样本集合一致，其中 49 张的首选类别与分组结果相同。人工查看 [第 50 张图片](Experiment1_Image/n04201297_759.JPEG) 后，根据格栅屏风的外观及分组结果，将模型预测的 `kimono` 改为 `shoji`。

`review.py` 已记录该处人工修正，并检查本次数据的数量和分组关系。更换数据集时需重新确定候选数量和复核规则。由于缺少独立标准答案，49/50 仅表示两种判断的一致程度。
