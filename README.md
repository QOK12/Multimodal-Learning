# 多模态学习课程实验

姓名：钱礼欣
学号：26110158

本仓库收录两次课程实验。实验一利用图像与类别文本的匹配程度检测错标样本，实验二将语义检索应用于本地论文和图片管理。

| 实验 | 运行说明 | 实验报告 | 主要结果 |
| --- | --- | --- | --- |
| 实验一 · 基于 CLIP 的噪声标签检测 | [环境与运行步骤](Experiment1/README.md) | [PDF](Experiment1/钱礼欣-实验一.pdf) · [Word](Experiment1/钱礼欣-实验一.docx) | [50 条修正记录](Experiment1/noisy_labels.json) |
| 实验二 · 本地多模态文献与图像管理助手 | [命令与运行截图](Experiment2/local_multimodal_assistant/README.md) | [PDF](Experiment2/钱礼欣-实验二.pdf) · [Word](Experiment2/钱礼欣-实验二.docx) | [六分类归档结果](Experiment2/check.12/papers6/) |

## 实验一　噪声标签检测

使用预训练 CLIP ViT-B/16 对 [441 张图片](Experiment1/Experiment1_Image/) 和 97 个候选类别进行匹配。将最佳备选类别与原标注的余弦相似度之差作为异常分数，按题目给定的错标数量选取前 50 张。

检测阶段仅使用图片和类别文本。复核阶段按文件名中的类别编号分组，50 张候选中有 49 张的模型首选类别与组内最高票标签一致。人工查看剩余一张图片后，将预测类别从 `kimono` 修正为 `shoji`。这一致数用于交叉核验，不能替代独立标准答案下的准确率。

从仓库根目录出发，按实验一说明安装依赖后运行：

```bash
cd Experiment1
python detect.py --model openai/clip-vit-base-patch16
python review.py
```

也可直接查看 [全部异常分数](Experiment1/clip_scores.json)、[模型原始预测](Experiment1/clip_top50.json) 和 [复核明细](Experiment1/review.json)。重新运行会覆盖同名结果文件。

## 实验二　文献与图像管理

项目入口为 [main.py](Experiment2/local_multimodal_assistant/main.py)。论文部分使用多语言 E5 支持中文检索英文论文、返回原文片段、单篇分类和批量归档。图片部分使用 Chinese-CLIP 支持以文搜图和结果预览。

本次测试对 [50 篇论文](Experiment2/test_data/papers/) 建立了 9664 个文本块的索引，并对 [128 张图片](Experiment2/test_data/coco128_images/) 建立了图像索引。论文副本按计算机视觉、自然语言处理、强化学习、多模态学习、生成模型和具身智能六个主题归档。

### 在本机复现检索

在仓库根目录新开终端，使用 Python 3.10 环境执行以下命令。首次运行需要下载模型权重，或按实验二说明指定本地模型。

```bash
cd Experiment2/local_multimodal_assistant
python -m pip install -r requirements.txt
python main.py index_papers ../test_data/papers --store ./db
python main.py index_images ../test_data/coco128_images --store ./db
python main.py search_paper "自注意力机制" --top-k 5 --store ./db
python main.py search_image "一只狗" --top-k 3 --show --store ./db
```

### 数据与测试记录

- [test_data](Experiment2/test_data/) 保存原始论文和图片。分类整理默认移动文件，复现实验时请使用副本，具体命令见[单篇分类与批量整理](Experiment2/local_multimodal_assistant/README.md#单篇分类与批量整理)。
- [check.12](Experiment2/check.12/) 保存本次测试的副本和索引。`full_db` 对应原始论文与图片，`single_test` 对应单篇分类，`papers6` 和 `classify6_db` 对应最终六分类结果。其余目录包含前期小样本测试和未完成的三分类测试。
- 索引元数据记录的是实验机器上的绝对路径。换到其他机器后，请按上述命令在本机重新建库。图片预览保存为 `db/image_preview.png`。
