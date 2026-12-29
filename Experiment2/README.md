# 实验二　本地多模态文献与图像管理助手

[实验报告（PDF）](钱礼欣-实验二.pdf) · [Word 版](钱礼欣-实验二.docx) · [项目源码](local_multimodal_assistant/) · [测试记录](check.12/)

从仓库根目录执行 `cd Experiment2/local_multimodal_assistant`。如果终端已在 `Experiment2` 下，执行 `cd local_multimodal_assistant`。后续命令均在此目录运行。

通过 `main.py` 为本地 PDF 和图片建立索引。可以用中文检索英文论文、查看命中的原文片段、按指定主题归档论文，也可以用自然语言搜索图片并预览结果。模型在本机运行。

## 环境与数据

本次测试使用 Linux、Python 3.10、PyTorch 2.7.1、Transformers 5.12 和 CPU。在包含 `main.py` 的目录下运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_data.py --out ../test_data
```

单元测试使用模拟编码器，检查文件操作和索引同步。下载脚本按课程附录获取论文和 COCO128，可用 `--papers-only` 或 `--images-only` 单独下载。已有数据可跳过下载，将 PDF 和图片分别放入 `../test_data/papers` 和 `../test_data/coco128_images`。首次使用模型需要下载权重或提供本地模型。

## 建库与检索

```bash
python main.py index_papers ../test_data/papers --store ./db
python main.py index_images ../test_data/coco128_images --store ./db
python main.py search_paper "自注意力机制" --top-k 5 --store ./db
python main.py search_paper "残差连接与深层图像识别网络" --top-k 5 --store ./db
python main.py search_paper "自注意力机制" --top-k 5 --files-only --store ./db
python main.py search_image "一只狗" --top-k 3 --show --store ./db
```

- 论文和图片的向量、路径分别保存为 NumPy 数组和 JSON 元数据，可共用一个索引目录。检索时沿用建库的 `--store`。省略时使用 `MULTIMODAL_ASSISTANT_HOME` 或用户主目录下的 `.cache/multimodal_assistant`。
- 两种检索默认返回前 5 项。`--files-only` 仅输出路径。论文检索还可显示综合排序分和命中块的前 360 个字符。
- 图片检索的 `--show` 会覆盖索引目录中的 `image_preview.png`，并尝试在 VS Code 或桌面看图程序中打开。远程环境可直接打开输出路径。`--show` 与 `--files-only` 不能同时使用。

## 单篇分类与批量整理

归档默认会移动文件。以下示例使用 Linux 的 Bash，先将论文复制到新的 `library` 目录。若该目录已经存在，请先换一个空目录。单篇测试后，批量命令将保留已归档的 ResNet，处理其余论文。

```bash
topics="CV,NLP,RL,Multimodal Learning,Generative Models,Embodied AI"
cp -r ../test_data/papers ./library
python main.py add_paper ./library/resnet.pdf --topics "$topics" --store ./demo_db
python main.py organize_papers ./library --topics "$topics" --store ./demo_db
python main.py search_paper "残差连接与深层图像识别网络" --files-only --store ./demo_db
```

单篇添加可用 `--library DIR` 设置归档根目录。两个归档命令都支持 `--copy` 保留源文件，目标重名时自动编号。批量命令递归扫描 PDF，默认保留归档根目录下已有主题文件夹内的论文。如需重新判断全部论文，执行：

```bash
python main.py organize_papers ./library --topics "$topics" --store ./demo_db --reclassify
```

归档只同步本次指定的索引。已索引的文件在批量移动后可复用原向量，未索引的文件需补建向量。若手动修改文件、更换编码器或迁移到新机器，请重新建库。重新建库会替换该索引目录中对应类型的全部记录。

## 实现与配置

| 模块 | 实现 |
| --- | --- |
| PDF 解析 | PyMuPDF 提取 PDF 文本，按空白分词，每块最多 150 词，相邻块重叠 60 词。扫描件暂不支持 OCR |
| 文本编码 | 默认使用 `intfloat/multilingual-e5-small`，可用 `TEXT_MODEL` 指定模型或本地目录 |
| 图文匹配 | Chinese-CLIP ViT-B-16 将图片与查询映射到同一空间，按余弦相似度排序。用 `CN_CLIP_HOME` 指定权重目录 |
| 可选模型 | 设置 `IMAGE_BACKEND=transformers` 和 `CLIP_MODEL` 可使用英文 CLIP。设置 `LLM_MODEL` 可尝试本地指令模型分类，以下测试使用默认分类器 |

**论文排序**　每块的查询余弦分减去两条通用研究查询平均余弦分的 65%。预览疑似致谢、引文或数字密集内容时再减 0.08。论文得分取最高块的 60% 加前三块均分的 40%。排序分用于同次查询内比较，公式密集的正文也可能被降权。

**主题分类**　将 CV、NLP、RL 展开为英文全称。对开头四块及正文均匀抽样块进行编码，增加开头内容的权重。若候选主题均来自示例中的六类，在语义分上加入 `0.045 × ln(1 + 领域词频 + 4 × 开头2500字符内词频)`。其他主题组合仅使用语义匹配。分类得分可能超过 1，不能解释为概率。跨领域论文只归入一个主题，建议人工核对。

## 实验演示

以下截图来自本次课程测试。截图中的 `full_db` 用于原始论文和图片，`single_db` 用于单篇副本，`classify6_db` 用于 50 篇论文的批量归档。上面的复现示例简化了目录名称。

### 论文检索

50 篇论文共生成 9664 个文本块。查询“自注意力机制”和“残差连接与深层图像识别网络”时，Transformer 和 ResNet 分别排在首位。

![论文索引建立](local_multimodal_assistant/screenshots/image1.png)
![自注意力机制检索结果](local_multimodal_assistant/screenshots/image2.png)
![残差连接检索结果](local_multimodal_assistant/screenshots/image3.png)
![仅输出文件路径](local_multimodal_assistant/screenshots/image4.png)

### 分类与归档

单篇测试中，ResNet 被归入 CV，综合得分为 0.9792。对已有分类的 50 篇副本重新分类后，35 篇移动，15 篇保留。再次搜索可看到 ResNet 更新后的路径。

| 计算机视觉 | 自然语言处理 | 强化学习 | 多模态学习 | 生成模型 | 具身智能 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 10 | 4 | 8 | 10 | 6 |

![单篇分类测试](local_multimodal_assistant/screenshots/image6.png)
![批量整理记录](local_multimodal_assistant/screenshots/image8.png)
![六分类结果](local_multimodal_assistant/screenshots/image9.png)
![归档后的文件路径](local_multimodal_assistant/screenshots/image10.png)

### 以文搜图

在 128 张图片中分别检索“一只狗”“一只猫”和“城市街道上的汽车”。最后一组的第三张图片是车顶上的猫，画面缺少明显的街道场景，说明模型有时只能匹配组合描述中的部分条件。

![图片索引](local_multimodal_assistant/screenshots/image11.png)
![第一组图像检索](local_multimodal_assistant/screenshots/image13.png)
![第二组图像检索](local_multimodal_assistant/screenshots/image15.png)
![城市街道上的汽车](local_multimodal_assistant/screenshots/image17.png)
