# 数据来源与引用

本项目独立整理了数据准备、推理、评测和训练接口。请在使用原论文的方法、代码、模型和数据时分别注明相应来源。

## 方法与依赖

- Run Shao、Ziyu Li、Zhaoyang Zhang 等，[Asking like Socrates: Socrates Helps VLMs Understand Remote Sensing Images](https://arxiv.org/abs/2511.22396v2)。[文献数据](../data/literature.json) 摘自表 1、表 3、表 4 和表 5。差值通过本仓库的 `benchmarks.py` 计算。
- [GeoX-Lab/Asking_like_Socrates](https://github.com/GeoX-Lab/Asking_like_Socrates/tree/43b46ee89fb5e28537ca486fd9855033abdfdc70) 提供 SocraticAgent、定制的 LLaMA-Factory 和 EasyR1。训练指南固定上述提交，各框架依其原有条款使用。本仓库的 `upstream/` 是对接这些框架的脚本。
- 监督训练的起点为 [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)。随附的推理记录来自 [ShaoRun/RS-EoT-7B](https://huggingface.co/ShaoRun/RS-EoT-7B/tree/533a0eb7bc1976a16f1cd6f77f77d648db85dab8)。[模型文件清单](../data/model_files.json) 记录文件长度与上游摘要，权重按需从原作者处获取。

## 数据

| 来源 | 使用方式及改动 |
| --- | --- |
| Shao 等，[RS-EoT-4K](https://huggingface.co/datasets/ShaoRun/RS-EoT-4K/tree/e2b016e75bda2921a3ed546a24d89b6a64af0ef9) | [示例目录](../data/sample_sft) 仅保留第 0 行，问题与回答转为消息列表，影像重新编码为 JPEG。完整转换过程见 `prepare_sft.py`。原数据卡标注 [Apache-2.0](../data/APACHE-2.0.txt)。 |
| Xiang Li、Jian Ding、Mohamed Elhoseiny，[VRSBench](https://huggingface.co/datasets/xiang709/VRSBench) | 10 条示例问题见 [SocraticAgent 演示数据](https://github.com/GeoX-Lab/Asking_like_Socrates/tree/43b46ee89fb5e28537ca486fd9855033abdfdc70/SocraticAgent/demo_data)。影像来自 DOTA-v2 与 DIOR，脚本按原文件下载。选取问答与指代表达，整理提示语、中文标签和 0–1000 范围的标注。数据卡顶部和正文标注不同，请按正文的 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 署名并用于非商业用途。 |
| Sylvain Lobry、Diego Marcos、Jesse Murray、Devis Tuia，[RSVQA-HR](https://zenodo.org/records/6344367) | [道路多选题](../data/grpo/roads.json) 与 [同图问答](../data/grpo/same_image.json) 选取并重排部分标注，用于讲解多选题重构和奖励。未分发两张原图。数据来源使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。 |

[多轮交互记录](../data/demo/trajectories.json) 用于离线重放筛选过程。[GRPO 算例](../data/grpo/worked_examples.json) 中的候选答案和词元概率是演算输入。[模型输出](../examples/predictions.json) 和 [前向损失](../examples/sft_forward.json) 来自单卡运行。上述三类结果各有用途，不应合并为同一组实验指标。

`data/APACHE-2.0.txt` 随相应第三方样例提供。它的适用范围不自动扩展至其他数据、训练框架或本仓库的独立代码。
