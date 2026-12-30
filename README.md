# RS-EoT Reproduction · 遥感图像中的苏格拉底式提问

**同一张遥感图像里有多个储罐。把问题从“右侧中部最大的储罐”改成“下方最靠左的储罐”，模型能跟着描述移动预测框吗？** 本项目用这类同图对照实验，展示视觉证据如何进入思维链，以及如何评估定位与问答结果。

基于 Shao 等的 [Asking like Socrates](https://arxiv.org/abs/2511.22396v2) 和 [GeoX-Lab 官方代码](https://github.com/GeoX-Lab/Asking_like_Socrates) 整理的独立复现项目。这里提供可重放的交互记录、数据转换、训练接口、单卡推理、逐题评分和本地可视化报告。

[快速开始](#快速开始) · [单卡推理](#单卡推理) · [完整训练指南](docs/training.md) · [示例结果](#示例结果) · [数据与引用](docs/sources.md)

| 想做什么 | 所需环境 | 从哪里开始 |
| --- | --- | --- |
| 看示例、复算指标 | Python 3.12、Pillow，首次获取约 4.8 MB 影像 | `python prepare_demo.py` → `python run.py` |
| 自己运行 RS-EoT-7B | NVIDIA 显卡、PyTorch CUDA、约 16.6 GB 权重 | [单卡推理](#单卡推理) |
| 构建完整思维链数据 | 约 2.19 GB Parquet 和约 245 MB 转换结果 | [准备 RS-EoT-4K](#准备-rs-eot-4k) |
| 从基座模型开始训练 | Linux 多卡、定制 LLaMA-Factory 和 EasyR1、分阶段训练集 | [环境、数据格式和完整命令](docs/training.md) |

## 快速开始

安装 Python 3.12 和 Git 后，克隆仓库。使用 GitHub 的 **Download ZIP** 时，直接在解压后的项目根目录打开终端。

~~~bash
git clone https://github.com/qyf2/RS-EoT-Reproduction.git
cd RS-EoT-Reproduction
~~~

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_demo.py
.\.venv\Scripts\python.exe run.py
Start-Process .\results\index.html
~~~

也可以在装好依赖后双击 [启动实验.cmd](启动实验.cmd)。首次按 **7** 准备图像，按 **1** 复算，按 **R** 打开报告，按 **0** 退出。按 **2** 为真实模型演示，需先准备下面的 GPU 环境和权重。菜单优先使用项目根目录下的 `.venv`。

**Linux / macOS**

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_demo.py
python run.py
~~~

用浏览器打开 `results/index.html`。影像已嵌入报告，可离线查看。运行过程还会生成 `results/summary.json`、`grounding.csv`、`counting.csv` 和 `by_category.csv`。原始模型输出保存在 [examples/predictions.json](examples/predictions.json)。

**已有上游代码时**，将 `python prepare_demo.py` 换成 `python prepare_demo.py --source "../Asking_like_Socrates-main"`，从本地读取演示图像。两种方式都按 [固定版本清单](data/demo/assets.json) 检查 SHA-256。图像准备好之后，复算和测试均可离线执行。

以下命令使用已激活环境中的 `python`。Windows 上可将 `python` 替换为 `.\.venv\Scripts\python.exe`。

~~~bash
python prepare_demo.py --check
python -m unittest discover -s tests -v
~~~

## 方法与代码

~~~mermaid
flowchart TD
    A[遥感影像与问题] --> B[推理者提出视觉子问题]
    B --> C[感知者查看影像并回答]
    C -->|证据不足| B
    C -->|给出最终答案| D[验证者对照标注筛选]
    D --> E[按轮次合并追问与观察]
    E --> F[思维链监督微调 SFT]
    F --> G[阶段一 GRPO · 指代定位]
    G --> H[阶段二 GRPO · 同图多选问答]
    H --> I[定位与计数评测]
~~~

1. **苏格拉底式提问**。[socratic.py](socratic.py) 重放 10 条交互。验证者接受其中 5 条，合并过程保留每轮的问题和视觉观察。验证者的判定仅用于筛选。
2. **思维链与 SFT**。[upstream/sft.py](upstream/sft.py) 将监督样本注册到定制的 LLaMA-Factory。训练只对助手响应计算交叉熵。[check_sft.py](check_sft.py) 单独验证掩码和损失计算。
3. **两阶段 GRPO**。[grpo.py](grpo.py) 演算候选回答的组内优势，[upstream/reward.py](upstream/reward.py) 计算定位 IoU 和逐选项准确率。[upstream/rl.py](upstream/rl.py) 负责数据转换与 EasyR1 训练启动。
4. **模型评测**。[任务清单](data/tasks.json) 与[真值标注](data/references.json) 分开保存。[evaluate.py](evaluate.py) 核对每题的文本、图像摘要和模型原始回答，再逐题评分。

`python run.py` 使用已保存的回答和教学算例，不更新权重。重新训练请参阅 [Linux 多卡训练指南](docs/training.md)，其中区分了论文参数、官方示例配置和本项目选用的配置。

## 单卡推理

实测环境为 Windows、Python 3.12.7、RTX 4070 12 GB、PyTorch 2.8.0+cu128、torchvision 0.23.0、Transformers 4.55.0 和 bitsandbytes 0.48.2。需有兼容 CUDA 12.8 的 NVIDIA 驱动和 `curl`。推理使用 NF4 量化、贪心解码和 1,024 个新词元上限。其他 Python 依赖见 [requirements-gpu.txt](requirements-gpu.txt)。

在上面的基础环境中执行以下命令。下载脚本会在 `models/RS-EoT-7B/` 中保存固定版本的官方权重，中断后可重跑续传。

~~~bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python download_model.py
python download_model.py --check
python run.py --demo
~~~

已有完整权重时，可跳过下载，执行 `python run.py --demo --model "/path/to/RS-EoT-7B"`。通过菜单调用时请放在默认目录。

| 命令 | 操作 | 输出位置 |
| --- | --- | --- |
| `python run.py --demo` | 棒球场计数、储罐定位 | `rerun/demo/index.html` |
| `python run.py --predict` | 从头运行全部 20 题 | `rerun/predictions.json`、`rerun/index.html` |
| `python run.py --resume` | 校验已完成题目并继续 | 与上次使用相同的 `--out` 和模型目录 |
| `python run.py --sft-check` | 一条飞机示范的教师强制前向计算 | `rerun/sft_forward.json` |
| `python run.py --replay rerun/predictions.json` | 离线重评完整的预测文件 | `rerun/evaluation.json` |

自定义图片可用 `python upstream/predict.py --model models/RS-EoT-7B --nf4 --device-map cuda:0 --image scene.png --question "How many buildings are visible?" --out rerun/custom.json`。自定义问题无预设真值，结果仅保存回答。

## 准备 RS-EoT-4K

默认使用 [第 1 条图文示范](data/sample_sft/messages.json)。完整数据可从 [ShaoRun/RS-EoT-4K](https://huggingface.co/datasets/ShaoRun/RS-EoT-4K) 获取，已包含思维链，不需要自行调用在线模型。建议使用独立的数据环境。

~~~bash
python -m pip install -r requirements-data.txt
python prepare_sft.py
python run.py
~~~

已有原始数据时改用 `python prepare_sft.py --parquet "/path/to/train.parquet"`。脚本校验源文件并导出 4,333 条记录到 `data/training/`。下次运行自动读取完整数据。该数据用于 SFT。两个 GRPO 阶段另需指代定位与问答数据，详见 [训练指南](docs/training.md)。

## 示例结果

在 8 幅影像上提出 18 条指代描述。对同一预测框，先与指定目标计算 IoU，再与同图其他目标逐一计算 IoU 并取均值。下表按描述等权平均。G12 达到生成长度上限，按零分保留。

| 地物 | 描述数 | 目标 mIoU | 同图错配 mIoU | 中心命中 | IoU > 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 车辆 | 9 | 0.2514 | 0.0362 | 4 | 2 |
| 储罐 | 5 | 0.5376 | 0.0000 | 4 | 4 |
| 棒球场 | 2 | 0.2926 | 0.0000 | 1 | 0 |
| 公路设施 | 2 | 0.2447 | 0.0045 | 1 | 0 |
| **总体** | **18** | **0.3348** | **0.0186** | **10** | **6** |

在开头的储罐案例中，指定“右侧中部最大的储罐”时，预测框的 IoU 为 **0.7631**。改成“下方最靠左的储罐”后，预测框与指定目标没有重叠。报告中可直接对照两组框。两道独立计数题的回答分别为 **2 个棒球场**和 **4 个储罐**，均与标注一致。

这些数字来自小样本推理。原论文的大规模基准与分阶段消融另存为 [literature.json](data/literature.json)，在报告中单独列示。已验证数据转换、训练配置导出、SFT 前向损失、单卡推理与离线评分，未运行多卡参数训练。

## 资料与署名

- [原论文](https://arxiv.org/abs/2511.22396v2) · [项目主页](https://geox-lab.github.io/Asking_like_Socrates/) · [官方实现](https://github.com/GeoX-Lab/Asking_like_Socrates)
- [公开模型 RS-EoT-7B](https://huggingface.co/ShaoRun/RS-EoT-7B) · [数据集 RS-EoT-4K](https://huggingface.co/datasets/ShaoRun/RS-EoT-4K)
- [数据来源、固定版本与使用条款](docs/sources.md)

仓库包含复现代码、必要样例和预测记录。第三方框架、完整数据、模型权重和虚拟环境按需获取。
